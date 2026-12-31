# fmt: off
# ruff: noqa: E501,I001,F401,F841,E402
# mypy: ignore-errors
"""Purpose: Enforce canonical position sizing and risk-based entry admission.

Responsibilities: RiskManager checks proposed orders against account/margin
capacity, per-trade and daily loss budgets, trading switches and cooldowns.
Key interfaces: RiskManager.check_order, RiskSnapshot, RiskState, OrderSignal.
remaining_entry_risk_budget supplies the current per-trade/day budget for
strategy-specific stressed-price preflight without replacing final risk checks.
Boundaries: Strategy produces intent; broker order submission and fill truth live
in execution/position management. This module must not place broker orders.
Safety: Real BUY-option entries require one valid net-RR evaluation for both
admission and the cost-inclusive budget. Protective exits remain distinct;
manual loss allowance rebases are at most once per IST trading day, durable,
and never bypass live exposure, margin, loss streak or protective exits.
_build_snapshot preserves the frozen max_day_loss ceiling instead of shrinking
it from post-purchase free cash. can_trade never lets soft_override bypass
a breaker, non-STALE risk reasons, or cooldown. Soft session overrides
cannot suppress a newly tripped hard loss/exposure breaker. RiskState updates loss
accounting independently of optional metrics and preserves non-quote blocks
while awaiting the first tick.
"""

from __future__ import annotations

import asyncio
import math
import os
import threading
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Literal, Mapping, Protocol

from nifty_scalper_bot.execution.position_manager import Position
from nifty_scalper_bot.infra.metrics import METRICS
from nifty_scalper_bot.risk.entry_policy import (
    _daily_limit_block_reason,
    _daily_limit_should_trip_breaker,
    _daily_risk_budget_state,
    _is_reducing_order,
    _net_rr_block_reason,
    _real_broker_live,
    _signal_stop_risk,
    _stop_reentry_block_reason,
)
from nifty_scalper_bot.risk.limits import RiskSwitches
from nifty_scalper_bot.risk.net_rr_gate import evaluate_final_net_rr, is_buy_option_entry
from nifty_scalper_bot.utils.env import get_float
from nifty_scalper_bot.utils.logging import get_logger, log_once_or_throttled
from nifty_scalper_bot.utils.market_hours import (
    get_runtime_market_mode,
    post_market_broker_refresh_seconds,
    post_market_quiet_mode_enabled,
)
from nifty_scalper_bot.utils.metrics import Counter, Gauge
from nifty_scalper_bot.utils.reasons import SOFT, canonical

if TYPE_CHECKING:
    from nifty_scalper_bot.config.settings import RiskSettings
    from nifty_scalper_bot.data.data_hub import DataHub
else:  # pragma: no cover - runtime fallback
    RiskSettings = Any
    DataHub = Any

OrderSide = Literal["BUY", "SELL"]


COOLDOWN_SLOP_MS = max(int(os.getenv("RISK_COOLDOWN_SLOP_MS", "250")), 0)


LOGGER = get_logger(__name__)
_OPERATOR_RISK_RESET_LOCK = threading.RLock()


def _balance_refresher_sleep_seconds(base_interval: float) -> float:
    interval = max(float(base_interval), 5.0)
    if not post_market_quiet_mode_enabled():
        return interval
    try:
        mode = get_runtime_market_mode()
    except Exception:
        return interval
    if mode not in {"POST_MARKET", "HOLIDAY"}:
        return interval
    return max(interval, post_market_broker_refresh_seconds())


def _finite_float(value: object) -> float | None:
    """Return a finite numeric value, otherwise ``None``."""
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _resolve_broker_realized_pnl(
    position_manager: Any,
    *,
    force: bool = False,
) -> float | None:
    """Return broker realised P&L only when its diagnostic agrees with strategy truth."""
    refresh = getattr(position_manager, "refresh_broker_pnl_diagnostic", None)
    diagnostic: Mapping[str, Any] | None = None
    if callable(refresh):
        try:
            refreshed = refresh(force=force)
        except TypeError:
            with suppress(Exception):
                refreshed = refresh()
        except Exception:
            refreshed = None
        if isinstance(refreshed, Mapping):
            diagnostic = refreshed

    # The dedicated broker-P&L layer explicitly marks account P&L as diagnostic
    # only.  A mismatch must never overwrite the local confirmed strategy ledger
    # used for live risk accounting; otherwise an intraday restart can erase
    # gross trade P&L while retaining only transaction-cost deductions.
    if diagnostic and bool(diagnostic.get("diagnostic_only")):
        status = str(diagnostic.get("status") or "").strip().lower()
        if status != "matched":
            return None

    getter = getattr(position_manager, "get_broker_account_realized_pnl", None)
    if not callable(getter):
        return None
    try:
        value = getter(force=False)
    except TypeError:
        try:
            value = getter()
        except Exception:
            return None
    except Exception:
        return None
    return _finite_float(value)


class PositionManagerProtocol(Protocol):
    """Subset of :class:`PositionManager` required by :class:`RiskManager`."""

    def get_all_positions(
        self,
    ) -> list[Position]:  # pragma: no cover - protocol signature
        ...

    def get_realized_pnl(self) -> float:  # pragma: no cover - protocol signature
        ...

    def get_total_exposure(self) -> float:  # pragma: no cover - protocol signature
        ...


@dataclass(slots=True)
class OrderSignal:
    """Normalized order intent evaluated by :class:`RiskManager`."""

    symbol: str
    side: OrderSide
    quantity: int
    price: float
    stop_loss: float | None
    take_profit: float | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def notional(self) -> float:
        return abs(self.price * self.quantity)


@dataclass(frozen=True, slots=True)
class RiskSnapshot:
    """Point-in-time snapshot exposed via Telegram and health endpoints."""

    daily_realized: float
    daily_loss_limit: float
    day_loss: float
    max_day_loss: float
    losses_in_row: int
    cooldown_remaining: float
    breaker_tripped: bool
    breaker_reason: str | None
    shadow_forced: bool
    per_trade_risk_pct: float
    last_rejection: str | None
    timestamp: datetime


@dataclass(slots=True)
class RiskManager:
    """Evaluate orders against configured guardrails."""

    settings: RiskSettings
    position_manager: PositionManagerProtocol
    account_balance: float
    alert_callback: Callable[[str, RiskSnapshot], None] | None = None
    risk_state: "RiskState | None" = field(default=None, repr=False)
    _risk_state: "RiskState | None" = field(init=False, repr=False, default=None)
    _logger: Any = field(init=False, repr=False)
    _cooldown_until: datetime | None = field(init=False, repr=False, default=None)
    _last_pnl_snapshot: float = field(init=False, repr=False, default=0.0)
    _trading_day_start: datetime = field(init=False, repr=False)
    _breaker_tripped: bool = field(init=False, repr=False, default=False)
    _breaker_reason: str | None = field(init=False, repr=False, default=None)
    _shadow_forced: bool = field(init=False, repr=False, default=False)
    _last_rejection: str | None = field(init=False, repr=False, default=None)
    _switches: RiskSwitches = field(init=False, repr=False)
    _m_blocks: Any = field(init=False, repr=False)
    _m_cooldown: Any = field(init=False, repr=False)
    _soft_override: bool = field(init=False, repr=False, default=False)
    _lot_size_lookup: Callable[[str], int] | None = field(
        init=False, repr=False, default=None
    )
    _lot_size_symbol: str | None = field(init=False, repr=False, default=None)
    breaker_alert_sender: Callable[[str], Awaitable[None]] | None = field(
        default=None, repr=False
    )
    _breaker_alerted: bool = field(init=False, repr=False, default=False)
    _last_trip_time: datetime | None = field(init=False, repr=False, default=None)
    _broker_client: Any | None = field(init=False, repr=False, default=None)
    _data_hub: "DataHub | None" = field(init=False, repr=False, default=None)
    _cached_balance: float = field(init=False, repr=False, default=0.0)
    _available_balance: float = field(init=False, repr=False, default=0.0)
    _last_balance_refresh: float = field(init=False, repr=False, default=0.0)
    _balance_cache_ttl: float = field(init=False, repr=False, default=60.0)
    _balance_force_refresh: float = field(init=False, repr=False, default=0.0)
    _balance_source: str = field(init=False, repr=False, default="env")
    _market_data_manager: Any | None = field(init=False, repr=False, default=None)
    _balance_refresher: threading.Thread | None = field(
        init=False, repr=False, default=None
    )
    _unified_manager: Any | None = field(init=False, repr=False, default=None)
    # [FIX] Declare the field so __post_init__ can use it
    _last_log_time: float = field(init=False, repr=False, default=0.0)
    _completed_trade_costs_today: float = field(init=False, repr=False, default=0.0)
    _operator_reset_realized_baseline: float = field(init=False, repr=False, default=0.0)
    _operator_reset_cost_baseline: float = field(init=False, repr=False, default=0.0)
    _operator_reset_trading_date: str = field(init=False, repr=False, default="")

    def __post_init__(self) -> None:
        self._logger = get_logger(__name__)

        # [ROBUSTNESS] Do not crash on 0 balance; allow API to fetch it later
        if self.account_balance <= 0:
            self._logger.warning(
                "Initial account_balance is 0 or negative. Waiting for DataHub refresh."
            )
            if self.account_balance < 0:
                self.account_balance = 0.0

        self._cooldown_until = None
        self._trading_day_start = self._current_trading_day()
        self._last_pnl_snapshot = float(self.position_manager.get_realized_pnl())
        self._breaker_tripped = False
        self._breaker_reason = None
        self._shadow_forced = False
        self._last_rejection = None
        self._breaker_alerted = False
        self._last_trip_time = None
        day_loss_cap = self._configured_daily_loss_cap(self.account_balance)
        # Daily profit lock — symmetric to the day-loss cap. Configurable as a
        # percent of balance and/or an absolute rupee amount. When both are set,
        # use the smaller (lock in sooner); when one is set, use it; default 0=off.
        profit_pct_cap = max(self.account_balance, 0.0) * (
            self._daily_profit_target_pct() / 100.0
        )
        profit_abs_cap = max(
            float(getattr(self.settings, "max_daily_profit_absolute", 0.0)), 0.0
        )
        if profit_pct_cap > 0 and profit_abs_cap > 0:
            day_profit_cap = min(profit_pct_cap, profit_abs_cap)
        else:
            day_profit_cap = max(profit_pct_cap, profit_abs_cap)
        self._switches = RiskSwitches(
            max_day_loss=day_loss_cap,
            max_consecutive_losses=self.settings.max_consecutive_losses,
            cooldown_minutes=self.settings.loss_cooldown_seconds / 60.0,
            reset_hour_utc=self.settings.trading_day_reset_hour_utc,
            max_day_profit=day_profit_cap,
        )
        self._m_blocks = Counter("risk_blocks_total", "Orders blocked by risk manager")
        self._m_cooldown = Gauge(
            "risk_cooldown_seconds", "Seconds remaining on enforced cooldown"
        )
        # Must run after _switches exists: the seed writes into the day-loss
        # circuit, so calling it earlier raised AttributeError on any restart
        # that carried non-zero persisted realised P&L.
        self._restore_operator_reset_baseline()
        self._seed_day_pnl_from_persisted_state()
        self._restore_risk_circuit_from_persisted_state()
        # Checkpoint today's initial loss envelope even when the first verified
        # balance equals the startup balance. Otherwise a restart during the
        # first live position could rebase the cap to premium-debited free cash.
        self._persist_risk_circuit_state()
        self._risk_state = self.risk_state
        self._lot_size_lookup = None
        self._lot_size_symbol = None
        self._cached_balance = float(self.account_balance)
        self._available_balance = float(self._cached_balance)
        self._last_balance_refresh = 0.0
        refresh_interval = max(
            5.0,
            float(get_float("RISK__BALANCE_REFRESH_SEC", default=60.0)),
        )
        self._balance_cache_ttl = refresh_interval
        # ... (previous lines) ...
        self._balance_force_refresh = max(
            0.0,
            float(get_float("RISK__BALANCE_JIT_REFRESH", default=1.0)),
        )
        self._last_log_time = 0.0

        # [FIX] Cache RISK__SOFT_OVERRIDE at startup; updated via reset_on_start()
        # Avoids repeated os.getenv() on every tick inside hot-path methods.
        if os.getenv("RISK__SOFT_OVERRIDE", "false").lower() == "true":
            self._soft_override = True
            self._switches.reset_day()
            self._breaker_tripped = False
            self._logger.info("⚠️ Risk Override Enabled: Waiting for PnL sync...")

    @property
    def risk_config(self) -> RiskSettings:
        """Expose the bound risk settings for telemetry consumers."""
        return self.settings

    @property
    def current_balance(self) -> float:
        """Return the account balance used for risk calculations."""
        try:
            return self.refresh_account_balance()
        except Exception as exc:  # pragma: no cover - defensive
            self._logger.error(
                "Failure in RiskManager.current_balance: %s",
                exc,
                extra={"event": "risk_balance_refresh_error"},
                exc_info=exc,
            )
            return self.account_balance

    def balance_source_label(self) -> str:
        """Return label describing the origin of the cached balance."""
        return self._balance_source

    def _configured_daily_loss_cap(self, balance: float) -> float:
        """Apply the existing percentage/absolute daily cap to a verified balance."""
        pct_cap = max(float(balance), 0.0) * (self._daily_loss_limit_pct() / 100.0)
        abs_cap = max(
            float(getattr(self.settings, "max_daily_loss_absolute", 0.0)), 0.0
        )
        if pct_cap > 0.0 and abs_cap > 0.0:
            return min(pct_cap, abs_cap)
        return max(pct_cap, abs_cap)

    def _sync_daily_cap_from_verified_balance(self, balance: float) -> None:
        """Freeze the cash-based day budget after exposure, but permit tighter ceilings.

        Premium debits must never rebase the day loss allowance. A newly
        configured positive absolute INR ceiling may still tighten an existing
        intraday circuit; it must never increase the circuit allowance.
        """
        switches = getattr(self, "_switches", None)
        if switches is None:
            return
        updated = self._configured_daily_loss_cap(balance)
        previous = float(getattr(switches, "max_day_loss", 0.0) or 0.0)
        if updated <= 0.0:
            return
        try:
            count = getattr(self.position_manager, "trades_today", None)
            positions = getattr(self.position_manager, "get_open_positions", None)
            if not callable(positions):
                positions = getattr(self.position_manager, "get_all_positions", None)
            exposure_locked = (
                self._breaker_tripped
                or self._completed_trade_costs_today > 0
                or abs(float(self._last_pnl_snapshot)) > 1e-8
                or not callable(count)
                or not callable(positions)
                or int(count()) > 0
                or bool(positions())
                or (
                    updated > previous
                    and abs(float(switches.day_loss())) > 1e-8
                )
            )
            if exposure_locked:
                # The balance percentage can fall merely because option
                # premium is deployed. Only a positive explicit INR ceiling,
                # never the current cash percentage, may reduce a frozen cap.
                absolute_ceiling = max(
                    float(getattr(self.settings, "max_daily_loss_absolute", 0.0)), 0.0
                )
                if (
                    previous <= 0.0
                    or absolute_ceiling <= 0.0
                    or absolute_ceiling >= previous - 1e-8
                ):
                    return
                updated = absolute_ceiling
        except (TypeError, ValueError, OverflowError, AttributeError, RuntimeError):
            return
        if abs(updated - previous) < 1e-8:
            return
        switches.max_day_loss = updated
        self._persist_risk_circuit_state()
        self._logger.info(
            "risk_daily_cap_reconciled",
            extra={
                "event": "risk_daily_cap_reconciled",
                "previous": round(previous, 2),
                "updated": round(updated, 2),
                "verified_balance": round(float(balance), 2),
                "cause": "absolute_ceiling_tightened" if exposure_locked else "pre_entry_balance",
            },
        )

    @property
    def available_balance(self) -> float:
        """Args: none. Returns: available balance snapshot. Raises: None."""
        try:
            return float(getattr(self, "_available_balance", 0.0) or 0.0)
        except Exception:
            return 0.0

    def remaining_entry_risk_budget(self) -> float | None:
        """Return the tighter current per-trade and remaining-day cash budget.

        This is a read-only preflight for strategy-specific stressed pricing.
        The ordinary final order risk check remains authoritative. Missing
        balance or daily-limit state cannot authorize an entry.
        """
        try:
            self.snapshot()
            balance = float(self.account_balance)
            pct = float(self.settings.per_trade_risk_pct)
            remaining, _, daily_cap = _daily_risk_budget_state(self)
            if (
                remaining is None
                or not all(math.isfinite(v) for v in (balance, pct, remaining, daily_cap))
                or balance <= 0
                or pct <= 0
                or daily_cap <= 0
                or remaining <= 0
            ):
                return None
            return min(balance * pct / 100.0, remaining)
        except (TypeError, ValueError, AttributeError, OverflowError, RuntimeError):
            return None

    def set_broker_client(self, broker_client: Any | None) -> None:
        """Attach the broker client used for ancillary integrations."""
        self._broker_client = broker_client
        self._logger.info(
            "risk_manager_broker_attached",
            extra={
                "event": "risk_manager_broker_attached",
                "has_client": broker_client is not None,
            },
        )

    def set_market_data_manager(self, manager: Any | None) -> None:
        """Attach the market data manager used for balance hydration."""
        self._market_data_manager = manager
        self._logger.info(
            "risk_manager_market_data_manager_attached",
            extra={
                "event": "risk_manager_market_data_manager_attached",
                "attached": manager is not None,
            },
        )

    def set_unified_manager(self, manager: Any | None) -> None:
        """Attach unified manager callbacks for balance updates."""
        self._unified_manager = manager

    def _notify_unified_manager(self, balance: float, *, source: str) -> None:
        """Forward balance updates to the unified manager when configured."""
        manager = self._unified_manager
        if manager is None:
            return
        callback = getattr(manager, "on_balance_update", None)
        if not callable(callback):
            return
        try:
            callback(float(balance), source=source)
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in RiskManager._notify_unified_manager: %s",
                exc,
                extra={
                    "event": "risk_unified_manager_notify_error",
                    "source": source,
                },
                exc_info=exc,
            )

    def attach_data_hub(self, hub: "DataHub | None") -> None:
        """Attach the shared data hub for broker balance hydration."""
        self._data_hub = hub
        self._logger.info(
            "risk_manager_data_hub_attached",
            extra={
                "event": "risk_manager_data_hub_attached",
                "attached": hub is not None,
            },
        )
        if hub is not None:
            try:
                self._start_balance_refresher()
            except Exception as exc:  # noqa: BLE001
                self._logger.error(
                    "Failure in RiskManager.attach_data_hub refresher: %s",
                    exc,
                    extra={
                        "event": "risk_balance_refresher_start_error",
                        "source": "data_hub",
                    },
                    exc_info=exc,
                )

    def refresh_account_balance(self, *, force: bool = False) -> float:
        """Refresh account balance using the shared data hub cache."""

        now = time.time()
        if not force and now - self._last_balance_refresh < self._balance_cache_ttl:
            return self.account_balance

        hub = self._data_hub
        if hub is None:
            fallback_balance = self._cached_balance
            if fallback_balance <= 0:
                fallback_balance = self.account_balance
            if fallback_balance <= 0:
                fallback_balance = self._resolve_env_balance_fallback()
            self.account_balance = float(fallback_balance)
            self._cached_balance = self.account_balance
            self._available_balance = float(self._cached_balance)
            self._last_balance_refresh = now
            self._balance_source = "cache" if fallback_balance > 0 else "env"
            self._notify_unified_manager(
                self.account_balance, source=self._balance_source
            )
            return self.account_balance

        balance: float | None = None
        cached_balance_value: float | None = None
        try:
            balance = hub.get_available_balance(force=force)
            if balance is None:
                snapshot = hub.get_account_snapshot(force=force)
                balance = self._extract_balance_from_payload(snapshot)
            if (
                balance is not None
                and math.isfinite(float(balance))
                and float(balance) >= 0.0
            ):
                self.account_balance = float(balance)
                self._cached_balance = self.account_balance
                self._available_balance = float(self._cached_balance)
                self._last_balance_refresh = now
                self._balance_source = "live"
                self._sync_daily_cap_from_verified_balance(self.account_balance)
                # [FIX] Log only once every 60s
                if now - self._last_log_time >= 60.0:
                    self._logger.debug(
                        "Condition met: balance_updated_from_data_hub",
                        extra={
                            "event": "balance_updated",
                            "balance": round(self.account_balance, 2),
                        },
                    )
                    self._last_log_time = now
                self._notify_unified_manager(self.account_balance, source="live")
                return self.account_balance

            if self._cached_balance > 0:
                cached_balance_value = float(self._cached_balance)
            elif self.account_balance > 0:
                cached_balance_value = float(self.account_balance)

            if cached_balance_value is not None and cached_balance_value > 0:
                self.account_balance = cached_balance_value
                self._cached_balance = cached_balance_value
                self._available_balance = float(self._cached_balance)
                self._last_balance_refresh = now
                self._balance_source = "cache"
                self._notify_unified_manager(
                    self.account_balance, source=self._balance_source
                )
                return cached_balance_value

            self._logger.warning(
                "No valid balance supplied by data hub",
                extra={"event": "risk_balance_data_hub_empty"},
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in RiskManager.refresh_account_balance: %s",
                exc,
                extra={"event": "balance_fetch_error"},
                exc_info=exc,
            )

            fallback_value = cached_balance_value
            if fallback_value is None or fallback_value <= 0:
                for candidate in (self._cached_balance, self.account_balance):
                    if candidate and candidate > 0:
                        fallback_value = float(candidate)
                        break
            if fallback_value is None:
                fallback_value = self._resolve_env_balance_fallback()

            self.account_balance = float(fallback_value)
            self._cached_balance = self.account_balance
            self._available_balance = float(self._cached_balance)
            self._last_balance_refresh = now
            self._balance_source = "env"
            self._notify_unified_manager(self.account_balance, source="env")
            return self.account_balance

        fallback_balance = self._cached_balance
        if fallback_balance <= 0:
            fallback_balance = self._resolve_env_balance_fallback()
            self._cached_balance = float(fallback_balance)
            self._available_balance = float(self._cached_balance)
            self.account_balance = float(fallback_balance)
            self._balance_source = "env"
        else:
            self._balance_source = "cache"
        self._last_balance_refresh = now
        self._notify_unified_manager(self._cached_balance, source=self._balance_source)
        return self._cached_balance

    def _start_balance_refresher(self) -> None:
        """Start background thread that periodically refreshes balance."""
        if self._balance_cache_ttl <= 0:
            return
        if self._balance_refresher is not None and self._balance_refresher.is_alive():
            return

        interval = max(float(self._balance_cache_ttl), 5.0)

        def _run() -> None:
            while True:
                try:
                    self.refresh_account_balance(force=True)
                except Exception as exc:  # noqa: BLE001
                    self._logger.error(
                        "Failure in RiskManager balance refresher: %s",
                        exc,
                        extra={"event": "risk_balance_refresher_loop_error"},
                        exc_info=exc,
                    )
                time.sleep(_balance_refresher_sleep_seconds(interval))

        thread = threading.Thread(
            target=_run,
            name="risk-balance-refresher",
            daemon=True,
        )
        thread.start()
        self._balance_refresher = thread
        self._logger.info(
            "risk_balance_refresher_started",
            extra={"event": "risk_balance_refresher_started", "interval": interval},
        )

    def _resolve_env_balance_fallback(self) -> float:
        """Return fallback balance sourced from environment configuration.

        In LIVE mode a synthetic default must NEVER be injected — sizing against a
        fake balance (the old ₹10,00,000 default) can massively oversize positions
        when the broker reports ₹0/invalid. So in live we honour ONLY an explicit
        RISK__CAPITAL/RISK_CAPITAL the user set, and otherwise return 0.0, which the
        arming/stale-balance logic treats as not-ready. Paper/backtest keep the
        convenience default.
        """
        from nifty_scalper_bot.core.app import _is_live_execution_mode

        live = _is_live_execution_mode()
        fallback_value = 0.0 if live else 1_000_000.0
        try:
            # In LIVE, only an explicit live-risk capital is honoured. BACKTEST__CAPITAL
            # must never become a live balance even if it leaks into the prod env.
            if live:
                candidates = (
                    os.getenv("RISK__CAPITAL"),
                    os.getenv("RISK_CAPITAL"),
                )
            else:
                candidates = (
                    os.getenv("RISK__CAPITAL"),
                    os.getenv("RISK_CAPITAL"),
                    os.getenv("BACKTEST__CAPITAL"),
                )
            for candidate in candidates:
                if candidate is None:
                    continue
                token = candidate.strip()
                if not token:
                    continue
                fallback_value = max(float(token), 0.0)
                break
        except Exception:  # noqa: BLE001
            pass
        return fallback_value

    def _extract_balance_from_payload(self, payload: Any) -> float | None:
        """Extract an available balance figure from broker margin payloads."""
        if isinstance(payload, Mapping):
            candidates: list[tuple[str, ...]] = [
                ("equity", "available", "live_balance"),
                ("equity", "available", "available_cash"),
                ("equity", "available", "cash"),
                ("available", "live_balance"),
                ("available", "available_cash"),
                ("available", "cash"),
                ("available", "opening_balance"),
                ("net", "available"),
                ("available_cash",),
                ("available",),
                ("balance",),
            ]
            for path in candidates:
                value = self._resolve_mapping_path(payload, path)
                if value is not None and math.isfinite(value) and value >= 0:
                    return value
        if (
            isinstance(payload, (int, float))
            and math.isfinite(float(payload))
            and payload >= 0
        ):
            return float(payload)
        numeric: float | None = None
        with suppress(Exception):
            numeric = float(payload)
        if numeric is not None and math.isfinite(numeric) and numeric >= 0:
            return numeric
        # A malformed or missing broker payload is not evidence of funds.
        # Cache fallback belongs in refresh_account_balance and must retain
        # its unverified source label; never reclassify cache as live here.
        return None

    def _resolve_mapping_path(
        self, source: Mapping[str, Any], path: tuple[str, ...]
    ) -> float | None:
        current: Any = source
        for key in path:
            if not isinstance(current, Mapping):
                return None
            current = current.get(key)
            if current is None:
                return None
        numeric: float | None
        if isinstance(current, (int, float)):
            numeric = float(current)
        else:
            numeric = None
            with suppress(Exception):
                numeric = float(current)
            if numeric is None:
                return None
        if math.isfinite(numeric) and numeric >= 0:
            return numeric
        return None

    def _should_force_balance_refresh(self) -> bool:
        threshold = float(self._balance_force_refresh)
        if threshold <= 0.0:
            return False
        age = max(time.time() - self._last_balance_refresh, 0.0)
        return age >= threshold

    def _final_order_block(
        self,
        signal: OrderSignal,
        reason: str,
        code: str,
        *,
        critical: bool = False,
        **details: Any,
    ) -> tuple[bool, str]:
        """Record one canonical final-entry rejection."""
        self._last_rejection = code
        logger = getattr(self, "_logger", None)
        log = getattr(logger, "critical" if critical else "warning", None)
        if callable(log):
            log(
                "RISK_FINAL_GATE_BLOCK reason=%s symbol=%s",
                reason,
                getattr(signal, "symbol", None),
                extra={
                    "event": "RISK_FINAL_GATE_BLOCK",
                    "reason": reason,
                    "code": code,
                    "symbol": getattr(signal, "symbol", None),
                    "final_order_gate": True,
                    **details,
                },
            )
        return False, reason

    def check_order(
        self, signal: OrderSignal, live_enabled: bool
    ) -> tuple[bool, str]:
        """Apply entry-only policy around the canonical core risk checks."""
        position_manager = self.position_manager
        if _is_reducing_order(position_manager, signal):
            return self._check_order_core(signal, live_enabled)

        if live_enabled:
            reentry_reason = _stop_reentry_block_reason(position_manager, signal)
            if reentry_reason is not None:
                return self._final_order_block(
                    signal, reentry_reason, "STOP_REENTRY_COOLDOWN"
                )

        broker_live = _real_broker_live(live_enabled)
        economics = None
        if broker_live and is_buy_option_entry(signal):
            try:
                economics = evaluate_final_net_rr(signal)
            except Exception as exc:
                return self._final_order_block(
                    signal, "net reward-risk calculation failed",
                    "NET_RR_UNAVAILABLE", error_type=type(exc).__name__,
                )
            if economics is None:
                return self._final_order_block(
                    signal, "net reward-risk inputs or costs invalid",
                    "NET_RR_UNAVAILABLE",
                )
            net_rr_block = _net_rr_block_reason(economics)
            if net_rr_block is not None:
                reason, result = net_rr_block
                return self._final_order_block(
                    signal,
                    reason,
                    "NET_RR_INSUFFICIENT",
                    net_rr=round(result.net_rr, 4),
                    min_net_rr=result.minimum,
                    gross_reward=round(result.gross_reward, 2),
                    gross_risk=round(result.gross_risk, 2),
                    net_reward=round(result.net_reward, 2),
                    net_risk=round(result.net_risk, 2),
                    target_cost=round(result.target_cost, 2),
                    stop_cost=round(result.stop_cost, 2),
                    half_spread=round(result.half_spread, 4),
                )

        if live_enabled and not bool(getattr(self, "_breaker_tripped", False)):
            blocker = _daily_limit_block_reason(self)
            if blocker is not None:
                reason, code = blocker
                if _daily_limit_should_trip_breaker(self, code):
                    with suppress(Exception):
                        self._trip_breaker(reason)
                return self._final_order_block(
                    signal, reason, code, critical=True
                )

        allowed, reason = self._check_order_core(signal, live_enabled)
        if not allowed or not live_enabled:
            return allowed, reason

        remaining, current_loss, daily_cap = _daily_risk_budget_state(self)
        stop_risk = _signal_stop_risk(signal)
        prospective_risk = stop_risk
        cost_reserve = 0.0
        effective_budget = remaining
        stop_limit_risk = None
        if broker_live:
            if economics is not None:
                prospective_risk = max(
                    float(economics.net_risk), float(stop_risk or 0.0)
                )
                cost_reserve = max(
                    prospective_risk - float(stop_risk or 0.0), 0.0
                )
                stop_limit_risk = economics.stop_limit_net_risk
                if stop_limit_risk is not None:
                    prospective_risk = max(prospective_risk, stop_limit_risk)
            with suppress(TypeError, ValueError, AttributeError):
                balance = max(float(self.account_balance or 0.0), 0.0)
                risk_pct = max(float(self.settings.per_trade_risk_pct or 0.0), 0.0)
                per_trade_budget = balance * risk_pct / 100.0
                if per_trade_budget > 0.0:
                    effective_budget = (
                        per_trade_budget
                        if effective_budget is None
                        else min(effective_budget, per_trade_budget)
                    )

        if (
            broker_live
            and effective_budget is not None
            and prospective_risk is not None
            and prospective_risk > effective_budget
        ):
            reason = (
                "cost-inclusive risk budget insufficient: "
                f"{prospective_risk:.2f}/{effective_budget:.2f}"
            )
            return self._final_order_block(
                signal,
                reason,
                "DAILY_RISK_BUDGET",
                risk_basis="stop_limit_plus_round_trip_costs",
                prospective_stop_risk=stop_risk,
                prospective_stop_limit_risk=stop_limit_risk,
                transaction_cost_reserve=cost_reserve,
                prospective_loss_risk=prospective_risk,
                effective_risk_budget=effective_budget,
                remaining_day_budget=remaining,
                current_day_loss=current_loss,
                max_day_loss=daily_cap,
            )
        if (
            remaining is not None
            and stop_risk is not None
            and stop_risk > remaining
        ):
            reason = (
                "daily stop-risk cap exceeded: "
                f"required={stop_risk:.2f} available={remaining:.2f} "
                f"day_loss={current_loss:.2f} cap={daily_cap:.2f}"
            )
            return self._final_order_block(
                signal,
                reason,
                "DAILY_RISK_BUDGET",
                prospective_stop_risk=stop_risk,
                remaining_day_budget=remaining,
                current_day_loss=current_loss,
                max_day_loss=daily_cap,
            )
        return allowed, reason

    def _check_order_core(
        self, signal: OrderSignal, live_enabled: bool
    ) -> tuple[bool, str]:  # pragma: no cover
        """Apply common risk checks shared by entry and reducing orders."""

        try:
            force_refresh = self._should_force_balance_refresh()
            if force_refresh:
                self.refresh_account_balance(force=True)
        except Exception as exc:  # noqa: BLE001
            # [ROBUSTNESS] Non-blocking error handling.
            self._logger.warning(
                "RiskManager balance refresh failed during check_order (using cache)",
                extra={"error": str(exc)},
            )

        self._reset_daily_if_needed()
        self._refresh_realized_pnl()

        if self._breaker_tripped:
            self._last_rejection = canonical(self._breaker_reason or "BREAKER")
            return False, self._breaker_reason or "BREAKER"

        if not live_enabled:
            self._last_rejection = "TRADING_DISABLED"
            if time.time() - self._last_log_time >= 30.0:
                self._logger.warning(
                    "risk_order_rejected_live_disabled",
                    extra={
                        "event": "risk_order_rejected_live_disabled",
                        "symbol": signal.symbol,
                    },
                )
                self._last_log_time = time.time()
            return False, "Live trading disabled"

        override_active = self._soft_override

        reason = self._switches.breach_reason()
        if reason:
            formatted = self._format_switch_reason(reason)
            code = canonical(formatted)
            self._last_rejection = code if code != "OK" else formatted
            if code in SOFT:
                return False, code
            self._trip_breaker(formatted)
            return False, formatted

        cooldown = self.cooldown_remaining()
        self._set_cooldown_metric(cooldown)
        if cooldown > 0 and not override_active:
            self._last_rejection = "COOLDOWN"
            return False, "COOLDOWN"

        if signal.quantity <= 0:
            return False, "Quantity must be positive"
        if signal.price <= 0:
            return False, "Price must be positive"
        if signal.stop_loss is None:
            return False, "Stop loss required"

        if not self._check_per_trade_risk(signal):
            return False, "Per-trade risk limit breached"

        if not self._check_daily_loss_limit():
            self._last_rejection = canonical(self._breaker_reason or "BREAKER")
            return False, self._breaker_reason or "Daily loss limit reached"

        return True, ""

    def is_circuit_breaker_tripped(self) -> tuple[bool, str]:
        """Return the circuit breaker flag and reason."""
        try:
            tripped = bool(self._breaker_tripped)
            reason = self._breaker_reason or ""
            return tripped, reason
        except Exception:
            return False, ""

    def is_circuit_breaker_active(self) -> bool:
        try:
            return bool(self._breaker_tripped)
        except Exception:
            return False

    def bind_risk_state(self, risk_state: "RiskState | None") -> None:
        """Attach the live :class:`RiskState` instance used for gating."""
        self.risk_state = risk_state
        self._risk_state = risk_state
        # ✅ CRITICAL FIX: clear stale state on (re)bind
        if risk_state is not None:
            try:
                risk_state.reset_staleness()
            except Exception as e:
                self._logger.exception("Unhandled exception in risk manager", exc_info=True)
                raise

    def risk_gate_should_trade(self) -> tuple[bool, tuple[str, ...]]:
        """Return whether the micro risk state permits new trades."""
        state = self._risk_state
        if state is None:
            return True, ()
        allowed, reasons = state.should_trade()
        ordered = tuple(sorted(reasons))
        if not allowed:
            self._last_rejection = ",".join(ordered) if ordered else None
        else:
            self._last_rejection = None
        return allowed, ordered

    # [FIX] Enhanced can_trade with Override Support
    def can_trade(self, symbol: str) -> bool:
        # Hard circuit breaker cannot be bypassed by soft_override.
        if self._breaker_tripped:
            return False

        allowed, reasons = self.risk_gate_should_trade()

        # [FIX] Do NOT hard-block on transient STALE alone (and never invert
        # soft_override to be stricter than standard mode on STALE).
        if not allowed:
            if reasons == ("STALE",):
                self._logger.warning(
                    "Soft STALE detected — allowing trade with caution",
                    extra={"symbol": symbol, "event": "soft_stale_override"},
                )
            else:
                return False

        if self.cooldown_remaining() > 0:
            return False

        return True

    # Compatibility shim for StrategyRunner
    def validate_new_position(
        self,
        *,
        symbol: str,
        side: Literal["LONG", "SHORT"],
        quantity: int,
        entry_price: float,
        stop_loss: float | None,
        take_profit: float | None,
    ) -> tuple[bool, str]:
        action: OrderSide = "BUY" if side.upper() == "LONG" else "SELL"
        signal = OrderSignal(
            symbol=symbol,
            side=action,
            quantity=quantity,
            price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
        )
        allowed, reason = self.check_order(signal, live_enabled=True)
        if not allowed:
            self._record_block(reason)
        return allowed, reason

    # ------------------------------------------------------------------
    def suggest_position_size(
        self,
        *,
        side: OrderSide,
        price: float,
        stop_loss: float | None,
        atr: float | None,
        requested_quantity: int,
        confidence: float | None = None,
        symbol: str | None = None,
    ) -> int:
        """Return quantity respecting per-trade risk sizing with diagnostics.

        Args:
            side: Trade direction for sizing (BUY/SELL).
            price: Intended entry price.
            stop_loss: Stop-loss price used for risk distance.
            atr: Optional ATR to widen risk distance.
            requested_quantity: Requested quantity from the strategy.
            confidence: Confidence scalar for sizing.
            symbol: Optional symbol for lot-size resolution.

        Returns:
            Final quantity sized to risk constraints.

        Raises:
            None.

        ✅ PRODUCTION FIX: Added fallback stop_loss when None is provided.
        """
        self._logger.debug(
            "Entered RiskManager.suggest_position_size",
            extra={"event": "risk_suggest_position_size_entered", "symbol": symbol},
        )

        confidence_value = 1.0
        if confidence is not None:
            try:
                confidence_value = float(confidence)
            except (TypeError, ValueError):
                confidence_value = 0.0
        confidence_value = max(0.0, min(1.0, confidence_value))
        if confidence_value <= 0.0:
            self._logger.info(
                "RISK_SIZING_BLOCKED_ZERO_CONFIDENCE symbol=%s confidence=%s",
                symbol,
                confidence,
                extra={
                    "event": "RISK_SIZING_BLOCKED_ZERO_CONFIDENCE",
                    "symbol": symbol,
                    "confidence": confidence,
                },
            )
            return 0

        try:
            # ✅ FIX 1: Enhanced diagnostic logging
            self._logger.info(
                f"📊 SIZING: {symbol} | Price={price:.2f} | SL={stop_loss} | "
                f"ATR={atr} | ReqQty={requested_quantity} | Conf={confidence}"
            )

            # ✅ FIX 2: Generate fallback stop_loss if None (using 2% default)
            if stop_loss is None:
                default_sl_pct = float(os.getenv("DEFAULT_SL_PCT", "2.0"))
                if side == "BUY":
                    stop_loss = price * (1 - default_sl_pct / 100)
                else:
                    stop_loss = price * (1 + default_sl_pct / 100)
                self._logger.warning(
                    f"⚠️ No SL provided, using {default_sl_pct}% fallback: "
                    f"{stop_loss:.2f}"
                )

            # Validate basic inputs (but not stop_loss anymore - we generated it above)
            if requested_quantity <= 0 or price <= 0:
                self._logger.warning(
                    f"❌ Risk sizing skipped: qty={requested_quantity}, price={price}"
                )
                return 0

            sl_distance = abs(price - stop_loss)
            if atr is not None:
                try:
                    atr_value = float(atr)
                except (TypeError, ValueError):
                    atr_value = 0.0
                sl_distance = max(sl_distance, abs(atr_value))

            # ✅ FIX 3: Minimum SL distance to prevent division issues
            min_sl_distance = price * 0.005  # 0.5% minimum
            if sl_distance < min_sl_distance:
                sl_distance = min_sl_distance
                self._logger.warning(
                    f"⚠️ SL distance too small, using minimum: {sl_distance:.2f}"
                )

            # Fallback account balance when 0 or negative — but NEVER inject a
            # synthetic margin in LIVE mode (sizing against a fake balance can
            # massively oversize). In live, leave balance at 0 so sizing yields no
            # quantity and the order is blocked upstream; paper/backtest keep it.
            balance = self.account_balance
            if balance <= 0:
                balance = getattr(self, "_cached_balance", 0.0)
            if balance <= 0:
                from nifty_scalper_bot.core.app import _is_live_execution_mode

                if _is_live_execution_mode():
                    self._logger.error(
                        "LIVE_SIZING_BLOCKED_NO_VALID_BALANCE balance<=0; refusing synthetic FALLBACK_MARGIN"
                    )
                    return 0
                balance = float(os.getenv("FALLBACK_MARGIN", "100000"))
                self._logger.warning(f"⚠️ Using FALLBACK_MARGIN: ₹{balance:,.2f}")

            allowed_risk = balance * (self.settings.per_trade_risk_pct / 100.0)

            # Minimum risk allowance — but it must never exceed the account balance
            # itself. On a small account the ₹500 floor could otherwise be several
            # times the balance, silently violating the risk-percent policy.
            min_risk = float(os.getenv("MIN_RISK_PER_TRADE", "500"))
            allowed_risk = max(allowed_risk, min_risk)
            if allowed_risk > balance > 0:
                allowed_risk = balance

            authoritative_balance = float(self.account_balance or 0.0)
            if authoritative_balance <= 0.0:
                authoritative_balance = float(
                    getattr(self, "_cached_balance", 0.0) or 0.0
                )
            remaining_day_budget, current_day_loss, max_day_loss = (
                _daily_risk_budget_state(self)
            )
            percent_cap = authoritative_balance * (
                self.settings.per_trade_risk_pct / 100.0
            )
            if authoritative_balance > 0.0 and percent_cap > 0.0:
                effective_allowed_risk = allowed_risk
                effective_allowed_risk = min(effective_allowed_risk, percent_cap)
                if remaining_day_budget is not None:
                    effective_allowed_risk = min(
                        effective_allowed_risk, remaining_day_budget
                    )
                if effective_allowed_risk < allowed_risk:
                    event = (
                        "RISK_SIZING_CLAMPED_TO_REMAINING_DAY_BUDGET"
                        if remaining_day_budget is not None
                        and remaining_day_budget < percent_cap
                        else "RISK_SIZING_CLAMPED_TO_PERCENT_CAP"
                    )
                    self._logger.warning(
                        "%s symbol=%s allowed_risk=%.2f effective_risk=%.2f",
                        event,
                        symbol,
                        allowed_risk,
                        effective_allowed_risk,
                        extra={
                            "event": event,
                            "symbol": symbol,
                            "allowed_risk": allowed_risk,
                            "effective_allowed_risk": effective_allowed_risk,
                            "remaining_day_budget": remaining_day_budget,
                            "current_day_loss": current_day_loss,
                            "max_day_loss": max_day_loss,
                        },
                    )
                allowed_risk = effective_allowed_risk

            self._logger.info(
                f"💰 Balance={balance:,.2f} | AllowedRisk={allowed_risk:.2f} | SL_Dist={sl_distance:.2f}"
            )

            # Lot size resolution with fallback
            try:
                lot_size = self._resolve_lot_size(symbol)
            except (RuntimeError, ValueError) as exc:
                self._logger.warning(f"Cannot resolve lot size for {symbol}: {exc}")
                lot_size = int(os.getenv("DEFAULT_LOT_SIZE", "25"))

            max_units_by_risk = int(allowed_risk // sl_distance)

            self._logger.info(f"📈 MaxUnits={max_units_by_risk} | LotSize={lot_size}")

            # ✅ FIX 6: Force minimum 1 lot only when within allowed risk
            if max_units_by_risk < lot_size:
                if balance > 0:
                    one_lot_risk = lot_size * sl_distance
                    if one_lot_risk > allowed_risk:
                        self._logger.info(
                            "Condition met: risk_one_lot_exceeds_allowed",
                            extra={
                                "event": "risk_one_lot_exceeds_allowed",
                                "symbol": symbol,
                                "one_lot_risk": one_lot_risk,
                                "allowed_risk": allowed_risk,
                            },
                        )
                        self._logger.warning(
                            "⚠️ Skipping trade: 1 lot risk exceeds allowed risk"
                        )
                        return 0
                    self._logger.warning(
                        "⚠️ Forcing minimum 1 lot (capital insufficient for standard sizing)"
                    )
                    return lot_size
                return 0

            max_lots_by_risk = max_units_by_risk // lot_size
            scaled_lots = int(max_lots_by_risk * confidence_value)
            if scaled_lots == 0 and confidence_value > 0.0 and max_lots_by_risk > 0:
                scaled_lots = 1

            requested_lots = requested_quantity // lot_size
            if requested_lots == 0 and requested_quantity > 0:
                requested_lots = 1

            final_lots = min(requested_lots, scaled_lots)

            # ✅ FIX 7: Ensure minimum 1 lot output when we have capital
            if final_lots <= 0 and balance > 0:
                final_lots = 1

            final_qty = final_lots * lot_size
            self._logger.info(
                f"✅ FINAL QTY: {final_qty} ({final_lots} lots × {lot_size})"
            )

            return final_qty
        except Exception as exc:
            self._logger.error(
                "Failure in RiskManager.suggest_position_size: %s",
                exc,
                exc_info=True,
            )
            return 0

    def set_lot_size_provider(
        self, lookup: Callable[[str], int] | None, *, symbol: str | None = None
    ) -> None:
        """Configure the resolver used for lot-size aware sizing."""

        self._lot_size_lookup = lookup
        self._lot_size_symbol = symbol

    def _resolve_lot_size(self, symbol: str | None) -> int:
        """Resolve lot size from the InstrumentManager provider wired by the app."""
        lookup = self._lot_size_lookup if callable(self._lot_size_lookup) else None
        target_symbol = symbol or self._lot_size_symbol or "NIFTY"
        if lookup is None:
            raise RuntimeError("lot size provider not configured")
        lot_size = int(lookup(target_symbol) or 0)
        if lot_size <= 0:
            raise ValueError(f"invalid lot size for {target_symbol}: {lot_size}")
        self._logger.info(
            "LOT_SIZE_RESOLVED underlying=%s lot_size=%s source=provider",
            "NIFTY" if "NIFTY" in str(target_symbol).upper() else target_symbol,
            lot_size,
        )
        return lot_size

    def record_fill(self, realized_pnl: float) -> None:  # pragma: no cover
        """Update realised PnL state and consecutive loss counters."""
        self._reset_daily_if_needed()
        self._refresh_realized_pnl()

    def record_rejection(self, reason: str) -> None:  # pragma: no cover
        """Apply a short cooldown after broker rejections."""
        code = canonical(reason)
        self._last_rejection = code
        if code in {"STALE", "COOLDOWN", "RISK_STATE", "TRADING_DISABLED", "MARGIN"}:
            return
        if code in SOFT:
            self._record_block(code)
            return
        if self.settings.cooldown_on_reject_seconds > 0:
            self._cooldown_until = datetime.now(timezone.utc) + timedelta(
                seconds=self.settings.cooldown_on_reject_seconds
            )
            self._switches.engage_cooldown(
                self.settings.cooldown_on_reject_seconds / 60.0
            )
        self._record_block(code)

    def cooldown_remaining(self) -> float:  # pragma: no cover
        remaining = 0.0
        if self._cooldown_until is not None:
            remaining = (
                self._cooldown_until - datetime.now(timezone.utc)
            ).total_seconds()
            if remaining <= 0:
                self._cooldown_until = None
                remaining = 0.0
        switch_remaining = self._switches.cooldown_remaining()
        combined = max(remaining, switch_remaining)
        if combined <= 0:
            return 0.0
        adjusted = combined - (COOLDOWN_SLOP_MS / 1000.0)
        return adjusted if adjusted > 0 else 0.0

    def reset_on_start(self, override: bool) -> None:  # pragma: no cover
        """Clear soft risk blocks and align override state."""
        self._soft_override = bool(override)
        self._cooldown_until = None
        self._last_rejection = None
        try:
            self._switches.engage_cooldown(0.0)
        except Exception as e:
            LOGGER.exception("Unhandled exception in risk state", exc_info=True)
            raise
        self._set_cooldown_metric(0.0)

    def snapshot(self) -> RiskSnapshot:  # pragma: no cover
        """Return the current risk snapshot."""
        self._reset_daily_if_needed()
        self._refresh_realized_pnl()
        return self._build_snapshot()

    def is_green(self) -> bool:  # pragma: no cover
        """Return ``True`` if no breakers/cooldowns are active."""
        snap = self.snapshot()
        if snap.breaker_tripped:
            self._last_rejection = "BREAKER"
            return False
        if snap.cooldown_remaining > 0:
            self._last_rejection = "COOLDOWN"
            return False
        # ── FIX: guard > 0 so that max_consecutive_losses=0 (disabled) does NOT
        # permanently block trading via `0 >= 0`.  Previously any bot configured
        # with max_consecutive_losses=0 was stuck in a permanent RISK BLOCK.
        if self.settings.max_consecutive_losses > 0 and snap.losses_in_row >= self.settings.max_consecutive_losses:
            self._last_rejection = (
                f"CONSECUTIVE_LOSSES:{snap.losses_in_row}/{self.settings.max_consecutive_losses}"
            )
            return False
        if snap.max_day_loss > 0 and snap.day_loss >= snap.max_day_loss:
            self._last_rejection = (
                f"DAY_LOSS_LIMIT:{snap.day_loss:.2f}/{snap.max_day_loss:.2f}"
            )
            return False
        effective_daily_realized = (
            snap.daily_realized - getattr(self, "_operator_reset_realized_baseline", 0.0)
        )
        if snap.daily_loss_limit > 0 and effective_daily_realized <= -snap.daily_loss_limit:
            self._last_rejection = (
                f"DAILY_REALIZED_LIMIT:{snap.daily_realized:.2f}/{-snap.daily_loss_limit:.2f}"
            )
            try:
                next_day = self._current_trading_day() + timedelta(days=1)
                reset_time = next_day.isoformat()
            except Exception:
                reset_time = "next_trading_day"
            log_once_or_throttled(
                self._logger,
                "risk_state_summary_daily_realized",
                "RISK_STATE_SUMMARY realized_pnl=%.2f realized_limit=%.2f trading_blocked=true reset_time=%s",
                snap.daily_realized,
                -snap.daily_loss_limit,
                reset_time,
                interval_sec=300.0,
                extra={"event": "RISK_STATE_SUMMARY", "realized_pnl": round(snap.daily_realized, 2), "realized_limit": round(-snap.daily_loss_limit, 2), "trading_blocked": True, "reset_time": reset_time},
            )
            return False
        max_trades = int(getattr(self.settings, "max_trades_per_day", 0) or 0)
        max_open = int(getattr(self.settings, "max_open_positions", 0) or 0)
        trades_today = int(getattr(self.position_manager, "trades_today", lambda: 0)() if callable(getattr(self.position_manager, "trades_today", None)) else 0)
        open_positions = len(getattr(self.position_manager, "get_open_positions", lambda: [])() or [])
        if max_trades > 0 and trades_today >= max_trades:
            # A daily entry-count cap is an entry-capacity limit, not a loss
            # circuit.  Latching the global breaker here also disarms unrelated
            # reducing/protective workflows and leaves the runtime in risk_halt
            # after exposure is flat.  Preserve the configured cap, but do not
            # promote an expected capacity condition into a nuclear breaker.
            self._last_rejection = f"MAX_TRADES:{trades_today}/{max_trades}"
            self._logger.info(
                "risk_capacity_reached",
                extra={
                    "event": "risk_capacity_reached",
                    "kind": "max_trades_per_day",
                    "trades_today": trades_today,
                    "max_trades": max_trades,
                },
            )
            return False
        if max_open > 0 and open_positions >= max_open:
            self._last_rejection = f"MAX_OPEN:{open_positions}/{max_open}"
            if open_positions > max_open:
                self._trip_breaker(f"max_open_positions breached: {open_positions}/{max_open}")
                self._logger.critical("risk_failsafe_triggered", extra={"event": "risk_failsafe_triggered", "kind": "max_open_positions"})
            else:
                self._logger.info("risk_capacity_reached", extra={"event": "risk_capacity_reached", "kind": "max_open_positions", "open_positions": open_positions, "max_open_positions": max_open})
            return False
        return True

    def force_shadow(self, enabled: bool) -> None:  # pragma: no cover
        """Record whether shadow (paper) mode is forced by the breaker."""
        self._shadow_forced = bool(enabled)

    def validate_close_position(
        self, *, symbol: str, exit_price: float | None = None
    ) -> tuple[bool, str]:  # pragma: no cover
        """Allow position-closing validation even when entry risk is halted."""
        self._reset_daily_if_needed()
        self._refresh_realized_pnl()
        # Closing/reducing exposure must remain available after an entry
        # breaker trips.  Entry risk is enforced in check_order(); this helper
        # must never turn a risk halt into a position-exit veto.
        return True, ""

    # ------------------------------------------------------------------
    def _check_per_trade_risk(self, signal: OrderSignal) -> bool:  # pragma: no cover
        stop_loss = signal.stop_loss
        if stop_loss is None:
            return False
        risk_per_unit = abs(signal.price - stop_loss)
        if risk_per_unit <= 0:
            return False
        allowed_risk = max(self.account_balance, 0.0) * (
            self.settings.per_trade_risk_pct / 100.0
        )
        if allowed_risk <= 0:
            return False
        return abs(risk_per_unit * signal.quantity) <= allowed_risk

    def _check_daily_loss_limit(self) -> bool:  # pragma: no cover
        loss = self._switches.day_loss()
        # The reconciled per-day switch is the canonical loss limit. Recomputing
        # from current broker funds here would silently relax a frozen cap after
        # an intraday deposit despite the explicit post-trade rebase guard.
        cap = max(float(self._switches.max_day_loss), 0.0)
        if cap <= 0:
            return True
        if loss >= cap:
            self._trip_breaker(f"Daily loss {loss:.2f} exceeded limit {cap:.2f}")
            return False
        return True

    def _reset_daily_if_needed(self) -> None:  # pragma: no cover
        now = datetime.now(timezone.utc)
        if now >= self._trading_day_start + timedelta(days=1):
            self._trading_day_start = self._current_trading_day()
            self._breaker_tripped = False
            self._breaker_reason = None
            if self.settings.breaker_auto_shadow:
                self._shadow_forced = False
            self._last_rejection = None
            self._breaker_alerted = False
            self._last_pnl_snapshot = float(self.position_manager.get_realized_pnl())
            self._switches.max_day_loss = self._configured_daily_loss_cap(
                self.account_balance
            )
            self._switches.reset_day()
            self._completed_trade_costs_today = 0.0
            self._operator_reset_trading_date = ""
            self._operator_reset_realized_baseline = 0.0
            self._operator_reset_cost_baseline = 0.0
            broker_realized = _resolve_broker_realized_pnl(
                self.position_manager, force=True
            )
            if broker_realized is not None:
                self._last_pnl_snapshot = broker_realized
                if abs(broker_realized) >= 1e-6:
                    self._switches.record_pnl(broker_realized)
                self._record_realized_pnl_metrics(
                    broker_realized, suppress_errors=True
                )
                self._trip_on_switch_breach()

    def _current_trading_day(self) -> datetime:  # pragma: no cover
        now = datetime.now(timezone.utc)
        reset_hour = int(self.settings.trading_day_reset_hour_utc)
        anchor = now.replace(hour=reset_hour, minute=0, second=0, microsecond=0)
        if now < anchor:
            anchor -= timedelta(days=1)
        return anchor

    def _refresh_realized_pnl(self) -> None:  # pragma: no cover
        """
        Refresh realized PnL tracking with ZOMBIE PROTECTION.
        Synchronizes with PositionManager without tripping breakers on startup history load.
        """
        broker_realized = _resolve_broker_realized_pnl(self.position_manager)
        current = (
            broker_realized
            if broker_realized is not None
            else float(self.position_manager.get_realized_pnl())
        )
        delta = current - self._last_pnl_snapshot

        if abs(delta) < 1e-6:
            return

        # [FIX] Zombie Data Protection applies only to the local ledger. Broker
        # account P&L is external capital truth and must reach the risk circuit.
        # If we see a massive drop AND we have the override enabled,
        # assume this is history loading and ignore the loss.
        is_override = self._soft_override or os.getenv("RISK__SOFT_OVERRIDE", "false").lower() == "true"

        # Threshold: If delta is negative and > 50% of daily limit (or just huge)
        # This catches the -11L restore event.
        if (
            broker_realized is None
            and is_override
            and delta < 0
            and abs(delta) > 5000
        ):
            self._logger.warning(
                f"🧟 ZOMBIE DATA DETECTED: PnL jumped from {self._last_pnl_snapshot:.2f} to {current:.2f} ({delta:.2f}). "
                "Ignoring this loss due to RISK__SOFT_OVERRIDE."
            )
            # Sync the snapshot BUT DO NOT record the loss to switches
            self._last_pnl_snapshot = current

            # Ensure breaker is clear
            if self._breaker_tripped:
                self._breaker_tripped = False
                self._breaker_reason = None
            return

        # Normal operation
        self._switches.record_pnl(delta)
        self._last_pnl_snapshot = current

        self._record_realized_pnl_metrics(
            current, suppress_errors=broker_realized is not None
        )
        if broker_realized is not None:
            self._logger.info(
                "DAY_PNL_REFRESHED_FROM_BROKER realized=%.2f delta=%.2f day_loss=%.2f",
                current,
                delta,
                self._switches.day_loss(),
                extra={
                    "event": "DAY_PNL_REFRESHED_FROM_BROKER",
                    "realized": current,
                    "delta": delta,
                    "day_loss": self._switches.day_loss(),
                    "source": "zerodha_margins_m2m",
                },
            )
        self._trip_on_switch_breach()

    def _record_realized_pnl_metrics(
        self, current: float, *, suppress_errors: bool = False
    ) -> None:
        """Publish daily realised P&L without altering risk state."""
        try:
            METRICS.set_live_pnl(book="primary", value=current)
        except Exception:
            self._logger.exception("P&L metric update failed", exc_info=True)
            if not suppress_errors:
                raise
        try:
            METRICS.set_pnl_breakdown(book="primary", realized=current)
        except Exception:
            self._logger.exception("P&L metric update failed", exc_info=True)
            if not suppress_errors:
                raise

    def _trip_on_switch_breach(self) -> None:
        """Trip the breaker for the current canonical switch state."""
        reason = self._switches.breach_reason()
        if reason:
            self._trip_breaker(self._format_switch_reason(reason))

    def _restore_operator_reset_baseline(self) -> None:
        """Restore today's explicit operator risk-budget baseline, if any."""
        reader = getattr(self.position_manager, "get_risk_circuit_state", None)
        if not callable(reader):
            return
        try:
            state = reader() or {}
        except Exception:
            return
        if not isinstance(state, Mapping):
            return
        today_reader = getattr(self.position_manager, "_trading_date_ist", None)
        today = (
            str(today_reader())
            if callable(today_reader)
            else datetime.now(timezone(timedelta(hours=5, minutes=30))).date().isoformat()
        )
        if str(state.get("trading_date") or "") != today:
            return
        self._operator_reset_trading_date = str(
            state.get("operator_reset_trading_date") or ""
        )
        self._operator_reset_realized_baseline = float(
            state.get("operator_reset_realized_baseline", 0.0) or 0.0
        )
        self._operator_reset_cost_baseline = max(
            float(state.get("operator_reset_cost_baseline", 0.0) or 0.0), 0.0
        )

    def operator_reset_daily_loss_budget(self) -> dict[str, float]:
        """Explicit one-time IST-day rebase; never erase trading loss history."""
        with _OPERATOR_RISK_RESET_LOCK:
            date_reader = getattr(self.position_manager, "_trading_date_ist", None)
            today = (
                str(date_reader())
                if callable(date_reader)
                else datetime.now(timezone(timedelta(hours=5, minutes=30))).date().isoformat()
            )
            if getattr(self, "_operator_reset_trading_date", "") == today:
                raise ValueError("daily_risk_reset_already_applied")
            state_reader = getattr(self.position_manager, "get_risk_circuit_state", None)
            if callable(state_reader):
                state = state_reader() or {}
                if (
                    isinstance(state, Mapping)
                    and str(state.get("trading_date") or "") == today
                    and str(state.get("operator_reset_trading_date") or "") == today
                ):
                    raise ValueError("daily_risk_reset_already_applied")

            broker_realized = _resolve_broker_realized_pnl(
                self.position_manager, force=True
            )
            realized = (
                broker_realized
                if broker_realized is not None
                else float(self.position_manager.get_realized_pnl())
            )
            if not math.isfinite(realized):
                raise ValueError("daily_risk_realized_pnl_unverified")
            costs = float(getattr(self, "_completed_trade_costs_today", 0.0) or 0.0)
            if not math.isfinite(costs):
                raise ValueError("daily_risk_costs_unverified")
            prior_day_loss = float(self._switches.day_loss())
            if not math.isfinite(prior_day_loss):
                raise ValueError("daily_risk_loss_unverified")

            # Persist the operator's explicit baseline before clearing the
            # loss circuit. A failed state write must never grant a fresh budget.
            writer = getattr(self.position_manager, "persist_risk_circuit_state", None)
            if not callable(writer):
                raise RuntimeError("daily_risk_persistence_unavailable")
            writer(
                operator_reset_realized_baseline=realized,
                operator_reset_cost_baseline=max(costs, 0.0),
                operator_reset_trading_date=today,
                daily_loss_cap=float(self._switches.max_day_loss),
                completed_trade_costs_today=max(costs, 0.0),
                consecutive_losses=int(self._switches.consecutive_losses()),
                loss_cooldown_until_epoch=float(self._switches.cooldown_until_epoch()),
            )
            self._operator_reset_realized_baseline = realized
            self._operator_reset_cost_baseline = max(costs, 0.0)
            self._operator_reset_trading_date = today
            self._last_pnl_snapshot = realized
            self._switches.rebase_day_pnl()
            # Resetting a daily loss allowance must not clear a breaker
            # raised by any OTHER safety subsystem.
            old_reason = str(getattr(self, "_breaker_reason", "") or "").lower()
            preserve_other_breaker = bool(getattr(self, "_breaker_tripped", False)) and not (
                "day loss" in old_reason or "daily loss" in old_reason
            )
            remaining_reason = self._switches.breach_reason()
            if remaining_reason:
                self._breaker_tripped = True
                self._breaker_reason = self._format_switch_reason(remaining_reason)
            elif not preserve_other_breaker:
                self._breaker_tripped = False
                self._breaker_reason = None
                self._breaker_alerted = False
                self._shadow_forced = False
            if not preserve_other_breaker:
                self._last_rejection = None
            self._logger.warning(
                "OPERATOR_DAILY_RISK_RESET prior_day_loss=%.2f realized_baseline=%.2f "
                "cost_baseline=%.2f streak=%d trading_date=%s",
                prior_day_loss,
                realized,
                costs,
                self._switches.consecutive_losses(),
                today,
                extra={
                    "event": "OPERATOR_DAILY_RISK_RESET",
                    "prior_day_loss": prior_day_loss,
                    "realized_baseline": realized,
                    "cost_baseline": costs,
                    "consecutive_losses": self._switches.consecutive_losses(),
                    "trading_date": today,
                },
            )
            return {
                "prior_day_loss": prior_day_loss,
                "realized_baseline": realized,
                "cost_baseline": costs,
                "new_day_loss": float(self._switches.day_loss()),
            }

    def _seed_day_pnl_from_persisted_state(self) -> None:
        """Seed the day-loss circuit from broker P&L or same-day local state.

        __post_init__ adopts the persisted realised P&L as _last_pnl_snapshot,
        so _refresh_realized_pnl() sees a zero delta and the day-loss circuit
        restarted at 0.00 while the real capital loss for the session was
        already booked. A mid-session redeploy therefore handed the bot a fresh
        full daily loss allowance. Seed the switches with the persisted amount
        when it belongs to the current trading day. A fresh broker account value
        takes precedence because it is the external capital authority.
        """
        manager = self.position_manager
        broker_realized = _resolve_broker_realized_pnl(manager, force=True)
        if broker_realized is not None:
            self._last_pnl_snapshot = broker_realized
            effective_realized = (
                broker_realized - getattr(self, "_operator_reset_realized_baseline", 0.0)
            )
            if abs(effective_realized) >= 1e-6:
                self._switches.record_pnl(effective_realized)
            self._logger.warning(
                "DAY_PNL_SEEDED_FROM_BROKER realized=%.2f day_loss=%.2f "
                "source=zerodha_margins_m2m",
                broker_realized,
                self._switches.day_loss(),
                extra={
                    "event": "DAY_PNL_SEEDED_FROM_BROKER",
                    "realized": broker_realized,
                    "day_loss": self._switches.day_loss(),
                    "source": "zerodha_margins_m2m",
                },
            )
            self._record_realized_pnl_metrics(
                broker_realized, suppress_errors=True
            )
            self._trip_on_switch_breach()
            return
        try:
            realized = float(manager.get_realized_pnl())
        except Exception:  # noqa: BLE001 - risk init must not fail on accounting
            return
        if abs(realized) < 1e-6:
            return
        session_date = getattr(manager, "_pnl_trading_date", None)
        today = None
        resolver = getattr(manager, "_trading_date_ist", None)
        if callable(resolver):
            with suppress(Exception):
                today = str(resolver())
        if not session_date:
            circuit_reader = getattr(manager, "get_risk_circuit_state", None)
            if callable(circuit_reader):
                with suppress(Exception):
                    circuit_state = circuit_reader() or {}
                    if isinstance(circuit_state, Mapping):
                        session_date = circuit_state.get("trading_date")
        if not session_date or not today or str(session_date) != today:
            baseline_guard = getattr(manager, "require_pnl_session_baseline", None)
            if callable(baseline_guard):
                with suppress(Exception):
                    baseline_guard(True)
            self._logger.warning(
                "DAY_PNL_SEED_SKIPPED realized=%.2f session_date=%s today=%s",
                realized,
                session_date,
                today,
                extra={
                    "event": "DAY_PNL_SEED_SKIPPED",
                    "realized": realized,
                    "session_date": session_date,
                    "today": today,
                },
            )
            return
        effective_realized = realized - getattr(self, "_operator_reset_realized_baseline", 0.0)
        if abs(effective_realized) >= 1e-6:
            self._switches.record_pnl(effective_realized)
        self._logger.warning(
            "DAY_PNL_SEEDED_FROM_RESTART realized=%.2f day_loss=%.2f trading_date=%s",
            realized,
            self._switches.day_loss(),
            today,
            extra={
                "event": "DAY_PNL_SEEDED_FROM_RESTART",
                "realized": realized,
                "day_loss": self._switches.day_loss(),
                "trading_date": today,
            },
        )
        reason = self._switches.breach_reason()
        if reason:
            self._trip_breaker(self._format_switch_reason(reason))

    def _restore_risk_circuit_from_persisted_state(self) -> None:
        """Restore same-day transaction costs, loss streak and cooldown.

        PositionManager realised P&L is gross, so the cost deductions applied by
        record_completed_trade() were lost on restart and handed back part of
        the daily loss allowance. The loss streak and cooldown were likewise
        in-memory only. Both live in the existing ``_risk_runtime`` payload.
        """
        reader = getattr(self.position_manager, "get_risk_circuit_state", None)
        if not callable(reader):
            return
        try:
            state = reader() or {}
        except Exception:  # noqa: BLE001 - risk init must not fail on accounting
            return
        if not isinstance(state, dict) or not state:
            return
        trading_day = str(state.get("trading_date") or "")
        today_reader = getattr(self.position_manager, "_trading_date_ist", None)
        today = (
            str(today_reader())
            if callable(today_reader)
            else datetime.now(timezone(timedelta(hours=5, minutes=30))).date().isoformat()
        )
        if trading_day and trading_day != today:
            return
        persisted_cap = _finite_float(state.get("daily_loss_cap"))
        if persisted_cap is not None and persisted_cap > 0.0:
            self._switches.max_day_loss = persisted_cap
        costs = abs(float(state.get("completed_trade_costs_today", 0.0) or 0.0))
        if costs > 0:
            self._completed_trade_costs_today = costs
            effective_costs = max(costs - getattr(self, "_operator_reset_cost_baseline", 0.0), 0.0)
            if effective_costs > 0:
                self._switches.record_pnl(-effective_costs)
        self._switches.restore_runtime(
            consecutive_losses=int(state.get("consecutive_losses", 0) or 0),
            cooldown_until_epoch=float(state.get("loss_cooldown_until_epoch", 0.0) or 0.0),
        )
        self._logger.warning(
            "RISK_CIRCUIT_RESTORED costs=%.2f streak=%d cooldown_s=%.0f",
            costs,
            self._switches.consecutive_losses(),
            self._switches.cooldown_remaining(),
            extra={
                "event": "RISK_CIRCUIT_RESTORED",
                "completed_trade_costs_today": costs,
                "consecutive_losses": self._switches.consecutive_losses(),
                "cooldown_remaining": self._switches.cooldown_remaining(),
            },
        )
        reason = self._switches.breach_reason()
        if reason:
            self._trip_breaker(self._format_switch_reason(reason))

    def _persist_risk_circuit_state(self) -> None:
        writer = getattr(self.position_manager, "persist_risk_circuit_state", None)
        if not callable(writer):
            return
        try:
            writer(
                daily_loss_cap=float(self._switches.max_day_loss),
                completed_trade_costs_today=float(
                    getattr(self, "_completed_trade_costs_today", 0.0) or 0.0
                ),
                consecutive_losses=int(self._switches.consecutive_losses()),
                loss_cooldown_until_epoch=float(self._switches.cooldown_until_epoch()),
                operator_reset_realized_baseline=float(
                    getattr(self, "_operator_reset_realized_baseline", 0.0)
                ),
                operator_reset_cost_baseline=float(getattr(self, "_operator_reset_cost_baseline", 0.0)),
                operator_reset_trading_date=str(getattr(self, "_operator_reset_trading_date", "")),
            )
        except Exception:  # noqa: BLE001 - persistence must not break trading
            self._logger.warning("RISK_CIRCUIT_PERSIST_FAILED", exc_info=True)

    def record_completed_trade(
        self, net_pnl: float, estimated_costs: float = 0.0
    ) -> None:
        """Feed one completed trade into the daily-loss and loss-streak circuits.

        PositionManager realised P&L is gross of charges (it must stay gross to
        reconcile against the broker's ``realised`` field), so the day-loss
        circuit under-counted real capital loss by the full round-trip cost and
        tripped late. The completed-trade outcome already carries the canonical
        cost estimate, so the charges are applied here as a day-P&L correction.
        The loss streak is advanced once per trade, not once per exit slice.
        """
        costs = abs(float(estimated_costs or 0.0))
        if costs > 0:
            self._switches.record_pnl(-costs)
            self._completed_trade_costs_today = (
                float(getattr(self, "_completed_trade_costs_today", 0.0) or 0.0) + costs
            )
        self._switches.record_trade_result(float(net_pnl))
        self._persist_risk_circuit_state()
        reason = self._switches.breach_reason()
        if reason:
            self._trip_breaker(self._format_switch_reason(reason))

    def _trip_breaker(self, reason: str) -> None:  # pragma: no cover
        # A session/soft override must not suppress a new authoritative loss
        # or exposure breach and its protective alert/flatten callback.
        if self._breaker_tripped:
            return
        self._breaker_tripped = True
        self._breaker_reason = reason
        self._last_trip_time = datetime.now(timezone.utc)
        self._schedule_breaker_alert(reason)
        if self.settings.breaker_auto_shadow:
            self._shadow_forced = True
        snapshot = self._build_snapshot()
        if self.alert_callback is not None:
            try:
                self.alert_callback(reason, snapshot)
            except Exception as e:
                self._logger.exception("Unhandled exception in risk manager", exc_info=True)
                raise

    def _schedule_breaker_alert(self, reason: str) -> None:
        """Schedule asynchronous alert dispatch when the breaker trips."""
        if self.breaker_alert_sender is None:
            return
        if self._breaker_alerted:
            return
        try:
            loop = asyncio.get_running_loop()
            # [ROBUSTNESS] Ensure loop is actually running
            if loop.is_closed():
                raise RuntimeError("Loop is closed")
        except RuntimeError:
            self._logger.debug(
                "Breaker alert skipped: no async loop in current thread",
                extra={"event": "risk_breaker_alert_no_loop", "reason": reason},
            )
            return
        try:
            task = loop.create_task(
                self._send_breaker_alert(reason),
                name="risk-breaker-alert",
            )
        except Exception:
            return
        self._breaker_alerted = True
        task.add_done_callback(
            lambda completed: self._log_alert_result(completed, reason)
        )

    async def _send_breaker_alert(self, reason: str) -> None:
        sender = self.breaker_alert_sender
        if sender is None:
            return
        try:
            await sender(reason)
        except Exception as exc:
            self._logger.error(
                "Failure in RiskManager._send_breaker_alert: %s",
                exc,
                extra={"event": "risk_breaker_alert_error", "reason": reason},
                exc_info=exc,
            )

    def _log_alert_result(self, task: asyncio.Future[Any], reason: str) -> None:
        if task.cancelled():
            self._breaker_alerted = False
            return
        exc = task.exception()
        if exc is not None:
            self._breaker_alerted = False

    def _format_switch_reason(self, reason: str) -> str:
        lowered = reason.lower()
        if "day loss" in lowered:
            loss = self._switches.day_loss()
            limit = self._switches.max_day_loss
            if limit > 0:
                return f"Daily loss limit reached ({loss:.2f}/{limit:.2f})"
            return "Daily loss limit reached"
        if "consecutive" in lowered:
            current_losses = self._switches.consecutive_losses()
            max_losses = self.settings.max_consecutive_losses
            if max_losses > 0:
                return (
                    "Consecutive loss limit reached " f"({current_losses}/{max_losses})"
                )
            return "Consecutive loss limit reached"
        return reason

    def _build_snapshot(self) -> RiskSnapshot:  # pragma: no cover
        switch_snap = self._switches.snapshot()
        cooldown = self.cooldown_remaining()
        self._set_cooldown_metric(cooldown)
        if switch_snap.max_day_loss > 0:
            limit = switch_snap.max_day_loss
        else:
            pct_cap = max(self.account_balance, 0.0) * (
                self._daily_loss_limit_pct() / 100.0
            )
            limit = max(pct_cap, 0.0)
        return RiskSnapshot(
            daily_realized=self._last_pnl_snapshot,
            daily_loss_limit=limit,
            day_loss=switch_snap.day_loss,
            max_day_loss=switch_snap.max_day_loss,
            losses_in_row=switch_snap.consecutive_losses,
            cooldown_remaining=cooldown,
            breaker_tripped=self._breaker_tripped,
            breaker_reason=self._breaker_reason,
            shadow_forced=self._shadow_forced,
            per_trade_risk_pct=self.settings.per_trade_risk_pct,
            last_rejection=self._last_rejection,
            timestamp=datetime.now(timezone.utc),
        )

    def _record_block(self, reason: str) -> None:  # pragma: no cover
        code = canonical(reason)
        self._last_rejection = code if code != "OK" else reason
        try:
            self._m_blocks.inc()
        except Exception as e:
            self._logger.exception("Unhandled exception in risk manager", exc_info=True)
            raise
        self._logger.warning(
            "RISK GATE BLOCK (soft)",
            extra={
                "reason": code,
                "breaker": self._breaker_tripped,
                "cooldown": self.cooldown_remaining(),
                "symbol": getattr(self, "_lot_size_symbol", None),
                "event": "risk_gate_block",
            },
        )

    def _set_cooldown_metric(self, value: float) -> None:  # pragma: no cover
        try:
            self._m_cooldown.set(value)
        except Exception as e:
            self._logger.exception("Unhandled exception in risk manager", exc_info=True)
            raise

    def _daily_loss_limit_pct(self) -> float:  # pragma: no cover
        return getattr(
            self.settings,
            "daily_loss_pct",
            getattr(self.settings, "daily_pnl_cap_pct", 0.0),
        )

    def _daily_profit_target_pct(self) -> float:  # pragma: no cover
        return getattr(
            self.settings,
            "daily_profit_pct",
            getattr(self.settings, "daily_profit_target_pct", 0.0),
        )


@dataclass(slots=True)
class RiskState:
    """Microstructure-aware kill-switch and drawdown tracker."""

    quote_stale_ms_threshold: int
    spread_widen_mult: float
    max_intraday_dd: float
    max_consecutive_losses: int
    _window_ns: int = field(init=False, default=60_000_000_000)
    _last_tick_ns: int = field(init=False, default=-1)
    _spread_history: deque[tuple[int, float]] = field(init=False, default_factory=deque)
    _median_spread: float = field(init=False, default=0.0)
    _peak_equity: float = field(init=False, default=0.0)
    _current_equity: float = field(init=False, default=0.0)
    _last_realized: float = field(init=False, default=0.0)
    _consecutive_losses: int = field(init=False, default=0)
    _reasons: set[str] = field(init=False, default_factory=set)
    _initialized_equity: bool = field(init=False, default=False)
    _data_hub: "DataHub | None" = field(init=False, default=None, repr=False)
    _data_symbol: str | None = field(init=False, default=None, repr=False)

    def on_tick(self, bid: float, ask: float, ts_ns: int) -> None:
        """Update spread statistics and latency guards from the latest quote."""
        if ask <= bid:
            return
        spread = ask - bid
        self._last_tick_ns = ts_ns
        self._spread_history.append((ts_ns, spread))
        cutoff = ts_ns - self._window_ns
        while self._spread_history and self._spread_history[0][0] < cutoff:
            self._spread_history.popleft()
        spreads = [entry[1] for entry in self._spread_history]
        if spreads:
            self._median_spread = median(spreads)
        self._evaluate_spread(spread)
        self._reasons.discard("STALE")

    def on_trade_update(self, realized_pnl: float, unrealized_pnl: float) -> None:
        """Record realized/unrealized PnL for drawdown tracking."""
        equity = realized_pnl + unrealized_pnl
        if not self._initialized_equity:
            self._peak_equity = equity
            self._initialized_equity = True
        else:
            self._peak_equity = max(self._peak_equity, equity)
        self._current_equity = equity
        drawdown = equity - self._peak_equity
        dd_limit = -abs(self.max_intraday_dd)
        if drawdown <= dd_limit:
            self._reasons.add("DD")
        else:
            self._reasons.discard("DD")

        delta_realized = realized_pnl - self._last_realized
        if delta_realized < 0:
            self._consecutive_losses += 1
        elif delta_realized > 0:
            self._consecutive_losses = 0
        self._last_realized = realized_pnl
        if self._consecutive_losses >= self.max_consecutive_losses > 0:
            self._reasons.add("LOSER_STREAK")
        else:
            self._reasons.discard("LOSER_STREAK")

        # Optional telemetry must not prevent the authoritative risk update.
        try:
            METRICS.set_pnl_breakdown(
                book="primary", realized=realized_pnl, unrealized=unrealized_pnl
            )
        except Exception:
            get_logger(__name__).exception("Risk PnL telemetry update failed")

    def should_trade(self, now_ns: int | None = None) -> tuple[bool, frozenset[str]]:
        """Return whether trading is allowed and current block reasons."""
        if now_ns is None:
            now_ns = time.time_ns()
        stale_reason: str | None = None
        hub = self._data_hub
        symbol = self._data_symbol or ""
        if hub is not None and symbol:
            try:
                fresh, _meta = hub.is_fresh(symbol)
            except Exception:
                fresh = True
            if not fresh:
                # 🔧 Adaptive tolerance for polling / throttled feeds
                poll_s = getattr(self, "_poll_interval_s", None)
                if poll_s is not None and self._last_tick_ns > 0:
                    age_ms = (now_ns - self._last_tick_ns) / 1_000_000
                    # Allow up to 3× poll interval before declaring STALE
                    if age_ms > max(self.quote_stale_ms_threshold, poll_s * 3000):
                        stale_reason = "STALE"
                else:
                    stale_reason = "STALE"
        else:
            if self._last_tick_ns < 0:
                # The first-tick exemption applies only to quote staleness,
                # not to confirmed drawdown or loss-streak reasons.
                return not self._reasons, frozenset(self._reasons)

            else:
                age_ms = (now_ns - self._last_tick_ns) / 1_000_000
                if age_ms > self.quote_stale_ms_threshold:
                    stale_reason = "STALE"

        if stale_reason:
            self._reasons.add(stale_reason)
        else:
            self._reasons.discard("STALE")
        allowed = not self._reasons
        return allowed, frozenset(self._reasons)

    def reset_staleness(self) -> None:
        """
        Reset transient staleness state.

        Called after stream restart / rehydration to avoid
        permanent STALE risk blocks.
        """
        self._last_tick_ns = -1
        self._reasons.discard("STALE")

    def _evaluate_spread(self, spread: float) -> None:
        if self._median_spread <= 0:
            self._reasons.discard("WIDE_SPREAD")
            return
        if spread > self._median_spread * self.spread_widen_mult:
            self._reasons.add("WIDE_SPREAD")
        else:
            self._reasons.discard("WIDE_SPREAD")

    def attach_data_hub(
        self, hub: "DataHub | None", *, symbol: str | None = None
    ) -> None:
        """Attach the shared data hub for delegated freshness checks."""
        self._data_hub = hub
        if hub is None:
            self._data_symbol = None
            return
        if symbol is None:
            self._data_symbol = None
            return
        try:
            normalized = hub.normalize(symbol)
        except Exception:
            normalized = str(symbol or "").strip().upper()
        self._data_symbol = normalized or None


__all__ = ["OrderSignal", "RiskManager", "RiskSnapshot", "RiskState"]
