"""File purpose:
    Bind the canonical bracket authority to the canonical order-entry gate.

Key responsibilities:
    - Register the active bracket manager as the unresolved-exit provider.
    - Preserve a compatibility fallback for noncanonical external test doubles.
    - Resolve live-mode consistently before durable bracket-state enforcement.
    - Surface position/reconciliation lifecycle blockers to the native entry gate.
    - Read the OrderManager's canonical position owner; fail closed on missing
      or failed LIVE position-safety evidence.
    - Keep active virtual brackets supplied with fresh canonical market data.
    - Forward the original protection tick to read-only full-lot research
      without introducing another quote cache or stop authority.
    - Discard prior-tick exit quotes when a new tick has no matching BBO.
    - Preserve the prior valid quote when core rejects pre-fill or older
      exchange-time events; clear BBO for unmatched valid live price updates.
    - Count optional trail assessments in existing per-bracket state to
      distinguish missed dispatch from a legitimate no-ratchet decision.
    - Select adaptive exclusively in LIVE when enabled; use verified tiers
      only under an explicit adaptive opt-out.

Operational constraints:
    - Production wiring must use the native provider contract, not method replacement.
    - Protective exits must remain executable while new entries are blocked.
    - LIVE executions must never persist bracket state to ephemeral storage.
    - Market-data recovery must reuse MDM freshness policy and fallback ownership.
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import suppress
from enum import Enum
from typing import Any, Mapping, Sequence

import nifty_scalper_bot.execution.market_aware_profit_extension as _profit_extension
from nifty_scalper_bot.execution import bracket_core as _core
from nifty_scalper_bot.execution.position_snapshot import BrokerExposureState
from nifty_scalper_bot.execution.readiness import is_pnl_diagnostic_reason
from nifty_scalper_bot.execution.runtime_bracket_manager import RuntimeBracketManager
from nifty_scalper_bot.utils.symbols import normalize_symbol

_TRUTHY = {"1", "true", "yes", "y", "on", "live"}


def _env_truthy(name: str) -> bool:
    """Return True when an environment variable carries a truthy operator value."""
    return str(os.getenv(name, "") or "").strip().lower() in _TRUTHY


def _running_under_test_harness() -> bool:
    """Return True only for explicit pytest/test harness execution.

    This is deliberately environment-based rather than importing pytest or checking
    installed packages. Production hosts may have pytest installed for validation,
    but they should not be treated as tests unless a test runner marks the process.
    """
    return bool(os.getenv("PYTEST_CURRENT_TEST")) or _env_truthy("NSB_TEST_MODE")


def _order_manager_position_manager(order_manager: Any) -> Any | None:
    # OrderManager owns its PositionManager as _positions. Compatibility
    # aliases must never shadow that canonical live owner.
    if hasattr(order_manager, "_positions"):
        return getattr(order_manager, "_positions", None)
    for name in ("_position_manager", "position_manager", "positions"):
        value = getattr(order_manager, name, None)
        if value is not None:
            return value
    return None


def _call_blocker(source: Any, method_name: str) -> Any | None:
    method = getattr(source, method_name, None)
    if not callable(method):
        return None
    return method()


def _call_sequence(source: Any, names: Sequence[str]) -> list[Any]:
    for name in names:
        method = getattr(source, name, None)
        if callable(method):
            value = method()
            if value is None:
                raise TypeError(f"{name} returned no position snapshot")
        else:
            value = getattr(source, name, None)
        if value is None:
            continue
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{name} returned an invalid position snapshot")
        return list(value)
    return []


def _block(reason: str, *, source: str, **details: Any) -> dict[str, Any]:
    return {
        "block_reason": str(reason),
        "block_source": source,
        "broker_attempted": False,
        "retryable": False,
        **details,
    }


def _synthetic_position_blocker(position_manager: Any) -> dict[str, Any] | None:
    failures = int(getattr(position_manager, "_consecutive_reconcile_failures", 0) or 0)
    last_error = getattr(position_manager, "_last_reconcile_error", None)
    if failures > 0 or last_error:
        return _block(
            "position_reconciliation_unhealthy",
            source="position_manager_reconciliation_state",
            consecutive_reconcile_failures=failures,
            last_reconcile_error=last_error,
        )

    positions = _call_sequence(
        position_manager,
        ("get_open_positions", "get_all_positions", "open_positions"),
    )
    if any(
        not isinstance(getattr(position, "symbol", None), str)
        or not str(position.symbol).strip()
        for position in positions
    ):
        raise TypeError("position snapshot contains an invalid position")
    unmanaged = [
        getattr(position, "symbol", None)
        for position in positions
        if getattr(position, "order_id", None) in (None, "")
    ]
    unmanaged = [str(symbol) for symbol in unmanaged if symbol]
    if unmanaged:
        return _block(
            "broker_synced_unmanaged_position",
            source="position_manager_positions",
            unmanaged_position_count=len(unmanaged),
            unmanaged_symbols=unmanaged[:5],
        )
    return None


class BoundBracketManager(RuntimeBracketManager):
    """Bracket authority that configures the OrderManager native entry gate."""

    def _capture_same_tick_cached_quote(
        self,
        symbol: str,
        ltp: float,
        exchange_ts: float | None,
    ) -> bool:
        """Capture a quote only when the SSOT matches this protection tick."""
        source = getattr(self, "_market_data", None)
        getter = (
            getattr(source, "get_latest_tick", None) if source is not None else None
        )
        if not callable(getter):
            return False
        try:
            cached = getter(symbol)
        except Exception:
            return False
        if not isinstance(cached, Mapping):
            return False
        cached_symbol = cached.get("symbol")
        if cached_symbol and normalize_symbol(str(cached_symbol)) != symbol:
            return False
        try:
            cached_ltp = float(
                cached.get("ltp")
                or cached.get("last_price")
                or cached.get("price")
                or 0.0
            )
            current_ltp = float(ltp)
        except (TypeError, ValueError, OverflowError):
            return False
        if (
            not _profit_extension._positive(cached_ltp)
            or not _profit_extension._positive(current_ltp)
            or abs(cached_ltp - current_ltp) > 1e-9
        ):
            return False
        if exchange_ts is None:
            # LTP equality without a clock cannot identify an executable BBO.
            return False
        if exchange_ts is not None:
            cached_ts = _core.tick_exchange_epoch(cached)
            try:
                current_ts = float(exchange_ts)
            except (TypeError, ValueError, OverflowError):
                return False
            if cached_ts is None or abs(float(cached_ts) - current_ts) > 0.001:
                return False
        return bool(self._capture_exit_quote(symbol, cached))

    def on_tick(
        self,
        symbol: str,
        ltp: float,
        exchange_ts: float | None = None,
        *,
        defer_submission: bool = False,
        tick: Mapping[str, Any] | None = None,
    ) -> None:
        """Never evaluate a new protection tick using a previous tick's BBO."""
        normalized = normalize_symbol(symbol)
        # An old exchange event can arrive just after a broker-confirmed fill.
        # The canonical core rejects its price; do not let that same event
        # overwrite (or clear) the watchdog's previously valid quote first.
        now_ts = time.time()
        with self._lock:
            rejected_prefill = any(
                bracket is not None
                and bracket.entry_confirmed
                and bracket.remaining_quantity > 0
                and self._is_replayed_protection_tick(bracket, exchange_ts, now_ts)
                for entry_id in self._symbol_map.get(normalized, ())
                if (bracket := self._brackets.get(entry_id)) is not None
            )
        if rejected_prefill:
            super().on_tick(
                symbol,
                ltp,
                exchange_ts,
                defer_submission=defer_submission,
                tick=tick,
            )
            return
        captured = False
        if isinstance(tick, Mapping):
            tick_symbol = tick.get("symbol")
            tick_ltp = tick.get("ltp") or tick.get("last_price") or tick.get("price")
            try:
                current_ltp = float(ltp)
                observed_ltp = float(tick_ltp) if tick_ltp is not None else 0.0
                same_ltp = (
                    bool(_profit_extension._positive(current_ltp))
                    and bool(_profit_extension._positive(observed_ltp))
                    and abs(observed_ltp - current_ltp) <= 1e-9
                )
                tick_ts = _core.tick_exchange_epoch(tick)
                same_event = exchange_ts is None or (
                    tick_ts is not None
                    and abs(float(tick_ts) - float(exchange_ts)) <= 0.001
                )
            except (TypeError, ValueError, OverflowError):
                same_ltp = False
                same_event = False
            if (
                (not tick_symbol or normalize_symbol(str(tick_symbol)) == normalized)
                and same_ltp
                and same_event
            ):
                captured = bool(self._capture_exit_quote(normalized, tick))
        if not captured:
            captured = self._capture_same_tick_cached_quote(
                normalized, ltp, exchange_ts
            )
        if not captured and (
            isinstance(tick, Mapping)
            or (
                self._is_live_execution()
                and _profit_extension._positive(ltp) is not None
            )
        ):
            # A new live price without an attested matching book must not
            # reuse the previous tick's BBO, even through the legacy adapter.
            # Canonical hard SL/TP retains its LTP fallback; the resting
            # broker stop is never cancelled here.
            with self._lock:
                self._exit_quotes.pop(normalized, None)
        super().on_tick(
            symbol,
            ltp,
            exchange_ts,
            defer_submission=defer_submission,
            tick=tick,
        )

    def _evaluate_exit_fast(
        self,
        bracket: Any,
        ltp: float,
        *,
        committed_sl: float | None = None,
    ) -> Any:
        """Apply market-aware extension only after canonical FINAL_TP evaluation."""
        action = super()._evaluate_exit_fast(bracket, ltp, committed_sl=committed_sl)
        if (
            not isinstance(action, Mapping)
            or str(action.get("type") or "") != "FINAL_TP"
        ):
            return action
        try:
            return _profit_extension.extend_final_target_if_supported(
                self,
                bracket,
                float(ltp),
                action,
            )
        except Exception as exc:  # noqa: BLE001 - fail closed to canonical FINAL_TP
            _profit_extension.LOGGER.error(
                "PROFIT_EXTENSION_EVALUATION_FAILED symbol=%s error=%s",
                getattr(bracket, "symbol", ""),
                exc,
                extra={
                    "event": "PROFIT_EXTENSION_EVALUATION_FAILED",
                    "symbol": getattr(bracket, "symbol", ""),
                    "error_type": type(exc).__name__,
                },
                exc_info=exc,
            )
            return action

    def _sync_exchange_protective_stop(self, bracket: Any) -> bool:
        """Only batch same-position trailing proposals in this thread.

        Other threads, positions and emergency protection calls continue to
        reach the canonical broker owner without being deferred.
        """
        local = getattr(self, "_trail_sync_context", None)
        batch = getattr(local, "batch", None) if local is not None else None
        if batch is not None and batch["bracket"] is bracket:
            batch["requested"] = True
            return False
        return bool(super()._sync_exchange_protective_stop(bracket))

    def _apply_trailing_math(self, bracket: Any) -> bool:
        """Select one optional trail policy and synchronize its proposal once.

        Ratchets remain monotonic. Synchronize once after all proposals even if
        an optional assessment errors; never hold the bracket lock across I/O.
        """
        local = getattr(self, "_trail_sync_context", None)
        if local is None:
            local = threading.local()
            self._trail_sync_context = local
        previous = getattr(local, "batch", None)
        batch = {"bracket": bracket, "requested": False}
        local.batch = batch
        try:
            ltp = _profit_extension._positive(getattr(bracket, "last_ltp", None))
            # Adaptive exclusively owns optional LIVE ratchets when enabled,
            # including NOOPs. Verified tiers require explicit adaptive opt-out;
            # neither policy may bypass protection or run a second sync.
            adaptive_selected = _profit_extension.adaptive_profit_lock_enabled(self)
            broker_live = bool(self._is_live_execution())
            policy_config = getattr(bracket, "trailing_config", None)
            selected = (
                "adaptive_only"
                if adaptive_selected
                else ("verified_tiers_live" if broker_live else "legacy_paper")
            )
            if isinstance(policy_config, dict):
                # One bounded integer per evaluated tick. No broker I/O,
                # persistence write or additional policy decision.
                try:
                    evaluated = int(
                        policy_config.get("_optional_trail_eval_count") or 0
                    )
                except (TypeError, ValueError, OverflowError):
                    evaluated = 0
                policy_config["_optional_trail_eval_count"] = min(
                    1000000, max(0, evaluated) + 1
                )
                if policy_config.get("_optional_trail_owner") != selected:
                    policy_config["_optional_trail_owner"] = selected
                    _profit_extension.LOGGER.info(
                        "OPTIONAL_TRAIL_OWNER_SELECTED symbol=%s policy=%s "
                        "activation_r=%s",
                        getattr(bracket, "symbol", ""),
                        selected,
                        self._trail_activation_r(bracket),
                    )

            if adaptive_selected:
                # A legitimate adaptive NOOP is a policy decision, never an
                # invitation for competing tiers to tighten the same stop.
                if ltp is None:
                    return False
                try:
                    return bool(
                        _profit_extension.tighten_adaptive_profit_lock(
                            self, bracket, ltp
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - hard stop survives
                    _profit_extension.LOGGER.warning(
                        "ADAPTIVE_PROFIT_LOCK_SKIPPED symbol=%s error_type=%s",
                        getattr(bracket, "symbol", ""),
                        type(exc).__name__,
                    )
                    return False

            if broker_live:
                if ltp is None:
                    return False
                try:
                    # Only an explicit adaptive opt-out may select verified
                    # live tiers. LTP-only legacy trailing is never used.
                    return bool(
                        _profit_extension.tighten_verified_tier_fallback(
                            self, bracket, ltp
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    _profit_extension.LOGGER.warning(
                        "VERIFIED_TIER_FALLBACK_SKIPPED symbol=%s error_type=%s",
                        getattr(bracket, "symbol", ""),
                        type(exc).__name__,
                    )
                    return False

            # Paper/replay compatibility retains the historical tiered path.
            # The exchange-stop owner remains unchanged in all modes.
            canonical_changed = bool(super()._apply_trailing_math(bracket))
            if ltp is None:
                return canonical_changed
            try:
                market_changed = _profit_extension.tighten_market_aware_floor(
                    self, bracket, ltp
                )
            except Exception as exc:  # noqa: BLE001 - preserve canonical SL
                _profit_extension.LOGGER.warning(
                    "PROFIT_TIGHTEN_EVALUATION_FAILED symbol=%s error_type=%s",
                    getattr(bracket, "symbol", ""),
                    type(exc).__name__,
                )
                market_changed = False
            return canonical_changed or market_changed
        finally:
            local.batch = previous
            if batch["requested"]:
                try:
                    # The resting exchange order remains authoritative until
                    # a broker-confirmed modification replaces its trigger.
                    super()._sync_exchange_protective_stop(bracket)
                except Exception as exc:  # noqa: BLE001
                    _profit_extension.LOGGER.error(
                        "TRAIL_BATCH_EXCHANGE_SYNC_FAILED symbol=%s error_type=%s",
                        getattr(bracket, "symbol", ""),
                        type(exc).__name__,
                    )

    def confirm_entry_fill(
        self,
        order_id: str,
        fill_price: float,
        filled_qty: int | None = None,
    ) -> Any:
        """Capture market baselines only after canonical fill activation succeeds."""
        result = super().confirm_entry_fill(order_id, fill_price, filled_qty)
        bracket = None
        getter = getattr(self, "get_bracket", None)
        if callable(getter):
            with suppress(Exception):
                bracket = getter(order_id)
        if bracket is None or not bool(getattr(bracket, "entry_confirmed", False)):
            return result
        try:
            changed = _profit_extension.capture_entry_market_baseline(self, bracket)
            if changed:
                saver = getattr(self, "save_state", None)
                if callable(saver):
                    saver()
        except (
            Exception
        ) as exc:  # noqa: BLE001 - baseline is optional, protection is not
            _profit_extension.LOGGER.debug(
                "PROFIT_EXTENSION_BASELINE_CAPTURE_FAILED symbol=%s error=%s",
                getattr(bracket, "symbol", ""),
                exc,
            )
        return result

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # State is initialized before the inherited exit watchdog starts. The
        # dedicated market-data watchdog is started only after canonical bracket
        # construction is complete and only when the market-data owner exposes
        # the canonical freshness/recovery contract.
        self._trail_sync_context = threading.local()
        self._bracket_stale_refresh_at: dict[str, float] = {}
        try:
            refresh_interval = float(
                os.getenv("BRACKET_STALE_REFRESH_MIN_INTERVAL_SEC", "1.0") or 1.0
            )
        except (TypeError, ValueError):
            refresh_interval = 1.0
        self._bracket_stale_refresh_min_interval_seconds = max(0.25, refresh_interval)
        self._bracket_market_data_thread: threading.Thread | None = None
        super().__init__(*args, **kwargs)
        if self._supports_bracket_market_data_watchdog():
            self._bracket_market_data_thread = threading.Thread(
                target=self._bracket_market_data_watchdog_loop,
                name="bracket-market-data-watchdog",
                daemon=True,
            )
            self._bracket_market_data_thread.start()

    def shutdown(self) -> None:
        """Stop canonical bracket workers, including stale-data recovery."""
        super().shutdown()
        worker = self._bracket_market_data_thread
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=1.0)

    def _market_data_freshness_owner(self) -> Any | None:
        """Return canonical MDM behind the DataHub facade when available."""
        source = getattr(self, "_market_data", None)
        if source is None:
            return None
        return getattr(source, "_mdm", None) or source

    def _supports_bracket_market_data_watchdog(self) -> bool:
        """Return whether the bound market-data owner can perform stale recovery."""
        mdm = self._market_data_freshness_owner()
        if mdm is None:
            return False
        return all(
            callable(getattr(mdm, name, None))
            for name in (
                "time_since_last_tick",
                "_ltp_stale_threshold_for_symbol",
                "request_fallback_refresh",
            )
        )

    def _active_bracket_market_data_symbols(self) -> set[str]:
        """Snapshot symbols whose virtual protection still depends on live price."""
        with self._lock:
            symbols = {
                normalize_symbol(bracket.symbol)
                for bracket in self._brackets.values()
                if bool(getattr(bracket, "active", False))
                and bool(getattr(bracket, "entry_confirmed", False))
                and not bool(getattr(bracket, "exit_pending", False))
                and not bool(getattr(bracket, "exit_executed", False))
                and int(getattr(bracket, "remaining_quantity", 0) or 0) > 0
            }
        return {symbol for symbol in symbols if symbol}

    def _refresh_stale_active_brackets_once(self) -> None:
        """Request non-blocking MDM recovery for stale protected instruments."""
        mdm = self._market_data_freshness_owner()
        if mdm is None:
            return
        age_getter = getattr(mdm, "time_since_last_tick", None)
        threshold_getter = getattr(mdm, "_ltp_stale_threshold_for_symbol", None)
        refresher = getattr(mdm, "request_fallback_refresh", None)
        if not (
            callable(age_getter) and callable(threshold_getter) and callable(refresher)
        ):
            return

        active_symbols = self._active_bracket_market_data_symbols()
        for tracked in tuple(self._bracket_stale_refresh_at):
            if tracked not in active_symbols:
                self._bracket_stale_refresh_at.pop(tracked, None)

        now = time.monotonic()
        for symbol in active_symbols:
            try:
                age = age_getter(symbol)
                threshold = float(threshold_getter(symbol) or 0.0)
            except Exception as exc:  # noqa: BLE001 - watchdog must remain alive
                with suppress(Exception):
                    self._log_throttled(
                        "warning",
                        f"bracket_ltp_freshness_error_{symbol}",
                        30.0,
                        "BRACKET_LTP_FRESHNESS_CHECK_FAILED symbol=%s error=%s",
                        symbol,
                        exc,
                    )
                continue

            if threshold <= 0.0:
                continue

            ltp_stale = age is None or float(age) > threshold
            quote = self._exit_quotes.get(symbol)
            depth_age = None
            if quote is not None:
                depth_age = max(time.time() - float(quote[2]), 0.0)
            configured_depth_age = getattr(self, "_exit_quote_max_age", 3.0)
            depth_threshold = float(configured_depth_age or 0.0)
            depth_stale = depth_threshold > 0.0
            if depth_age is not None:
                depth_stale = depth_stale and depth_age > depth_threshold
            if not ltp_stale and not depth_stale:
                self._bracket_stale_refresh_at.pop(symbol, None)
                continue

            previous = self._bracket_stale_refresh_at.get(symbol, 0.0)
            if (
                previous > 0.0
                and now - previous < self._bracket_stale_refresh_min_interval_seconds
            ):
                continue
            self._bracket_stale_refresh_at[symbol] = now

            ltp_dispatched = False
            depth_dispatched = False
            refresh_error: Exception | None = None
            try:
                if ltp_stale:
                    ltp_dispatched = bool(refresher(symbol, reason="bracket_ltp_stale"))
                depth_refresher = getattr(mdm, "request_depth_refresh", None)
                if depth_stale and callable(depth_refresher):
                    depth_dispatched = bool(
                        depth_refresher(symbol, reason="bracket_depth_stale")
                    )
            except Exception as exc:  # noqa: BLE001 - retry on the next interval
                refresh_error = exc

            if ltp_stale:
                age_label = "missing" if age is None else f"{float(age):.3f}"
                with suppress(Exception):
                    self._log_throttled(
                        "warning",
                        f"bracket_ltp_stale_{symbol}",
                        5.0,
                        (
                            "BRACKET_LTP_STALE symbol=%s age_s=%s threshold_s=%.3f "
                            "fallback_dispatched=%s error=%s"
                        ),
                        symbol,
                        age_label,
                        threshold,
                        ltp_dispatched,
                        str(refresh_error) if refresh_error is not None else "none",
                    )

            if depth_stale:
                depth_label = "missing"
                if depth_age is not None:
                    depth_label = f"{float(depth_age):.3f}"
                with suppress(Exception):
                    self._log_throttled(
                        "warning",
                        f"bracket_depth_stale_{symbol}",
                        5.0,
                        (
                            "BRACKET_DEPTH_STALE symbol=%s age_s=%s threshold_s=%.3f "
                            "recovery_dispatched=%s error=%s"
                        ),
                        symbol,
                        depth_label,
                        depth_threshold,
                        depth_dispatched,
                        str(refresh_error) if refresh_error is not None else "none",
                    )

    def _bracket_market_data_watchdog_loop(self) -> None:
        """Backstop virtual exits when per-symbol market-data delivery goes silent."""
        while bool(getattr(self, "_running", False)):
            try:
                self._refresh_stale_active_brackets_once()
            except Exception as exc:  # noqa: BLE001 - liveness is safety-critical
                with suppress(Exception):
                    self._log_throttled(
                        "error",
                        "bracket_market_data_watchdog_error",
                        30.0,
                        "BRACKET_MARKET_DATA_WATCHDOG_ERROR error=%s",
                        exc,
                    )
            time.sleep(0.25)

    def _is_live_execution(self) -> bool:
        """Return True only when real broker-live order execution is enabled."""
        if _running_under_test_harness():
            return False

        checker = getattr(getattr(self, "order_manager", None), "is_live_mode", None)
        if callable(checker):
            with suppress(Exception):
                return bool(checker())

        mode = str(os.getenv("EXECUTION_MODE", "SHADOW") or "SHADOW").strip().upper()
        live_enabled = _env_truthy("ENABLE_LIVE") or _env_truthy("ENABLE_LIVE_TRADING")
        shadow_or_paper = (
            _env_truthy("SHADOW_MODE")
            or _env_truthy("PAPER_MODE")
            or _env_truthy("PAPER__ENABLED")
        )
        return mode == "LIVE" and live_enabled and not shadow_or_paper

    def _strict_ledger_release_required(self) -> bool:
        """Use the same live predicate for ledger release and state durability."""
        return self._is_live_execution()

    def _install_unresolved_exit_entry_guard(self) -> None:
        order_manager = getattr(self, "order_manager", None)
        setter = getattr(order_manager, "set_unresolved_exit_provider", None)
        if callable(setter):
            setter(self)
            with suppress(Exception):
                from nifty_scalper_bot.execution import bracket_core

                bracket_core.LOGGER.info(
                    "UNRESOLVED_EXIT_NATIVE_GATE_BOUND",
                    extra={"event": "UNRESOLVED_EXIT_NATIVE_GATE_BOUND"},
                )
            return
        super()._install_unresolved_exit_entry_guard()

    def current_entry_blocker(self) -> Mapping[str, Any] | None:
        """Return the first live-safety blocker for new entries.

        This keeps the bracket manager as the single provider registered with
        RuntimeOrderManager while allowing the native entry gate to consume
        position-manager safety state: unprotected fills, P&L mismatch,
        unresolved terminal exits, broker/local reconciliation uncertainty, and
        broker-synced positions that do not yet have local order ownership.
        """

        checker = getattr(self, "has_unresolved_exit", None)
        try:
            if callable(checker) and bool(checker()):
                bracket_id = None
                getter = getattr(self, "get_first_unresolved_exit_bracket_id", None)
                if callable(getter):
                    with suppress(Exception):
                        bracket_id = getter()
                return _block(
                    "unresolved_exit_position",
                    source="bracket_manager",
                    bracket_id=bracket_id,
                )
        except Exception as exc:  # noqa: BLE001 - fail closed
            return _block(
                "entry_blocker_provider_error",
                source="bracket_manager",
                provider_error=f"{type(exc).__name__}: {exc}",
            )

        position_manager = _order_manager_position_manager(
            getattr(self, "order_manager", None)
        )
        live = self._is_live_execution()
        if position_manager is None:
            return (
                _block("position_safety_evidence_unavailable", source="order_manager")
                if live
                else None
            )

        post_pnl_methods = (
            "current_position_reconciliation_blocker",
            "current_orphan_position_blocker",
            "current_exit_lifecycle_blocker",
        )
        required_after_pnl = (
            *post_pnl_methods,
            "unresolved_terminal_summary",
            "get_open_positions",
        )
        blocker_methods = (
            "current_entry_protection_blocker",
            "current_pnl_reconciliation_blocker",
            *post_pnl_methods,
        )
        if live:
            missing = [
                name
                for name in (
                    *blocker_methods,
                    "unresolved_terminal_summary",
                    "get_open_positions",
                )
                if not callable(getattr(position_manager, name, None))
            ]
            if missing:
                return _block(
                    "position_safety_evidence_unavailable",
                    source="position_manager",
                    missing_methods=missing,
                )

        for method_name in blocker_methods:
            try:
                reason = _call_blocker(position_manager, method_name)
                if (
                    live
                    and reason is not None
                    and (not isinstance(reason, str) or not reason.strip())
                ):
                    return _block(
                        "position_safety_evidence_unavailable",
                        source=method_name,
                    )
            except Exception as exc:  # noqa: BLE001 - safety provider must fail closed
                return _block(
                    "entry_blocker_provider_error",
                    source=method_name,
                    provider_error_type=type(exc).__name__,
                )
            if not reason:
                continue
            if (
                method_name == "current_pnl_reconciliation_blocker"
                and is_pnl_diagnostic_reason(reason)
                and all(
                    callable(getattr(position_manager, name, None))
                    for name in required_after_pnl
                )
            ):
                continue
            return _block(str(reason), source=method_name)

        summary_getter = getattr(position_manager, "unresolved_terminal_summary", None)
        if callable(summary_getter):
            try:
                summary = summary_getter()
                if live and (
                    not isinstance(summary, Mapping)
                    or type(summary.get("count")) is not int
                    or summary["count"] < 0
                ):
                    return _block(
                        "position_safety_evidence_unavailable",
                        source="unresolved_terminal_summary",
                    )
                if isinstance(summary, Mapping) and int(summary.get("count") or 0) > 0:
                    return _block(
                        "unresolved_terminal_order",
                        source="unresolved_terminal_summary",
                        unresolved_terminal_count=int(summary.get("count") or 0),
                        oldest_unresolved_terminal_age_s=summary.get("oldest_age_s"),
                    )
            except Exception as exc:  # noqa: BLE001 - unknown is not clear
                return _block(
                    "entry_blocker_provider_error",
                    source="unresolved_terminal_summary",
                    provider_error_type=type(exc).__name__,
                )

        try:
            return _synthetic_position_blocker(position_manager)
        except Exception as exc:  # noqa: BLE001 - unknown is not an empty book
            return _block(
                "entry_blocker_provider_error",
                source="position_manager_positions",
                provider_error_type=type(exc).__name__,
            )


class SymbolLifecycleClassification(str, Enum):
    """Read-only symbol lifecycle classification for reconciliation callers."""

    PROTECTED_OPEN = "protected_open"
    PENDING_ENTRY = "pending_entry"
    EXIT_CONVERGING = "exit_converging"
    TRUE_ORPHAN = "true_orphan"
    GHOST_FLAT = "ghost_flat"
    UNRESOLVED = "unresolved"


def classify_symbol_lifecycle(
    symbol: str,
    *,
    bracket_manager: Any,
    local_position_present: bool,
    broker_exposure_state: BrokerExposureState,
) -> SymbolLifecycleClassification:
    """Classify current symbol ownership without mutating brackets or orders."""

    normalized = normalize_symbol(symbol) or str(symbol or "").strip().upper()
    snapshot_getter = getattr(bracket_manager, "get_symbol_lifecycle_snapshot", None)
    if callable(snapshot_getter):
        try:
            snapshot = snapshot_getter(normalized)
        except Exception:
            return SymbolLifecycleClassification.UNRESOLVED
        if bool(snapshot.get("exit_converging")):
            return SymbolLifecycleClassification.EXIT_CONVERGING
        if bool(snapshot.get("pending_entry")):
            return SymbolLifecycleClassification.PENDING_ENTRY
        managed = bool(snapshot.get("managed"))
    else:
        try:
            managed = bool(bracket_manager.is_symbol_managed(normalized))
        except Exception:
            return SymbolLifecycleClassification.UNRESOLVED
        checker = getattr(bracket_manager, "is_exit_converging", None)
        if callable(checker):
            try:
                if bool(checker(normalized)):
                    return SymbolLifecycleClassification.EXIT_CONVERGING
            except Exception:
                return SymbolLifecycleClassification.UNRESOLVED

    if managed and local_position_present:
        return SymbolLifecycleClassification.PROTECTED_OPEN
    if managed and not local_position_present:
        if broker_exposure_state in (
            BrokerExposureState.FLAT,
            BrokerExposureState.ABSENT,
        ):
            return SymbolLifecycleClassification.GHOST_FLAT
        return SymbolLifecycleClassification.UNRESOLVED
    if local_position_present and broker_exposure_state == BrokerExposureState.NONZERO:
        return SymbolLifecycleClassification.TRUE_ORPHAN
    return SymbolLifecycleClassification.UNRESOLVED


__all__ = [
    "BoundBracketManager",
    "SymbolLifecycleClassification",
    "classify_symbol_lifecycle",
]
