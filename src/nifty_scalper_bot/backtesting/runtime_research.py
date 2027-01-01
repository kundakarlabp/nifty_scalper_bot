"""Purpose: Replay archived observations through production decision owners.

Responsibilities: Restore captured configuration in an isolated worker, feed
recorded events, use _drain_evaluations before clock advances and report
modeled fills, consistent cash and position metrics,
and captured versus explicitly overridden adaptive-policy provenance. An opt-in
Range VWAP trial, captured futures center-only or legacy coordinated range
comparison and VWAP Pro retest-only
or directional VOLATILE arms reuse the simulated strategy and broker path.
run_runtime_session also admits an isolated trend-compression arm and checks
captured portfolio preservation for paired TCB, directional VOLATILE and
VWAP distance and local structural anchor research.
An explicit TCB retest arm records its isolated policy in the result; captured
LIVE TCB is restored as a retest baseline rather than added as an ablation.
Drive regime
refresh from recorded time and authoritative underlying candle completions.
Register captured contracts through the canonical delivery path, reconcile the
simulated broker and finalize due candles on recorded time before readiness.
Translate delivered generation metadata only for verified subscription
identities and matching lifecycle transitions; restore explicit captured
token-bound generation changes through the MDM lifecycle owner.
Read cumulative completed strategy invocations for economic evidence checks;
retain final readiness and lifetime delivery/dispatch counters for diagnosis.
Resolve captured regime selection or explicit baseline/V2 ablations in
run_runtime_session; label unrecorded policy provenance.
Boundaries: Substitute external broker/stream adapters, not trading owners.
Safety: Require the simulation strategy profile and prohibit real network and
broker access; modeled execution cannot establish exchange-fill profitability.
Supports isolated fixed, adaptive and evidence-driven OFI holdoff trials,
opening ADX and futures regime trials,
including a single opening 25-bar futures trend ablation.

Captured context-only admission runs solely under the isolated broker contract.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import socket
from contextlib import ExitStack
from dataclasses import fields, is_dataclass, replace
from datetime import datetime, timedelta
from itertools import chain
from pathlib import Path
from typing import Any, Mapping
from unittest.mock import patch

from nifty_scalper_bot.storage.replay_archive import archive_fingerprint, iter_session


def completed_strategy_evaluations(report: Mapping[str, Any]) -> int | None:
    """Return cumulative completed invocations; never infer them from ticks."""
    runner = report.get("runner_status")
    if not isinstance(runner, Mapping):
        return None
    counts = runner.get("completed_strategy_evaluations_total")
    if not isinstance(counts, Mapping) or any(
        type(value) is not int or value < 0 for value in counts.values()
    ):
        return None
    return sum(counts.values())


def validate_snapshot(snapshot: Mapping[str, Any]) -> None:
    """Fail closed on unavailable inputs instead of substituting live instruments."""
    if not snapshot.get("instruments"):
        raise ValueError("replay_instrument_catalog_missing")
    if snapshot.get("initial_positions"):
        raise ValueError("replay_initial_positions_unsupported")
    if not snapshot.get("effective_settings") or not snapshot.get("runner_config"):
        raise ValueError("replay_configuration_missing")
    balance = snapshot.get("initial_balance")
    if (
        not isinstance(balance, (int, float))
        or not math.isfinite(balance)
        or balance <= 0
    ):
        raise ValueError("replay_initial_balance_missing")
    if not snapshot.get("basket"):
        raise ValueError("replay_contract_basket_missing")


def validate_replay_epochs(path: Path) -> tuple[int, dict[str, Any], int]:
    """Reject session files that silently combine incompatible runtime states.

    A new process run does not restore the previous process' positions, risk
    counters, indicators or execution history. A later snapshot may update the
    basket, but cannot change the captured runtime owners and configuration.
    """
    count = 0
    snapshots = 0
    run_id: str | None = None
    first_snapshot: dict[str, Any] | None = None
    immutable = (
        "instruments",
        "effective_settings",
        "runner_config",
        "configuration",
        "app_risk",
        "initial_balance",
        "quote_stale_threshold_ms",
        "code_revision",
        "strategy_profile",
    )
    for event in iter_session(path):
        count += 1
        if run_id is None:
            run_id = event["run_id"]
        elif event["run_id"] != run_id:
            raise ValueError("replay_multiple_runs_unrestored_state")
        if event["kind"] != "snapshot":
            continue
        snapshots += 1
        payload = event["payload"]
        validate_snapshot(payload)
        if first_snapshot is None:
            first_snapshot = payload
        elif any(payload.get(key) != first_snapshot.get(key) for key in immutable):
            raise ValueError("replay_snapshot_configuration_changed")
    if first_snapshot is None:
        raise ValueError("replay_initial_snapshot_missing")
    return count, first_snapshot, snapshots


def _restore_settings(current: Any, captured: Any) -> Any:
    if (
        is_dataclass(current)
        and not isinstance(current, type)
        and isinstance(captured, dict)
    ):
        updates = {
            field.name: _restore_settings(
                getattr(current, field.name), captured[field.name]
            )
            for field in fields(current)
            if field.name in captured
        }
        return replace(current, **updates)
    if hasattr(current, "model_validate") and isinstance(captured, dict):
        return type(current).model_validate(captured)
    if isinstance(current, tuple) and isinstance(captured, list):
        return tuple(captured)
    if isinstance(current, (set, frozenset)) and isinstance(captured, list):
        return type(current)(captured)
    return captured


class ArchivedBroker:
    """No-network identity/history adapter delegating fills to PaperFillEngine."""

    is_simulated_adapter = True

    def __init__(self, snapshot: Mapping[str, Any]) -> None:
        self.snapshot = snapshot
        self.client = self
        self.api_key = "offline_replay"
        self.auth_invalid = False
        self.paper: Any = None
        self._callback: Any = None
        self._last_updates: dict[str, tuple[Any, ...]] = {}

    def preload_instruments(self) -> None:
        return None

    def instruments(self, exchange: str | None = None) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in self.snapshot["instruments"]
            if exchange is None or row.get("exchange") == exchange
        ]

    def get_available_balance(self, *args: Any, **kwargs: Any) -> float:
        return max(0.0, self.account()["cash"])

    def account(self) -> dict[str, float]:
        orders = self.get_orders()
        fees = sum(float(order.get("fees") or 0) for order in orders)
        cash_flow = (
            sum(
                (1 if order.get("transaction_type") == "SELL" else -1)
                * float(order.get("average_price") or 0)
                * int(order.get("filled_quantity") or 0)
                for order in orders
            )
            - fees
        )
        open_value = 0.0
        for position in self._positions_from_orders(orders):
            quote = self.paper.hub.get_quote(position["symbol"], allow_pull=False) or {}
            open_value += position["quantity"] * float(
                quote.get("bid") or quote.get("ltp") or 0
            )
        return {
            "cash": float(self.snapshot["initial_balance"]) + cash_flow,
            "net_equity_pnl": cash_flow + open_value,
            "fees": fees,
            "open_position_value": open_value,
        }

    def get_instrument_token(self, symbol: str) -> int:
        if symbol in {"NSE:NIFTY", "NSE:NIFTY 50"}:
            return 256265
        trading_symbol = symbol.rsplit(":", 1)[-1]
        for row in self.snapshot["instruments"]:
            if str(row.get("tradingsymbol")) == trading_symbol:
                return int(row["instrument_token"])
        raise LookupError("replay_instrument_missing")

    def historical_data(self, token: int, *args: Any, **kwargs: Any) -> list[Any]:
        # Bootstrap history is injected explicitly with availability checks.
        return []

    def set_auth_failure_callback(self, callback: Any) -> None:
        self._auth_callback = callback

    def register_order_update_callback(self, callback: Any) -> None:
        self._callback = callback

    def is_connected(self) -> bool:
        return True

    def get_ltp(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        if self.paper is None:
            return {}
        return {
            symbol: dict(self.paper.hub.get_quote(symbol, allow_pull=False) or {})
            for symbol in symbols
        }

    def get_orders(self) -> list[dict[str, Any]]:
        return self.paper.get_orders() if self.paper else []

    def get_positions(self) -> list[dict[str, Any]]:
        return self._positions_from_orders(self.get_orders())

    @staticmethod
    def _positions_from_orders(orders: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Value inventory and cash from the same paper-order snapshot."""
        quantities: dict[str, int] = {}
        for order in orders:
            symbol = str(order.get("symbol") or "")
            quantity = int(order.get("filled_quantity") or 0)
            sign = 1 if order.get("transaction_type") == "BUY" else -1
            quantities[symbol] = quantities.get(symbol, 0) + sign * quantity
        return [
            {
                "symbol": symbol,
                "tradingsymbol": symbol.split(":")[-1],
                "quantity": qty,
                "product": "MIS",
            }
            for symbol, qty in quantities.items()
            if qty
        ]

    def place_order(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if self.paper is None:
            raise RuntimeError("replay_paper_engine_unbound")
        return self.paper.place_order(dict(args[0]) if args else kwargs)

    def cancel_order(self, *args: Any, **kwargs: Any) -> Any:
        return self.paper.cancel_order(*args, **kwargs)

    def modify_order(self, *args: Any, **kwargs: Any) -> Any:
        return self.paper.modify_order(*args, **kwargs)

    def publish_updates(self) -> None:
        for order in self.get_orders():
            key = str(order["order_id"])
            state = (
                order.get("status"),
                order.get("filled_quantity"),
                order.get("average_price"),
            )
            if state == self._last_updates.get(key):
                continue
            self._last_updates[key] = state
            if self._callback:
                update = dict(order)
                update["status"] = {
                    "filled": "COMPLETE",
                    "open": "OPEN",
                    "cancelled": "CANCELLED",
                    "rejected": "REJECTED",
                }.get(str(order.get("status")), str(order.get("status")).upper())
                self._callback(key, update)


class ArchivedStream:
    """No-network stream adapter; events enter the production MDM directly."""

    is_simulated_adapter = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.connected = True
        self._subscribed_tokens: set[int] = set()
        self._callbacks: dict[str, Any] = {}

    def set_callbacks(self, **kwargs: Any) -> None:
        self._callbacks.update(kwargs)

    def set_fallback_callbacks(self, **kwargs: Any) -> None:
        return None

    def subscribe_tokens(self, tokens: Any, mode: str = "full") -> None:
        self._subscribed_tokens.update(int(token) for token in tokens)

    async def subscribe(self, tokens: Any) -> None:
        self.subscribe_tokens(tokens)

    def is_connected(self) -> bool:
        return self.connected

    def connect(self) -> None:
        self.connected = True

    def stop(self) -> None:
        self.connected = False

    def backlog_size(self) -> int:
        return 0


class ArchivedProvider:
    is_simulated_adapter = True

    def __init__(
        self, broker_client: ArchivedBroker, *args: Any, **kwargs: Any
    ) -> None:
        self.client = broker_client
        self.auth_invalid = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.client, name)


def _resolve_replay_adaptive_policy(
    configuration: Mapping[str, Any],
) -> tuple[str, str]:
    """Keep deliberate paired ablations distinct from captured baseline settings."""
    explicit = os.getenv("ADAPTIVE_PROFIT_LOCK_ENABLED")
    captured = configuration.get("ADAPTIVE_PROFIT_LOCK_ENABLED")
    if explicit is not None:
        value, source = explicit, "research_override"
    elif captured is not None:
        value, source = captured, "captured_effective"
    else:
        # Older tapes omitted this policy. Retain the offline default but
        # never describe it as proof of the original broker-live behavior.
        value, source = "false", "unrecorded_default"
    if value not in ("true", "false"):
        raise ValueError("replay_adaptive_policy_invalid")
    return str(value), source


def _resolve_replay_regime_policy(
    configuration: Mapping[str, Any], requested: str
) -> tuple[str, str]:
    """Preserve explicit ablations and label missing historical policy evidence."""
    if requested in {"baseline", "structural_v2"}:
        return requested, "research_override"
    if requested != "captured":
        raise ValueError("replay_regime_profile_invalid")
    value = configuration.get("REGIME_STRUCTURAL_V2_ENABLED")
    if value is None:
        return "baseline", "unrecorded_default"
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return "structural_v2", "captured_effective"
    if normalized in {"false", "0", "no", "off"}:
        return "baseline", "captured_effective"
    raise ValueError("replay_regime_profile_invalid")


def _rebind_delivered_generation(
    mdm: Any,
    tick: dict[str, Any],
    seen: dict[tuple[str, int], tuple[int, int]],
) -> bool:
    """Translate process-local IDs, never contract identity or quote quality."""
    recorded = tick.get("_mdm_subscription_generation")
    if recorded is None or tick.get("source") != "ws":
        return False
    if type(recorded) is not int or recorded < 0:
        raise ValueError("replay_subscription_generation_invalid")
    try:
        token = int(tick["instrument_token"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    canonical = mdm._canonical_symbol(str(tick["symbol"]))
    with mdm._lock:
        if (
            token != mdm._current_symbol_token_locked(canonical)
            or token not in mdm._desired_tokens
        ):
            return False
        local = mdm._generation_for_raw_ingress(canonical, token)
        identity = (canonical, token)
        previous = seen.get(identity)
        if previous is not None:
            old_recorded, old_local = previous
            if recorded < old_recorded:
                raise ValueError("replay_subscription_generation_regressed")
            if (recorded != old_recorded) != (local != old_local):
                raise ValueError("replay_subscription_lifecycle_unrestored")
        seen[identity] = (recorded, local)
        if recorded == local:
            return False
        tick["_mdm_subscription_generation"] = local
        return True


def _restore_captured_generations(
    mdm: Any,
    records: Any,
    seen: dict[tuple[str, int], tuple[int, int]],
) -> None:
    """Restore explicitly observed lifecycle state at the snapshot boundary."""
    if not isinstance(records, dict):
        raise ValueError("replay_subscription_generation_invalid")
    with mdm._lock:
        for symbol, pair in records.items():
            if (
                not isinstance(symbol, str)
                or not isinstance(pair, list)
                or len(pair) != 2
                or type(pair[0]) is not int
                or type(pair[1]) is not int
                or pair[0] <= 0
                or pair[1] < 0
            ):
                raise ValueError("replay_subscription_generation_invalid")
            token, recorded = pair
            canonical = mdm._canonical_symbol(symbol)
            if (
                token != mdm._current_symbol_token_locked(canonical)
                or token not in mdm._desired_tokens
            ):
                raise ValueError("replay_subscription_lifecycle_unrestored")
            local = mdm._generation_for_raw_ingress(canonical, token)
            identity = (canonical, token)
            previous = seen.get(identity)
            if previous is not None:
                old_recorded, old_local = previous
                if recorded < old_recorded:
                    raise ValueError("replay_subscription_generation_regressed")
                if recorded != old_recorded and local == old_local:
                    # The archived owner observed a transition even though
                    # the basket and local subscription did not change.
                    local = mdm._begin_subscription_generation_locked(
                        canonical, token, reason="recorded_subscription_generation"
                    )
                elif recorded == old_recorded and local != old_local:
                    raise ValueError("replay_subscription_lifecycle_unrestored")
            seen[identity] = (recorded, local)


def _captured_strategy_roles(profile: Any) -> dict[str, list[str]]:
    """Read the recorded production role catalog without inferring defaults."""
    strategies = profile.get("strategies") if isinstance(profile, dict) else None
    if not isinstance(strategies, dict):
        raise ValueError("replay_captured_strategy_profile_missing")
    roles: dict[str, list[str]] = {}
    for key in ("active", "trigger_capable", "context_only"):
        names = strategies.get(key)
        if (
            not isinstance(names, list)
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("replay_captured_strategy_roles_invalid")
        roles[key] = list(names)
    active = set(roles["active"])
    triggers = set(roles["trigger_capable"])
    context = set(roles["context_only"])
    if active != triggers | context or triggers & context:
        raise ValueError("replay_captured_strategy_roles_invalid")
    return roles


def _captured_tcb_live_retest(
    profile: Any, roles: dict[str, list[str]], *, research_enabled: bool
) -> bool:
    """Restore the recorded LIVE retest, never add it as a second research arm."""
    name = "TrendCompressionBreakout"
    if name not in roles["active"]:
        return False
    if (
        not isinstance(profile, dict)
        or str(profile.get("execution_mode", "")).upper() != "LIVE"
        or name not in roles["trigger_capable"]
    ):
        raise ValueError("replay_captured_tcb_policy_unverified")
    if research_enabled:
        raise ValueError("replay_captured_tcb_already_enabled")
    return True


async def _drain_evaluations(runner: Any) -> None:
    """Finish scheduled evaluations before advancing the recorded clock."""
    # Yield once to queued callbacks, but do not impose a
    # millisecond timer on every one of hundreds of thousands
    # of recorded ticks when there is no pending evaluation.
    await asyncio.sleep(0)
    fast_yields = 2
    max_waits = fast_yields + 500
    for attempt in range(max_waits + 1):
        with runner._eval_gate_lock:
            pending = bool(
                runner._pending_entry_eval_symbols
                or runner._entry_eval_active
                or runner._entry_eval_drain_scheduled
            )
        if not pending:
            return
        if attempt == max_waits:
            raise RuntimeError("replay_evaluation_drain_timeout")
        # Drain already-runnable callbacks before waiting on timers.
        await asyncio.sleep(0 if attempt < fast_yields else 0.001)


def run_runtime_session(
    path: Path,
    output: Path,
    *,
    slippage_bps: float = 10.0,
    regime_profile: str = "baseline",
    range_vwap: bool = False,
    vwap_retest_rebreak_only: bool = False,
    range_vwap_local: bool = False,
    vwap_directional_volatile: bool = False,
    vwap_adaptive_continuation_distance: bool = False,
    vwap_local_anchor: bool = False,
    trend_compression: bool = False,
    trend_compression_retest: bool = False,
    preserve_captured_portfolio: bool = False,
    ofi_recovery: bool = False,
    ofi_holdoff_policy: str | None = None,
    opening_adx_warmup: bool = False,
    futures_led_regime: bool = False,
    futures_opening_25: bool = False,
) -> dict[str, Any]:
    """Run one captured session in a dedicated process with no external sockets."""
    if os.getenv("REPLAY_ISOLATED_PROCESS") != "true":
        raise ValueError("replay_requires_isolated_process")
    if trend_compression_retest and not trend_compression:
        raise ValueError("replay_tcb_retest_requires_tcb")
    if not math.isfinite(slippage_bps) or not 0 <= slippage_bps <= 100:
        raise ValueError("replay_slippage_invalid")
    if regime_profile not in {"baseline", "structural_v2", "captured"}:
        raise ValueError("replay_regime_profile_invalid")
    # Validate archive integrity and process-epoch consistency before creating
    # any production owner. A valid JSONL file is not necessarily a faithful
    # single-run market-state replay.
    event_count, snapshot, snapshot_count = validate_replay_epochs(path)
    archive_sha = archive_fingerprint(path)
    events = iter_session(path)
    first_event = next(events)
    from freezegun import freeze_time

    output.mkdir(parents=True, exist_ok=True)
    broker = ArchivedBroker(snapshot)
    configuration = snapshot.get("configuration", {})
    expected_roles: dict[str, list[str]] | None = None
    captured_tcb = False
    if vwap_local_anchor and (
        not preserve_captured_portfolio
        or regime_profile != "captured"
        or range_vwap
        or range_vwap_local
        or vwap_directional_volatile
        or vwap_retest_rebreak_only
        or vwap_adaptive_continuation_distance
        or trend_compression
        or ofi_recovery
        or ofi_holdoff_policy is not None
        or opening_adx_warmup
        or futures_led_regime
        or futures_opening_25
    ):
        raise ValueError("replay_vwap_local_anchor_requires_captured_portfolio")
    if preserve_captured_portfolio:
        if (
            regime_profile != "captured"
            or vwap_retest_rebreak_only
            or (vwap_directional_volatile and range_vwap_local)
            or (
                (vwap_directional_volatile or range_vwap_local)
                and (
                    range_vwap
                    or trend_compression
                    or vwap_adaptive_continuation_distance
                    or ofi_recovery
                    or ofi_holdoff_policy is not None
                    or opening_adx_warmup
                    or futures_led_regime
                    or futures_opening_25
                )
            )
        ):
            raise ValueError("replay_captured_portfolio_ablation_conflict")
        captured_profile = snapshot.get("strategy_profile")
        if not isinstance(captured_profile, dict):
            raise ValueError("replay_captured_strategy_profile_missing")
        expected_roles = _captured_strategy_roles(captured_profile)
        captured_tcb = _captured_tcb_live_retest(
            captured_profile, expected_roles, research_enabled=trend_compression
        )
        if (
            vwap_directional_volatile or vwap_local_anchor
        ) and "VWAPPro" not in expected_roles["trigger_capable"]:
            raise ValueError("replay_captured_vwap_trigger_missing")
        policy_env = captured_profile.get("decision_environment")
        if not isinstance(policy_env, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in policy_env.items()
        ):
            raise ValueError("replay_captured_strategy_environment_missing")
        if any(
            key in configuration and configuration[key] != value
            for key, value in policy_env.items()
        ):
            raise ValueError("replay_captured_strategy_environment_conflict")
        # The recorded profile supplies material strategy policy flags omitted
        # by the general capture_environment prefix list. Broker/network
        # overrides below are still authoritative.
        configuration = {**policy_env, **configuration}
        range_vwap = "RangeVWAPReclaim" in expected_roles["trigger_capable"]
        if trend_compression:
            for key in ("active", "trigger_capable"):
                expected_roles[key].append("TrendCompressionBreakout")
    effective_regime, regime_source = _resolve_replay_regime_policy(
        configuration, regime_profile
    )
    if ofi_holdoff_policy not in (None, "fixed", "adaptive", "evidence_driven"):
        raise ValueError("replay_ofi_holdoff_policy_invalid")
    if ofi_holdoff_policy is not None and ofi_recovery:
        raise ValueError("replay_ofi_holdoff_policy_conflict")
    if (ofi_recovery or ofi_holdoff_policy is not None) and (
        not preserve_captured_portfolio
        or trend_compression
        or vwap_adaptive_continuation_distance
        or opening_adx_warmup
        or futures_led_regime
        or futures_opening_25
    ):
        raise ValueError("replay_ofi_recovery_requires_captured_portfolio")
    if ofi_holdoff_policy is not None:
        ofi_recovery = ofi_holdoff_policy == "evidence_driven"
    if vwap_adaptive_continuation_distance and (
        not preserve_captured_portfolio or trend_compression
    ):
        raise ValueError("replay_vwap_distance_requires_captured_portfolio")
    if (
        vwap_retest_rebreak_only
        or vwap_adaptive_continuation_distance
        or vwap_local_anchor
    ) and str(
        configuration.get(
            "VWAP_STRICT_CONTINUATION_ENABLED",
            os.getenv("VWAP_STRICT_CONTINUATION_ENABLED", "true"),
        )
    ).strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        raise ValueError("replay_vwap_retest_requires_strict_continuation")
    if opening_adx_warmup and (
        not preserve_captured_portfolio
        or ofi_recovery
        or trend_compression
        or vwap_adaptive_continuation_distance
    ):
        raise ValueError("replay_opening_adx_requires_captured_portfolio")
    if futures_led_regime and (
        not preserve_captured_portfolio
        or opening_adx_warmup
        or ofi_recovery
        or trend_compression
        or vwap_adaptive_continuation_distance
    ):
        raise ValueError("replay_futures_regime_requires_captured_portfolio")
    captured_futures = regime_profile == "captured" and str(
        configuration.get("REGIME_FUTURES_LED_ENABLED", "false")
    ).strip().lower() in {"1", "true", "yes", "on"}
    effective_futures = futures_led_regime or captured_futures
    captured_v3 = captured_futures and str(
        configuration.get("REGIME_FUTURES_STRUCTURE_V3_ENABLED", "false")
    ).strip().lower() in {"1", "true", "yes", "on"}
    if range_vwap_local:
        if preserve_captured_portfolio:
            if not (
                range_vwap and captured_v3 and regime_source == "captured_effective"
            ):
                raise ValueError("replay_local_range_requires_captured_v3_and_range")
        elif effective_futures or not range_vwap or regime_profile != "structural_v2":
            raise ValueError("replay_local_range_requires_range_vwap_and_structural_v2")
    if futures_opening_25 and (
        captured_v3
        or not effective_futures
        or not preserve_captured_portfolio
        or opening_adx_warmup
        or ofi_recovery
        or trend_compression
        or vwap_adaptive_continuation_distance
    ):
        raise ValueError("replay_futures_opening_25_requires_futures_control")
    adaptive_value, adaptive_source = _resolve_replay_adaptive_policy(configuration)
    overrides = {
        **configuration,
        "ADAPTIVE_PROFIT_LOCK_ENABLED": adaptive_value,
        "DATA_DIR": str(output.resolve()),
        "HUB_STORE_PATH": str((output / "hub.db").resolve()),
        "EXECUTION_MODE": "LIVE_SIMULATION",
        "ENABLE_LIVE": "false",
        "ENABLE_LIVE_TRADING": "false",
        "ORDERS__ENABLE_LIVE": "false",
        "ALLOW_REAL_BROKER": "false",
        "ALLOW_NETWORK": "false",
        "BROKER_SIMULATION": "true",
        "REGIME_GUARDED_VWAP_PILOT_REPLAY": (
            "true"
            if captured_futures
            and str(configuration.get("ENABLE_GUARDED_VWAP_LIVE", "false"))
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
            else "false"
        ),
        "ENABLE_GUARDED_VWAP_LIVE": "false",
        "REGIME_CONTEXT_ONLY_REPLAY": (
            "true"
            if (captured_futures or captured_tcb)
            and str(configuration.get("REGIME_CONTEXT_ONLY_LIVE", "false"))
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
            else "false"
        ),
        "REGIME_CONTEXT_ONLY_LIVE": "false",
        "ENABLE_RANGE_VWAP_REPLAY": "true" if range_vwap else "false",
        "ENABLE_TREND_COMPRESSION_REPLAY": (
            "true" if trend_compression or captured_tcb else "false"
        ),
        "ENABLE_TREND_COMPRESSION_RETEST_REPLAY": (
            "true"
            if captured_tcb or (trend_compression and trend_compression_retest)
            else "false"
        ),
        "RANGE_VWAP_LOCAL_REPLAY": "true" if range_vwap_local else "false",
        "VWAP_DIRECTIONAL_VOLATILE_REPLAY": (
            "true" if vwap_directional_volatile else "false"
        ),
        "ORDERFLOW_OFI_RECOVERY_REPLAY": "true" if ofi_recovery else "false",
        "REGIME_OPENING_ADX_WARMUP_REPLAY": ("true" if opening_adx_warmup else "false"),
        "REGIME_FUTURES_LED_REPLAY": "true" if effective_futures else "false",
        "REGIME_FUTURES_STRUCTURE_V3_ENABLED": "true" if captured_v3 else "false",
        "REGIME_FUTURES_QUIET_RANGE_ENABLED": (
            "true"
            if captured_v3
            and str(configuration.get("REGIME_FUTURES_QUIET_RANGE_ENABLED", "false"))
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
            else "false"
        ),
        "REGIME_FUTURES_OPENING_25_REPLAY": "true" if futures_opening_25 else "false",
        "VWAP_ADAPTIVE_CONTINUATION_DISTANCE_REPLAY": (
            "true" if vwap_adaptive_continuation_distance else "false"
        ),
        "VWAP_LOCAL_ANCHOR_REPLAY": "true" if vwap_local_anchor else "false",
        "VWAP_RESEARCH_RETEST_REBREAK_ONLY": (
            "true" if vwap_retest_rebreak_only else "false"
        ),
        "SHADOW_MODE": "false",
        "PAPER_MODE": "false",
        "PAPER__ENABLED": "false",
        "PAPER__SLIPPAGE_BPS": str(slippage_bps),
        "REPLAY_CAPTURE_ENABLED": "false",
        "TELEGRAM__ENABLED": "false",
        "TELEGRAM__WEBHOOK_ENABLED": "false",
        "SUPABASE_TRADE_REPLICATION_ENABLED": "false",
        "SUPABASE_LOG_ARCHIVE_ENABLED": "false",
        "BROKER_API_KEY": "offline_replay",
        "BROKER_API_SECRET": "offline_replay",
        "BROKER_ACCESS_TOKEN": "offline_replay",
        "STREAM__MODE": "websocket",
    }
    if ofi_holdoff_policy is not None:
        overrides["ORDERFLOW_OFI_REVERSAL_HOLDOFF_SECONDS"] = "15"
        overrides["ORDERFLOW_OFI_ADAPTIVE_HOLDOFF_ENABLED"] = (
            "true" if ofi_holdoff_policy == "adaptive" else "false"
        )
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    ctx = None
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, overrides))
        stack.enter_context(
            patch.object(
                socket.socket,
                "connect",
                side_effect=RuntimeError("replay_network_forbidden"),
            )
        )
        stack.enter_context(
            patch.object(
                socket,
                "create_connection",
                side_effect=RuntimeError("replay_network_forbidden"),
            )
        )
        stack.enter_context(
            patch.object(
                socket.socket,
                "connect_ex",
                side_effect=RuntimeError("replay_network_forbidden"),
            )
        )
        stack.enter_context(
            patch.object(
                socket,
                "getaddrinfo",
                side_effect=RuntimeError("replay_network_forbidden"),
            )
        )
        # Import the production composition before freezing datetime. Cold
        # FastAPI/Pydantic route registration must see real types; the socket
        # guards and isolated environment are already in force.
        # Production import order installs runtime hardening and prevents config cycles.
        import nifty_scalper_bot.core.app as app
        from nifty_scalper_bot.config.settings import get_settings
        from nifty_scalper_bot.strategies.runner import StrategyRunnerConfig
        from nifty_scalper_bot.utils.serialization import to_json_safe

        # A cold settings import normalizes LIVE_SIMULATION to SHADOW. Restore
        # the isolated worker contract before constructing cached settings or
        # production owners; the no-network guards and simulated adapters stay
        # mandatory. Never enable real broker order aliases.
        os.environ.update(overrides)
        get_settings.cache_clear()
        # Pin both replay arms explicitly: the production composition now
        # defaults to v2, but historical baseline comparisons must not drift.
        detector = app.MarketRegimeDetector
        stack.enter_context(
            patch.object(
                app,
                "MarketRegimeDetector",
                lambda **_kwargs: detector(
                    structural_research=effective_regime == "structural_v2"
                ),
            )
        )
        frozen = stack.enter_context(
            freeze_time(first_event["available_at"], real_asyncio=True)
        )

        stack.enter_context(
            patch.object(app, "ZerodhaKiteClient", lambda *a, **k: broker)
        )
        stack.enter_context(patch.object(app, "RobustDataProvider", ArchivedProvider))
        stack.enter_context(patch.object(app, "WebSocketManager", ArchivedStream))
        for name in (
            "start_background_tasks",
            "schedule_instrument_refresh",
            "start_watchdog",
        ):
            stack.enter_context(patch.object(app, name, lambda *a, **k: []))

        # Drive the canonical candle owner by recorded time, not asyncio sleep.
        stack.enter_context(
            patch.object(
                app.MarketDataManager, "_ensure_candle_flush_task", lambda *a, **k: None
            )
        )

        async def captured_history_only(ctx: Any, **kwargs: Any) -> dict[str, Any]:
            # Historical-data boundary: missing history stays missing. No REST,
            # no synthetic candles, and no weakening of the readiness decision.
            basket = ctx.active_contract_basket or {}
            selection = app.get_active_contract_selection(ctx)
            mdm = ctx.market_data_manager
            runner = ctx.strategy_runner
            symbols = dict.fromkeys(
                mdm._canonical_symbol(symbol)
                for symbol in (
                    basket.get("spot_symbol") or "NSE:NIFTY",
                    selection.futures_symbol,
                    selection.selected_ce,
                    selection.selected_pe,
                    *(basket.get("all_symbols") or []),
                    *(basket.get("token_by_symbol") or {}),
                )
                if symbol
            )
            for symbol in symbols:
                required = (
                    kwargs["option_required_bars"]
                    if symbol.endswith(("CE", "PE"))
                    else kwargs["context_required_bars"]
                )
                runner.sync_history_from_mdm(
                    symbol,
                    required_bars=required,
                    reason="captured_history",
                    role=runner._history_role_for_symbol(symbol),
                    request_if_short=False,
                )
            return {}

        stack.enter_context(
            patch.object(app, "_ensure_active_basket_history", captured_history_only)
        )
        settings = get_settings()
        for name, value in snapshot["effective_settings"].items():
            if name not in {
                "risk",
                "orders",
                "elite",
                "execution",
                "regime",
                "selector",
                "liquidity",
                "option_universe",
            }:
                raise ValueError("replay_settings_section_invalid")
            setattr(settings, name, _restore_settings(getattr(settings, name), value))
        if snapshot.get("app_risk"):
            settings.app.risk = type(settings.app.risk).model_validate(
                snapshot["app_risk"]
            )
        if snapshot.get("quote_stale_threshold_ms"):
            settings.app.quote_stale_threshold_ms = int(
                snapshot["quote_stale_threshold_ms"]
            )
        settings.enable_live = (
            True  # strategy profile only; adapters and network remain isolated
        )
        runner_config = StrategyRunnerConfig(**snapshot["runner_config"])
        stack.enter_context(
            patch.object(app, "_get_strategy_config", lambda config: runner_config)
        )
        try:

            async def initialize() -> Any:
                return app.initialize_components(settings)

            ctx = loop.run_until_complete(initialize())
            if ofi_holdoff_policy is not None and any(
                os.getenv(key) != overrides[key]
                for key in (
                    "ORDERFLOW_OFI_REVERSAL_HOLDOFF_SECONDS",
                    "ORDERFLOW_OFI_ADAPTIVE_HOLDOFF_ENABLED",
                    "ORDERFLOW_OFI_RECOVERY_REPLAY",
                )
            ):
                raise RuntimeError("replay_ofi_holdoff_policy_not_applied")
            if expected_roles is not None:
                effective_roles = _captured_strategy_roles(
                    getattr(ctx.strategy_runner, "_strategy_profile", None)
                )
                if effective_roles != expected_roles:
                    raise RuntimeError("replay_captured_portfolio_mismatch")
            if range_vwap and not ctx.strategy_manager.can_evaluate_verified_reversal():
                raise RuntimeError("replay_range_vwap_policy_unavailable")
            broker.paper = ctx.paper_engine
            ctx.order_manager.set_broker_client(broker)

            async def attach_loop() -> None:
                ctx.strategy_runner.attach_runtime_loop(loop)

            loop.run_until_complete(attach_loop())
            equity_peak = max_drawdown = 0.0
            regime_refresh_minute: int | None = None
            mdm = ctx.market_data_manager
            regime_symbols: set[str] = set()
            regime_completed: dict[str, Any] = {}
            regime_refresh_count = 0
            warmup_refresh_count = 0
            warmup_bar_timestamps: set[float] = set()
            opening_25_bar_timestamps: set[float] = set()
            readiness_refresh_count = 0
            evaluation_ready_count = 0
            reconciliation_success_count = 0
            snapshot_history_rows = 0
            snapshot_import_accepted_rows = 0
            readiness_interval: int | None = None
            flush_second: int | None = None
            captured_generations: dict[tuple[str, int], tuple[int, int]] = {}
            rebound_generation_count = 0

            for event in chain((first_event,), events):
                observed_at = datetime.fromisoformat(event["available_at"])
                frozen.move_to(observed_at)
                payload = event["payload"]
                observed_epoch = int(observed_at.timestamp())
                observed_minute = observed_epoch // 60
                # Match the live rearm cadence without background wall-clock tasks.
                observed_readiness_interval = observed_epoch // 30
                refresh_regime = observed_minute != regime_refresh_minute
                if event["kind"] == "snapshot":
                    if payload.get("initial_positions") and event is first_event:
                        raise ValueError("replay_initial_positions_unsupported")
                    basket = payload["basket"]
                    ctx.active_contract_basket = basket
                    ctx.active_trading_universe = basket
                    ctx.market_data_manager.set_active_contract_basket(basket)
                    ctx.strategy_runner.set_active_trading_universe(basket)
                    if ctx.data_hub:
                        ctx.data_hub.set_active_contract_basket(basket)
                    token_map = basket.get("token_by_symbol") or {}
                    if not token_map:
                        raise ValueError("replay_basket_token_map_missing")
                    ctx.active_symbol_tokens = dict(token_map)

                    async def register_captured_symbols() -> None:
                        runner = ctx.strategy_runner
                        for symbol, token in token_map.items():
                            normalized = runner._normalize_symbol(symbol)
                            active = normalized in runner._active_symbols
                            subscribed = runner.has_datahub_subscription(
                                symbol, int(token)
                            )
                            if not (active and subscribed):
                                app._register_and_subscribe_live_symbol(
                                    ctx,
                                    symbol,
                                    int(token),
                                    reason="recorded_basket",
                                    role=(
                                        "tradable_option"
                                        if symbol.endswith(("CE", "PE"))
                                        else "context"
                                    ),
                                )

                    loop.run_until_complete(register_captured_symbols())
                    if "subscription_generations" in payload:
                        _restore_captured_generations(
                            mdm,
                            payload["subscription_generations"],
                            captured_generations,
                        )
                    for symbol, bars in payload.get("history", {}).items():
                        completed = [
                            bar
                            for bar in bars
                            if datetime.fromisoformat(str(bar["timestamp"]))
                            + timedelta(minutes=1)
                            <= observed_at
                        ]
                        if completed:
                            snapshot_history_rows += len(completed)
                            imported = mdm.import_historical_ohlc(symbol, completed)
                            if imported.status not in {
                                "success_new_bars",
                                "success_idempotent",
                            }:
                                raise ValueError(
                                    "replay_snapshot_history_import_failed"
                                )
                            snapshot_import_accepted_rows += imported.accepted_rows
                            ctx.strategy_runner.sync_history_from_mdm(
                                symbol,
                                required_bars=len(completed),
                                reason="recorded_warmup",
                                request_if_short=False,
                            )

                    regime_symbols = {
                        mdm._canonical_symbol(
                            ctx.market_regime_manager._indicator_symbol
                        )
                    }
                    future = mdm.get_active_nifty_future_symbol_cached()
                    if future:
                        regime_symbols.add(mdm._canonical_symbol(future))
                    regime_completed = {
                        underlying: mdm.get_candle_engine(
                            underlying
                        ).latest_finalized_minute()
                        for underlying in regime_symbols
                    }
                    # Hydrated history must be visible to the regime gate before
                    # the runner can evaluate the recorded universe.
                    loop.run_until_complete(
                        ctx.market_regime_manager.refresh_from_indicators()
                    )
                    regime_refresh_minute = observed_minute
                    regime_refresh_count += 1
                    refresh_regime = False

                    async def start_runner() -> None:
                        ctx.strategy_runner.start()

                    loop.run_until_complete(start_runner())
                else:
                    tick = dict(payload)
                    symbol = str(tick["symbol"])
                    # Delivered observations have already passed the captured
                    # process's admission checks. Only translate its local ID.
                    if _rebind_delivered_generation(mdm, tick, captured_generations):
                        rebound_generation_count += 1
                    tick["_volume_delta_normalized"] = True
                    ctx.market_data_manager._process_queued_tick(tick)
                    canonical_symbol = mdm._canonical_symbol(symbol)
                    # Finalize due observed candles after applying this tick.
                    # No fabricated minutes; retain the canonical backlog guard.
                    flushed = 0
                    if observed_epoch != flush_second:
                        flushed = mdm.flush_due_candles(now=observed_at)
                        flush_second = observed_epoch
                    changed_symbols = (
                        regime_symbols
                        if flushed
                        else regime_symbols.intersection({canonical_symbol})
                    )
                    for underlying in changed_symbols:
                        completed = mdm.get_candle_engine(
                            underlying
                        ).latest_finalized_minute()
                        if completed is not None and completed != regime_completed.get(
                            underlying
                        ):
                            regime_completed[underlying] = completed
                            refresh_regime = True
                    if refresh_regime:
                        # Use replay time, never a wall-clock background timer.
                        # The owner still validates freshness and completed evidence.
                        loop.run_until_complete(
                            ctx.market_regime_manager.refresh_from_indicators()
                        )
                        regime_refresh_minute = observed_minute
                        regime_refresh_count += 1
                    broker.paper.process_quote(symbol)
                    broker.publish_updates()

                if (
                    opening_adx_warmup or futures_opening_25
                ) and warmup_refresh_count != regime_refresh_count:
                    warmup_refresh_count = regime_refresh_count
                    raw = ctx.market_regime_manager.get_raw_snapshot()
                    if raw is not None:
                        stamp = raw.adjustments.get("completed_bar_timestamp")
                        bars = raw.adjustments.get("future_verified_completed_bars")
                        if isinstance(stamp, (int, float)):
                            if raw.adjustments.get("opening_adx_warmup_bars"):
                                warmup_bar_timestamps.add(float(stamp))
                            if (
                                futures_opening_25
                                and raw.reason == "futures_vwap_structure"
                                and isinstance(bars, (int, float))
                                and 25 <= bars < 30
                            ):
                                opening_25_bar_timestamps.add(float(stamp))

                loop.run_until_complete(_drain_evaluations(ctx.strategy_runner))
                if (
                    event["kind"] == "snapshot"
                    or observed_readiness_interval != readiness_interval
                ):
                    # Reconcile actual simulated broker state before readiness.
                    # Never assert the broker or execution-ready flags directly.
                    loop.run_until_complete(
                        app._reconcile_state(ctx, source="recorded_clock")
                    )
                    if (
                        not ctx.position_reconciliation_failed
                        and app._reconciliation_is_fresh(ctx)
                    ):
                        reconciliation_success_count += 1
                    loop.run_until_complete(
                        app._recompute_and_push_runtime_readiness(
                            ctx, reason="recorded_clock"
                        )
                    )
                    readiness_interval = observed_readiness_interval
                    readiness_refresh_count += 1
                    evaluation_ready_count += int(ctx.evaluation_ready)
                    loop.run_until_complete(_drain_evaluations(ctx.strategy_runner))
                broker.publish_updates()
                equity = broker.account()["net_equity_pnl"]
                equity_peak = max(equity_peak, equity)
                max_drawdown = max(max_drawdown, equity_peak - equity)
            if archive_fingerprint(path) != archive_sha:
                raise ValueError("replay_archive_changed_during_execution")
            profile = ctx.strategy_manager.get_strategy_mode_profile()
            if (
                profile.get("raw_mode") != "LIVE_SIMULATION"
                or profile.get("live_effective") is not True
            ):
                raise RuntimeError("replay_strategy_mode_mismatch")
            orders = broker.get_orders()
            report = {
                "scope": "production_composition_recorded_feed_replay",
                "live_equivalent": False,
                "evidence_label": "RESEARCH_CANDIDATE",
                "events_processed": event_count,
                "snapshots_processed": snapshot_count,
                "run_epochs_processed": 1,
                "regime_refresh_count": regime_refresh_count,
                "regime_profile": effective_regime,
                "requested_regime_profile": regime_profile,
                "regime_profile_source": regime_source,
                "regime_diagnostics": to_json_safe(
                    ctx.market_regime_manager.build_diagnostics()
                ),
                "candle_counts": {
                    symbol: len(ctx.market_data_manager.get_ohlc_bars(symbol))
                    for symbol in (snapshot["basket"].get("all_symbols") or [])
                },
                "runtime_owners": {
                    name: type(getattr(ctx, name)).__name__
                    for name in (
                        "strategy_runner",
                        "risk_manager",
                        "order_manager",
                        "bracket_manager",
                        "position_manager",
                    )
                },
                "archive_sha256": archive_sha,
                "captured_revision": snapshot.get("code_revision"),
                "adaptive_policy_source": adaptive_source,
                "adaptive_profit_lock_enabled": adaptive_value == "true",
                "slippage_bps_per_side": slippage_bps,
                "orders": to_json_safe(orders),
                "modeled_account": broker.account(),
                "max_equity_drawdown": max_drawdown,
                "strategy_mode_profile": profile,
                "range_vwap_research_enabled": range_vwap,
                "trend_compression_replay": trend_compression,
                "trend_compression_retest_replay": trend_compression_retest,
                "captured_tcb_live_retest": captured_tcb,
                "captured_portfolio_preserved": expected_roles is not None,
                "ofi_recovery_replay": ofi_recovery,
                "ofi_holdoff_policy": ofi_holdoff_policy,
                "opening_adx_warmup_replay": opening_adx_warmup,
                "futures_led_regime_replay": effective_futures,
                "futures_led_regime_source": (
                    "research_override"
                    if futures_led_regime
                    else "captured_policy" if captured_futures else "baseline"
                ),
                "opening_adx_warmup_completed_bars": sorted(warmup_bar_timestamps),
                "futures_structure_v3": captured_v3,
                "futures_opening_25_replay": futures_opening_25,
                "futures_opening_25_completed_bars": sorted(opening_25_bar_timestamps),
                "vwap_adaptive_continuation_distance_replay": (
                    vwap_adaptive_continuation_distance
                ),
                "vwap_retest_rebreak_only": vwap_retest_rebreak_only,
                "vwap_local_anchor_replay": vwap_local_anchor,
                "vwap_directional_volatile_replay": vwap_directional_volatile,
                "range_vwap_local_replay": range_vwap_local,
                "positions": to_json_safe(broker.get_positions()),
                "runner_status": to_json_safe(ctx.strategy_runner.get_status()),
                "replay_path_diagnostics": {
                    "readiness_refresh_count": readiness_refresh_count,
                    "evaluation_ready_count": evaluation_ready_count,
                    "reconciliation_success_count": reconciliation_success_count,
                    "snapshot_history_rows": snapshot_history_rows,
                    "snapshot_import_accepted_rows": snapshot_import_accepted_rows,
                    "rebound_generation_count": rebound_generation_count,
                    "runner_ticks_total": (
                        ctx.strategy_runner._runner_tick_received_count
                    ),
                    "entry_enqueued_total": (
                        ctx.strategy_runner._entry_eval_enqueue_count
                    ),
                    "entry_started_total": (
                        ctx.strategy_runner._entry_eval_started_count
                    ),
                    "entry_completed_total": (
                        ctx.strategy_runner._entry_eval_completed_count
                    ),
                    "data_hard_ready": ctx.data_hard_ready,
                    "evaluation_ready": ctx.evaluation_ready,
                    "readiness_blockers": list(ctx.readiness_blockers),
                },
                "limitations": [
                    "Simulated fills, not exchange execution",
                    "Initial decision/cooldown/risk state is not restored",
                    "Captured baskets are replayed, not independently reselected",
                    "Background recovery and scheduling differ from production",
                ],
            }
            (output / "report.json").write_text(json.dumps(report, allow_nan=False))
            return report
        finally:
            if ctx is not None:
                loop.run_until_complete(
                    app.shutdown_sequence(ctx, reason="historical_replay")
                )
            for task in asyncio.all_tasks(loop):
                task.cancel()
            loop.run_until_complete(asyncio.sleep(0))
            loop.close()
            asyncio.set_event_loop(None)
