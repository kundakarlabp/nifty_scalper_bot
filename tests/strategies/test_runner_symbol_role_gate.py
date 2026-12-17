from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nifty_scalper_bot.core.message_bus import MessageBus
from nifty_scalper_bot.execution.affordability import evaluate_minimum_lot_affordability
from nifty_scalper_bot.strategies.runner import (
    EntryEvaluationRoute,
    MarketRegime,
    MarketState,
    RunnerState,
    StrategyRunner,
    StrategyRunnerConfig,
    SymbolRuntimeState,
    SymbolState,
)
from nifty_scalper_bot.strategies.signal_generator import Signal


def runner():
    r = StrategyRunner.__new__(StrategyRunner)
    r._active_selected_ce = "NFO:NIFTY26JUN24000CE"
    r._active_selected_pe = "NFO:NIFTY26JUN24000PE"
    r._selected_ce_symbol = None
    r._selected_pe_symbol = None
    r._pending_selected_ce = None
    r._pending_selected_pe = None
    r._active_contract_basket = None
    r._data_hub = None
    r._market_data = None
    r._position_manager = SimpleNamespace(has_open_position=lambda _s: False)
    return r


def test_futures_context_updates_context_but_does_not_enter_phase9_entry():
    r = runner()
    strategy_manager = Mock()
    order_manager = Mock()

    assert (
        r._entry_evaluation_route("NFO:NIFTY26JUNFUT")
        == EntryEvaluationRoute.CONTEXT_ONLY
    )
    strategy_manager.generate_signal.assert_not_called()
    order_manager.submit.assert_not_called()


def test_plain_spot_context_routes_as_context_only_snapshot_update():
    assert (
        runner()._entry_evaluation_route("NSE:NIFTY")
        == EntryEvaluationRoute.CONTEXT_ONLY
    )


def test_spot_with_underlying_role_routes_as_underlying_trigger():
    r = runner()
    r._trigger_candidate_symbols = {"NSE:NIFTY"}

    assert r._entry_evaluation_route("NSE:NIFTY") == EntryEvaluationRoute.UNDERLYING


def test_non_selected_option_context_cannot_trigger_entry():
    assert (
        runner()._entry_evaluation_route("NFO:NIFTY26JUN24100CE")
        == EntryEvaluationRoute.CONTEXT_ONLY
    )


def test_selected_option_can_trigger_entry():
    assert (
        runner()._entry_evaluation_route("NFO:NIFTY26JUN24000CE")
        == EntryEvaluationRoute.OPTION_CANDIDATE
    )


def test_open_position_role_can_trigger_management_path():
    r = runner()
    r._position_manager = SimpleNamespace(
        has_open_position=lambda s: s.endswith("24100CE")
    )
    assert (
        r._entry_evaluation_route("NFO:NIFTY26JUN24100CE")
        == EntryEvaluationRoute.POSITION_MANAGEMENT
    )


class _SilentLogger:
    def debug(self, *_args, **_kwargs):
        return None

    def info(self, *_args, **_kwargs):
        return None

    def warning(self, *_args, **_kwargs):
        return None

    def error(self, *_args, **_kwargs):
        return None

    def exception(self, *_args, **_kwargs):
        return None


class _Indicator:
    def get_history(self, _symbol):
        return [{"timestamp": time.time()}] * 100

    def has_min_bars(self, _symbol, _required):
        return True

    def update_price(self, *_args, **_kwargs):
        return None

    def update_bar(self, *_args, **_kwargs):
        return None

    def set_runtime_context(self, *_args, **_kwargs):
        return None

    def get_indicators(self, *_args, **_kwargs):
        return {
            "direction_bias": "CE",
            "underlying_direction_bias": "CE",
            "spot_fresh": True,
            "fut_fresh": True,
            "context_fresh": True,
            "underlying_direction_confidence": 0.9,
        }


class _MDM:
    def __init__(self, *, current_generation_ready: bool = True) -> None:
        self.current_generation_ready = current_generation_ready

    def classify_live_tick_readiness(self, symbol, token, *, max_age_s):
        return {
            "symbol": symbol,
            "token": token,
            "tracked": True,
            "subscription_requested": True,
            "subscription_confirmed": True,
            "token_matches": True,
            "expected_generation": 1,
            "tick_generation": 1 if self.current_generation_ready else None,
            "current_generation_tick_received": self.current_generation_ready,
            "tick_age_s": 1.0 if self.current_generation_ready else None,
            "fresh": self.current_generation_ready,
            "ready": self.current_generation_ready,
            "reason": (
                "ready"
                if self.current_generation_ready
                else "current_generation_tick_pending"
            ),
        }

    def get_candle_engine(self, _symbol):
        # A LIVE MDM always exposes the authoritative accessor, even before
        # a candle engine has warmed. The fixture must preserve that contract.
        return None

    def current_live_token(self, _symbol):
        return 1

    def subscribe(self, *_args, **_kwargs):
        return None

    def get_latest_tick(self, symbol):
        return {
            "symbol": symbol,
            "last_price": 24000.0,
            "ltp": 24000.0,
            "timestamp": time.time(),
        }


class _PositionManager:
    def get_position(self, _symbol):
        return None

    def has_open_position(self, _symbol):
        return False

    def is_flat(self, _symbol):
        return True


class _OrderManager:
    def __init__(self) -> None:
        self.submit = Mock(return_value="OID-1")

    def submit_trade_plan(self, plan):
        return self.submit(plan)

    def resolve_lot_size(self, _symbol):
        return 75

    def is_kill_switch_active(self):
        return False

    def consume_skip_reason(self):
        return None

    def get_order(self, _order_id):
        return None


class _DataHub:
    def __init__(self) -> None:
        self.subscribed: list[tuple[str, object]] = []

    def subscribe_ticks(self, symbol, callback):
        self.subscribed.append((symbol, callback))


def _build_phase9_runner(
    monkeypatch,
    *,
    current_generation_ready: bool = True,
    expire_boot_grace: bool = True,
):
    monkeypatch.setenv("BROKER_API_KEY", "test")
    monkeypatch.setenv("BROKER_API_SECRET", "test")
    monkeypatch.setenv("BROKER_ACCESS_TOKEN", "test")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.get_market_state",
        lambda: MarketState.OPEN,
    )
    selected_ce = "NFO:NIFTY26JUN24000CE"
    risk_manager = SimpleNamespace(
        available_balance=100000.0,
        validate=Mock(return_value=True),
        is_circuit_breaker_tripped=lambda: (False, None),
    )
    strategy_manager = SimpleNamespace(
        generate_signal=Mock(
            return_value=Signal(
                "BUY",
                selected_ce,
                75,
                0.9,
                "test_underlying_signal",
                90.0,
                120.0,
                metadata={"timestamp": time.time()},
            )
        )
    )
    order_manager = _OrderManager()
    runner_obj = StrategyRunner(
        market_data_manager=_MDM(current_generation_ready=current_generation_ready),
        indicator_engine=_Indicator(),
        strategy_manager=strategy_manager,
        risk_manager=risk_manager,
        order_manager=order_manager,
        position_manager=_PositionManager(),
        message_bus=MessageBus(),
        config=StrategyRunnerConfig(signal_cooldown_seconds=0.0),
    )
    runner_obj._logger = _SilentLogger()
    runner_obj._active_symbols.update({"NSE:NIFTY", selected_ce})
    runner_obj._tracked_symbols.update(runner_obj._active_symbols)
    runner_obj._mdm_callback_registered = True
    runner_obj._active_selected_ce = selected_ce
    runner_obj._active_selected_pe = "NFO:NIFTY26JUN24000PE"
    runner_obj._active_basket_token_by_symbol = {selected_ce: 1}
    runner_obj._history_ready_by_symbol["NSE:NIFTY"] = True
    runner_obj._history_ready_by_symbol[selected_ce] = True
    runner_obj._data_phase["NSE:NIFTY"] = "LIVE"
    runner_obj._symbol_history = {"NSE:NIFTY": [{"timestamp": time.time()}]}
    runner_obj._last_bar_ts = {"NSE:NIFTY": datetime.now(timezone.utc)}
    runner_obj._symbol_state["NSE:NIFTY"] = SymbolRuntimeState("NSE:NIFTY", 100)
    runner_obj._symbol_state["NSE:NIFTY"].active = True
    runner_obj._symbol_states["NSE:NIFTY"] = SymbolState.READY
    runner_obj._runtime_startup_ready = True
    runner_obj._runtime_data_hard_ready = True
    runner_obj._runtime_evaluation_ready = True
    runner_obj._runtime_live_orders_armed = True
    runner_obj._runtime_readiness_reason = "ready"
    runner_obj.ready = True
    runner_obj._runner_state = (
        RunnerState.EXECUTION_ENABLED if expire_boot_grace else RunnerState.STARTING
    )
    runner_obj._startup_timestamp = (
        time.time() - 16.0 if expire_boot_grace else time.time()
    )
    runner_obj._emit_runner_eval_decision = Mock()
    runner_obj._health_watchdog = lambda: None
    runner_obj._should_log_throttled = lambda *_args, **_kwargs: False
    runner_obj._strategy_evaluation_allowed = lambda _symbol, trace_id=None: True
    runner_obj._same_bar_eval_reason = lambda **_kwargs: "intrabar_allowed"
    runner_obj.validate_market_depth = lambda: True
    runner_obj._update_symbol_readiness = lambda _symbol: SymbolState.READY
    runner_obj._ensure_symbol_vwap_state = lambda _symbol, _now: {
        "cum_vol": 0.0,
        "cum_pv": 0.0,
    }
    runner_obj._underlying_context_from_strategy_manager = lambda: {
        "direction_bias": "CE",
        "underlying_direction_bias": "CE",
        "spot_fresh": True,
        "fut_fresh": True,
        "context_fresh": True,
        "underlying_direction_confidence": 0.9,
    }
    runner_obj._symbol_live_entry_ready = lambda _symbol, signal=None, trace_id=None: (
        bool(risk_manager.validate()),
        "ready",
        {},
    )
    runner_obj._compute_regime_snapshot = lambda _symbol: MarketRegime.RANGE
    runner_obj.detect_market_regime = lambda _symbol: "normal"
    runner_obj._strategy_slots_available = lambda: True
    runner_obj._order_manager_kill_switch_status_for_entry = lambda: (False, {})
    runner_obj._schedule_signal_preparation = lambda signal, _price, _now, _trace_id: (
        order_manager.submit(signal) or True,
        "scheduled",
    )
    return runner_obj, strategy_manager, risk_manager, order_manager, selected_ce


def test_nifty_underlying_reaches_strategy_manager(monkeypatch):
    runner_obj, strategy_manager, risk_manager, order_manager, selected_ce = (
        _build_phase9_runner(monkeypatch)
    )
    runner_obj._trigger_candidate_symbols = {"NSE:NIFTY"}

    runner_obj._on_tick(
        "NSE:NIFTY",
        {
            "symbol": "NSE:NIFTY",
            "last_price": 24000.0,
            "timestamp": time.time(),
            "trace_id": "underlying-e2e",
            "source": "ws",
        },
    )

    assert (
        runner_obj._entry_evaluation_route("NSE:NIFTY")
        == EntryEvaluationRoute.UNDERLYING
    )
    strategy_manager.generate_signal.assert_called_once()
    risk_manager.validate.assert_called_once()
    order_manager.submit.assert_called_once()
    assert order_manager.submit.call_args.args[0].symbol == selected_ce


def test_underlying_generated_candidate_activation_failure_blocks_after_signal(
    monkeypatch,
):
    runner_obj, strategy_manager, risk_manager, order_manager, _selected_ce = (
        _build_phase9_runner(monkeypatch, current_generation_ready=False)
    )
    runner_obj._trigger_candidate_symbols = {"NSE:NIFTY"}

    runner_obj._on_tick(
        "NSE:NIFTY",
        {
            "symbol": "NSE:NIFTY",
            "last_price": 24000.0,
            "timestamp": time.time(),
            "trace_id": "underlying-negative",
            "source": "ws",
        },
    )

    strategy_manager.generate_signal.assert_called_once()
    risk_manager.validate.assert_not_called()
    order_manager.submit.assert_not_called()
    assert any(
        call.kwargs.get("reason") == "candidate_activation_pending"
        for call in runner_obj._emit_runner_eval_decision.call_args_list
    )


def test_underlying_does_not_evaluate_during_boot_grace(monkeypatch):
    runner_obj, strategy_manager, risk_manager, order_manager, _ = (
        _build_phase9_runner(monkeypatch, expire_boot_grace=False)
    )

    runner_obj._on_tick(
        "NSE:NIFTY",
        {
            "symbol": "NSE:NIFTY",
            "last_price": 24000.0,
            "timestamp": time.time(),
            "trace_id": "boot-grace",
            "source": "ws",
        },
    )

    strategy_manager.generate_signal.assert_not_called()
    risk_manager.validate.assert_not_called()
    order_manager.submit.assert_not_called()


def test_spot_context_does_not_require_option_subscription_activation():
    r = runner()
    r._live_symbol_activation = Mock(
        side_effect=AssertionError("context symbol must not be activation gated")
    )

    assert r._entry_evaluation_route("NSE:NIFTY") == EntryEvaluationRoute.CONTEXT_ONLY
    r._live_symbol_activation.assert_not_called()


def test_non_selected_option_context_does_not_enter_phase9_entry():
    assert (
        runner()._entry_evaluation_route("NFO:NIFTY26JUN24100CE")
        == EntryEvaluationRoute.CONTEXT_ONLY
    )


def test_selected_option_enters_phase9_when_fully_active():
    assert (
        runner()._entry_evaluation_route("NFO:NIFTY26JUN24000CE")
        == EntryEvaluationRoute.OPTION_CANDIDATE
    )


def test_open_position_routes_to_management_not_new_entry():
    r = runner()
    r._position_manager = SimpleNamespace(
        has_open_position=lambda s: s.endswith("24100CE")
    )
    strategy_manager = Mock()
    order_manager = Mock()

    assert (
        r._entry_evaluation_route("NFO:NIFTY26JUN24100CE")
        == EntryEvaluationRoute.POSITION_MANAGEMENT
    )
    strategy_manager.generate_signal.assert_not_called()
    order_manager.submit.assert_not_called()


def test_dynamic_selected_option_datahub_delivery_uses_real_subscription_path():
    r = runner()
    datahub = _DataHub()
    selected_ce = "NFO:NIFTY26JUN24000CE"
    r._data_hub = datahub
    r._active_symbols = {selected_ce}
    # Intentionally do not pre-create _datahub_registered_symbols; _subscribe_symbol
    # must initialize and populate it through the real registration path.
    if hasattr(r, "_datahub_registered_symbols"):
        delattr(r, "_datahub_registered_symbols")

    r._subscribe_symbol(selected_ce)

    assert datahub.subscribed and datahub.subscribed[0][0] == selected_ce
    assert selected_ce in r._datahub_registered_symbols
    assert r._runner_delivery_ready_for_symbol(selected_ce) is True


def test_runner_delivery_requires_callback_registration():
    r = runner()
    selected_ce = "NFO:NIFTY26JUN24000CE"
    r._data_hub = _DataHub()
    r._active_symbols = {selected_ce}
    r._datahub_registered_symbols = set()

    assert r._runner_delivery_ready_for_symbol(selected_ce) is False


def test_expiry_entry_policy_blocks_before_live_readiness_and_preparation(monkeypatch):
    runner_obj, strategy_manager, risk_manager, order_manager, _selected_ce = (
        _build_phase9_runner(monkeypatch)
    )
    runner_obj._trigger_candidate_symbols = {"NSE:NIFTY"}
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.expiry_theta_block",
        lambda: (True, "expiry_day_after_13:30_ist"),
    )

    runner_obj._on_tick(
        "NSE:NIFTY",
        {
            "symbol": "NSE:NIFTY",
            "last_price": 24000.0,
            "timestamp": time.time(),
            "trace_id": "expiry-entry-pregate",
            "source": "ws",
        },
    )

    strategy_manager.generate_signal.assert_called_once()
    risk_manager.validate.assert_not_called()
    order_manager.submit.assert_not_called()
    assert any(
        call.kwargs.get("stage") == "phase10_entry_policy"
        and call.kwargs.get("reason") == "expiry_day_after_13:30_ist"
        and call.kwargs.get("allowed") is False
        for call in runner_obj._emit_runner_eval_decision.call_args_list
    )


@pytest.mark.parametrize(
    ("gate", "expected_reason"),
    [
        ("expiry", "expiry_day_after_13:30_ist"),
        ("live_readiness", "candidate_not_ready"),
        ("low_volatility", "low_volatility_rejected"),
        ("strategy_slots", "max_concurrent_strategies_reached"),
        ("trade_cooldown", "trade_cooldown_active"),
        ("pipeline_overload", "data_pipeline_overloaded"),
        ("live_orders_unarmed", "live_orders_not_armed"),
        ("preparation_failure", "signal_preparation_scheduling_failed"),
    ],
)
def test_phase10_prebroker_guards_emit_terminal_result(
    monkeypatch, gate, expected_reason
):
    runner_obj, strategy_manager, _risk_manager, order_manager, selected_ce = (
        _build_phase9_runner(monkeypatch)
    )
    runner_obj._trigger_candidate_symbols = {"NSE:NIFTY"}
    runner_obj._reject_signal_execution = Mock()
    runner_obj._config.trade_cooldown_seconds = 0.0
    runner_obj._emit_live_universe_bootstrap_status = lambda **_kwargs: None

    if gate == "expiry":
        monkeypatch.setattr(
            "nifty_scalper_bot.strategies.runner.expiry_theta_block",
            lambda: (True, "expiry_day_after_13:30_ist"),
        )
    elif gate == "live_readiness":
        runner_obj._symbol_live_entry_ready = lambda *_args, **_kwargs: (
            False,
            "candidate_not_ready",
            {},
        )
    elif gate == "low_volatility":
        runner_obj.detect_market_regime = lambda _symbol: "low_volatility"
        runner_obj._block_low_volatility = True
    elif gate == "strategy_slots":
        runner_obj._strategy_slots_available = lambda: False
    elif gate == "trade_cooldown":
        runner_obj._config.trade_cooldown_seconds = 30.0
        option_state = SymbolRuntimeState(selected_ce, 10)
        option_state.last_trade_at = time.time()
        runner_obj._symbol_state[selected_ce] = option_state
    elif gate == "pipeline_overload":
        runner_obj._market_data.pipeline_overloaded = True
    elif gate == "live_orders_unarmed":
        runner_obj._live_mode = True
        runner_obj._runtime_live_orders_armed = False
    elif gate == "preparation_failure":
        runner_obj._schedule_signal_preparation = lambda *_args: (
            False,
            "signal_preparation_scheduling_failed",
        )

    runner_obj._on_tick(
        "NSE:NIFTY",
        {
            "symbol": "NSE:NIFTY",
            "last_price": 24000.0,
            "timestamp": time.time(),
            "trace_id": f"phase10-{gate}",
            "source": "ws",
        },
    )

    strategy_manager.generate_signal.assert_called_once()
    order_manager.submit.assert_not_called()
    runner_obj._reject_signal_execution.assert_called_once()
    terminal = runner_obj._reject_signal_execution.call_args.kwargs
    assert terminal["reason"] == expected_reason
    assert terminal["details"]["broker_attempted"] is False


def test_expiry_buy_gate_does_not_block_sell_strategy(monkeypatch):
    runner_obj, strategy_manager, _risk_manager, order_manager, selected_ce = (
        _build_phase9_runner(monkeypatch)
    )
    runner_obj._trigger_candidate_symbols = {"NSE:NIFTY"}
    runner_obj._emit_live_universe_bootstrap_status = lambda **_kwargs: None
    strategy_manager.generate_signal.return_value = Signal(
        "SELL",
        selected_ce,
        75,
        0.9,
        "sell_strategy",
        120.0,
        90.0,
        metadata={"timestamp": time.time()},
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.expiry_theta_block",
        lambda: (True, "expiry_day_after_13:30_ist"),
    )

    runner_obj._on_tick(
        "NSE:NIFTY",
        {
            "symbol": "NSE:NIFTY",
            "last_price": 24000.0,
            "timestamp": time.time(),
            "trace_id": "expiry-sell-allowed",
            "source": "ws",
        },
    )

    order_manager.submit.assert_called_once()


def test_generated_candidate_and_terminal_result_share_one_trace(monkeypatch):
    runner_obj, _strategy_manager, _risk_manager, order_manager, _selected_ce = (
        _build_phase9_runner(monkeypatch)
    )
    runner_obj._trigger_candidate_symbols = {"NSE:NIFTY"}
    runner_obj._emit_live_universe_bootstrap_status = lambda **_kwargs: None
    runner_obj._logger = Mock()
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.expiry_theta_block",
        lambda: (True, "expiry_day_after_13:30_ist"),
    )

    runner_obj._on_tick(
        "NSE:NIFTY",
        {
            "symbol": "NSE:NIFTY",
            "last_price": 24000.0,
            "timestamp": time.time(),
            "trace_id": "candidate-terminal-contract",
            "source": "ws",
        },
    )

    events = [
        call.kwargs.get("extra", {})
        for call in runner_obj._logger.info.call_args_list
        if call.kwargs.get("extra", {}).get("event")
        in {"SIGNAL_CANDIDATE_GENERATED", "SIGNAL_EXECUTION_RESULT"}
    ]
    assert [event["event"] for event in events] == [
        "SIGNAL_CANDIDATE_GENERATED",
        "SIGNAL_EXECUTION_RESULT",
    ]
    assert {event["trace_id"] for event in events} == {"candidate-terminal-contract"}
    assert events[-1]["broker_attempted"] is False
    order_manager.submit.assert_not_called()


def _independent_fallback_runner(monkeypatch, *, cash_fallback=False):
    bot, manager, risk, orders, selected = _build_phase9_runner(monkeypatch)
    monkeypatch.setenv("PAPER_MODE", "false")
    monkeypatch.setenv("PAPER__ENABLED", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    candidate = "NFO:NIFTY26JUN24050CE" if cash_fallback else "NFO:NIFTY26JUN23950CE"
    bot._active_atm_strike = 24000
    bot._active_symbols.add(candidate)
    bot._tracked_symbols.add(candidate)
    bot._active_option_symbols = {selected, candidate}
    bot._active_basket_token_by_symbol = {selected: 1, candidate: 2}
    bot._eval_option_whitelist = {selected, candidate}
    bot._last_bar_ts[candidate] = datetime.now(timezone.utc)
    bot._symbol_history[candidate] = [{"timestamp": time.time()}] * 100
    bot._history_ready_by_symbol[candidate] = True
    bot._data_phase[candidate] = "LIVE"
    bot._symbol_state[candidate] = SymbolRuntimeState(candidate, 55)
    bot._symbol_state[candidate].active = True
    bot._symbol_states[candidate] = SymbolState.READY

    quotes = {
        selected: {"ltp": 28.0, "bid": 27.85, "ask": 27.95, "tick_age_ms": 100},
        candidate: {"ltp": 55.0, "bid": 54.85, "ask": 55.05, "tick_age_ms": 100},
    }
    if cash_fallback:
        monkeypatch.setenv("MAX_REPLACEMENT_STRIKE_DISTANCE", "50")
        monkeypatch.setenv("LIVE_ENTRY_MAX_NEAR_ATM_DISTANCE", "100")
        quotes[selected].update(ltp=140.0, bid=139.9, ask=140.1)
        quotes[candidate].update(ltp=95.0, bid=94.9, ask=95.1)
        decisions = {
            symbol: evaluate_minimum_lot_affordability(
                symbol=symbol,
                quote=quote,
                order_manager=orders,
                fallback_balance=8000.0,
            ).to_dict()
            for symbol, quote in quotes.items()
        }
        bot.set_runtime_readiness(
            data_hard_ready=True,
            evaluation_ready=True,
            live_orders_armed=True,
            minimum_lot_affordability_by_symbol=decisions,
            capacity_observed_mono=time.monotonic(),
        )
    bot._get_cached_quote_for_live_entry = lambda symbol: quotes.get(symbol, {})
    return bot, manager, risk, orders, selected, candidate, quotes


@pytest.mark.parametrize(
    ("quality", "expected_tradable", "expected_depth"),
    [
        ({"tradable_quote": False}, False, True),
        ({"hard_readiness_eligible": False}, False, True),
        ({"depth": {"buy": [], "sell": []}}, True, False),
        ({"depth": None, "depth_available": False}, True, False),
        ({"tradable_quote": True}, True, True),
    ],
)
def test_runner_preserves_canonical_quote_quality_in_strategy_context(
    monkeypatch, quality, expected_tradable, expected_depth
):
    bot, manager, _risk, orders, _selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch)
    )
    manager.generate_signal.return_value = None
    captured = Mock()
    bot._indicator_engine.set_runtime_context = captured
    price = quotes[candidate]["ltp"]
    depth = {
        "buy": [{"price": 54.85, "quantity": 100}],
        "sell": [{"price": 55.05, "quantity": 100}],
    }
    canonical = {
        **quotes[candidate],
        "tradable_quote": True,
        "depth": depth,
        "depth_available": True,
        **quality,
    }
    bot.get_quote = lambda symbol: canonical if symbol == candidate else None
    bot._on_tick(
        candidate,
        {
            "symbol": candidate,
            "ltp": price,
            "last_price": price,
            "bid": quotes[candidate]["bid"],
            "ask": quotes[candidate]["ask"],
            "depth": depth,
            "depth_available": True,
            "tradable_quote": True,
            "timestamp": time.time(),
            "source": "ws",
            "trace_id": "canonical-quote-quality",
        },
    )

    snapshots = [
        call.args[1]
        for call in captured.call_args_list
        if call.args[0] == candidate and "tradable_quote" in call.args[1]
    ]
    assert snapshots
    assert snapshots[-1]["tradable_quote"] is expected_tradable
    assert snapshots[-1]["depth_available"] is expected_depth
    assert snapshots[-1]["quote_depth_valid"] is expected_depth
    orders.submit.assert_not_called()


@pytest.mark.parametrize("cash_fallback", [False, True])
def test_independent_fallback_evaluates_own_signal(monkeypatch, cash_fallback) -> None:
    bot, manager, _risk, orders, selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch, cash_fallback=cash_fallback)
    )
    # The adjacent contract is an independent strategy input, not a rewrite
    # of a signal for the selected CE.
    price = quotes[candidate]["ltp"]
    manager.generate_signal.return_value = Signal(
        "BUY",
        candidate,
        75,
        0.9,
        "VWAPPro",
        price - 5.0,
        price + 10.0,
        metadata={"strategy": "VWAPPro", "setup_id": "own-candidate-closed-bar"},
    )
    captured = []

    def capture_signal(signal, _price, _now, _trace):
        captured.append(signal)
        return True, None

    bot._schedule_signal_preparation = capture_signal

    assert (
        bot._entry_evaluation_route(selected) == EntryEvaluationRoute.OPTION_CANDIDATE
    )
    assert (
        bot._entry_evaluation_route(candidate) == EntryEvaluationRoute.OPTION_CANDIDATE
    )
    bot._on_tick(
        candidate,
        {
            "symbol": candidate,
            "ltp": price,
            "last_price": price,
            "bid": quotes[candidate]["bid"],
            "ask": quotes[candidate]["ask"],
            "timestamp": time.time(),
            "source": "ws",
            "trace_id": "independent-own-setup",
        },
    )

    manager_calls = manager.generate_signal.call_args_list
    assert any(call.args[0] == candidate for call in manager_calls)
    assert len(captured) == 1
    assert captured[0].symbol == candidate
    assert captured[0].metadata["setup_id"] == "own-candidate-closed-bar"
    assert captured[0].metadata["_independent_premium_fallback"] is True
    assert captured[0].metadata["_independent_premium_selected_origin"] == selected
    orders.submit.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        "selected_no_longer_cheap",
        "candidate_below_floor",
        "candidate_quote_stale",
        "selected_quote_stale",
        "candidate_timestamp_invalid",
        "selected_timestamp_invalid",
        "candidate_spread_wide",
        "candidate_not_tradable",
        "candidate_not_tokenized",
        "option_bar_old",
        "selected_only",
        "disabled",
    ],
)
def test_independent_itm_fallback_remains_fail_closed(monkeypatch, change) -> None:
    bot, _manager, _risk, _orders, selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch)
    )
    if change == "selected_no_longer_cheap":
        quotes[selected]["ltp"] = 45.0
    elif change == "candidate_below_floor":
        quotes[candidate]["ltp"] = 38.0
    elif change == "candidate_quote_stale":
        quotes[candidate]["tick_age_ms"] = 100_000
    elif change == "selected_quote_stale":
        quotes[selected]["tick_age_ms"] = 100_000
    elif change == "candidate_timestamp_invalid":
        quotes[candidate]["timestamp_quality"] = "invalid"
    elif change == "selected_timestamp_invalid":
        quotes[selected]["timestamp_quality"] = "synthetic"
    elif change == "candidate_spread_wide":
        quotes[candidate]["bid"] = 40.0
        quotes[candidate]["ask"] = 60.0
    elif change == "candidate_not_tradable":
        quotes[candidate]["tradable_quote"] = False
    elif change == "candidate_not_tokenized":
        bot._active_basket_token_by_symbol.pop(candidate)
    elif change == "option_bar_old":
        bot._last_bar_ts[candidate] = datetime.fromtimestamp(
            time.time() - 600, tz=timezone.utc
        )
    elif change == "selected_only":
        monkeypatch.setenv("LIVE_ENTRY_SELECTED_ONLY", "true")
    elif change == "disabled":
        monkeypatch.setenv("INDEPENDENT_ITM_PREMIUM_FALLBACK_ENABLED", "false")

    assert bot._entry_evaluation_route(candidate) == EntryEvaluationRoute.CONTEXT_ONLY
    assert (
        bot._entry_evaluation_route(selected) == EntryEvaluationRoute.OPTION_CANDIDATE
    )


@pytest.mark.parametrize(
    "change",
    [
        "missing_capacity",
        "expired_capacity",
        "selected_now_affordable",
        "candidate_now_unaffordable",
        "selected_cash_unknown",
        "candidate_cash_unknown",
        "candidate_token_changed",
        "candidate_quote_stale",
        "outside_strike_policy",
        "selected_only",
        "disabled",
    ],
)
def test_independent_cash_fallback_fails_closed(monkeypatch, change) -> None:
    bot, _manager, _risk, _orders, selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch, cash_fallback=True)
    )
    assert (
        bot._entry_evaluation_route(candidate) == EntryEvaluationRoute.OPTION_CANDIDATE
    )
    if change == "missing_capacity":
        bot._runtime_capacity_snapshot = None
    elif change == "expired_capacity":
        snapshot = bot._runtime_capacity_snapshot
        bot._runtime_capacity_snapshot = (time.monotonic() - 600, *snapshot[1:])
    elif change == "selected_now_affordable":
        quotes[selected].update(ltp=100.0, bid=99.9, ask=100.1)
    elif change == "candidate_now_unaffordable":
        quotes[candidate].update(ltp=140.0, bid=139.9, ask=140.1)
    elif change == "selected_cash_unknown":
        bot._runtime_capacity_snapshot[3][selected]["determinate"] = False
    elif change == "candidate_cash_unknown":
        bot._runtime_capacity_snapshot[3][candidate]["determinate"] = False
    elif change == "candidate_token_changed":
        bot._active_basket_token_by_symbol[candidate] = 99
    elif change == "candidate_quote_stale":
        quotes[candidate]["tick_age_ms"] = 100_000
    elif change == "outside_strike_policy":
        monkeypatch.setenv("MAX_REPLACEMENT_STRIKE_DISTANCE", "25")
    elif change == "selected_only":
        monkeypatch.setenv("LIVE_ENTRY_SELECTED_ONLY", "true")
    elif change == "disabled":
        monkeypatch.setenv("INDEPENDENT_ITM_PREMIUM_FALLBACK_ENABLED", "false")

    assert bot._entry_evaluation_route(candidate) == EntryEvaluationRoute.CONTEXT_ONLY
    assert (
        bot._entry_evaluation_route(selected) == EntryEvaluationRoute.OPTION_CANDIDATE
    )


@pytest.mark.parametrize(
    "nearer_invalid", ["stale_quote", "unaffordable_ask", "stale_bar", "wide_spread"]
)
def test_cash_fallback_ignores_nearer_contract_without_current_proof(
    monkeypatch, nearer_invalid
) -> None:
    from datetime import timedelta

    bot, _manager, _risk, orders, selected, nearer, quotes = (
        _independent_fallback_runner(monkeypatch, cash_fallback=True)
    )
    farther = "NFO:NIFTY26JUN24100CE"
    monkeypatch.setenv("MAX_REPLACEMENT_STRIKE_DISTANCE", "100")
    monkeypatch.setenv("LIVE_ENTRY_MAX_NEAR_ATM_DISTANCE", "200")
    bot._active_symbols.add(farther)
    bot._tracked_symbols.add(farther)
    bot._active_option_symbols.add(farther)
    bot._active_basket_token_by_symbol[farther] = 3
    bot._eval_option_whitelist.add(farther)
    bot._last_bar_ts[farther] = datetime.now(timezone.utc)
    bot._symbol_history[farther] = [{"timestamp": time.time()}] * 100
    bot._history_ready_by_symbol[farther] = True
    bot._data_phase[farther] = "LIVE"
    bot._symbol_state[farther] = SymbolRuntimeState(farther, 55)
    bot._symbol_state[farther].active = True
    bot._symbol_states[farther] = SymbolState.READY
    quotes[farther] = {"ltp": 90.0, "bid": 89.9, "ask": 90.1, "tick_age_ms": 100}
    decisions = {
        symbol: evaluate_minimum_lot_affordability(
            symbol=symbol,
            quote=quote,
            order_manager=orders,
            fallback_balance=8000.0,
        ).to_dict()
        for symbol, quote in quotes.items()
    }
    bot.set_runtime_readiness(
        data_hard_ready=True,
        evaluation_ready=True,
        live_orders_armed=True,
        minimum_lot_affordability_by_symbol=decisions,
        capacity_observed_mono=time.monotonic(),
    )
    # With two qualified OTM legs, route only the nearer one.
    assert bot._entry_evaluation_route(nearer) == EntryEvaluationRoute.OPTION_CANDIDATE
    assert bot._entry_evaluation_route(farther) == EntryEvaluationRoute.CONTEXT_ONLY

    if nearer_invalid == "stale_quote":
        quotes[nearer]["tick_age_ms"] = 100_000
    elif nearer_invalid == "unaffordable_ask":
        quotes[nearer].update(ltp=140.0, bid=139.9, ask=140.1)
    elif nearer_invalid == "wide_spread":
        monkeypatch.setenv("SPREAD_MAX_PCT", "12.5")
        monkeypatch.setenv("EXECUTION_MAX_OPTION_SPREAD_PCT", "0.75")
        # Both legs still fit cash capacity, but only the farther leg
        # satisfies the binding execution spread cap.
        quotes[nearer].update(bid=94.0, ask=95.0)
    else:
        bot._last_bar_ts[nearer] = datetime.now(timezone.utc) - timedelta(minutes=5)

    assert bot._entry_evaluation_route(nearer) == EntryEvaluationRoute.CONTEXT_ONLY
    assert bot._entry_evaluation_route(farther) == EntryEvaluationRoute.OPTION_CANDIDATE
    assert (
        bot._entry_evaluation_route(selected) == EntryEvaluationRoute.OPTION_CANDIDATE
    )


@pytest.mark.parametrize("cash_fallback", [False, True])
@pytest.mark.parametrize("cap, expected", [("0.75", False), ("1.25", True)])
def test_independent_fallback_uses_binding_execution_spread(
    monkeypatch, cash_fallback, cap, expected
) -> None:
    bot, _manager, _risk, _orders, selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch, cash_fallback=cash_fallback)
    )
    monkeypatch.setenv("SPREAD_MAX_PCT", "12.5")
    monkeypatch.setenv("EXECUTION_MAX_OPTION_SPREAD_PCT", cap)
    monkeypatch.setenv("MAX_OPTION_SPREAD_PCT_FOR_EVAL", "1.5")
    price = quotes[candidate]["ltp"]
    quotes[candidate].update(bid=price * 0.995, ask=price * 1.005)

    assert bot._independent_premium_fallback_eligible(candidate) is expected
    assert (
        bot._entry_evaluation_route(candidate) == EntryEvaluationRoute.OPTION_CANDIDATE
    ) is expected
    assert (
        bot._entry_evaluation_route(selected) == EntryEvaluationRoute.OPTION_CANDIDATE
    )


def test_itm_fallback_accepts_full_depth_quote(monkeypatch) -> None:
    bot, _manager, _risk, _orders, _selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch)
    )
    # Zerodha FULL can expose top-of-book prices through depth, not flat keys.
    quotes[candidate].pop("bid")
    quotes[candidate].pop("ask")
    quotes[candidate]["depth"] = {
        "buy": [{"price": 54.85}],
        "sell": [{"price": 55.05}],
    }

    assert bot._independent_premium_fallback_eligible(candidate)
    assert (
        bot._entry_evaluation_route(candidate) == EntryEvaluationRoute.OPTION_CANDIDATE
    )


def test_nonselected_signal_cannot_borrow_selected_atm_setup(monkeypatch) -> None:
    bot, manager, _risk, orders, selected, candidate, _quotes = (
        _independent_fallback_runner(monkeypatch)
    )
    manager.generate_signal.return_value = Signal(
        "BUY", selected, 75, 0.9, "VWAPPro", 24.0, 40.0, metadata={}
    )
    dispatched = []
    bot._schedule_signal_preparation = (
        lambda signal, _price, _now, _trace: dispatched.append(signal)
    )

    bot._on_tick(
        candidate,
        {
            "symbol": candidate,
            "ltp": 55.0,
            "last_price": 55.0,
            "bid": 54.85,
            "ask": 55.05,
            "timestamp": time.time(),
            "source": "ws",
            "trace_id": "identity-conflict",
        },
    )

    assert dispatched == []
    assert orders.submit.call_count == 0
    assert any(
        call.kwargs.get("reason") == "independent_premium_fallback_changed"
        for call in bot._emit_runner_eval_decision.call_args_list
    )


def test_market_closed_admission_does_not_create_a_phantom_active_option(monkeypatch):
    monkeypatch.setenv("RUNNER_ALLOW_DYNAMIC_SYMBOL_ADD", "true")
    r = runner()
    r._lock = threading.RLock()
    r._symbol_state = {}
    r._running = True
    r._active_symbols = {"NFO:NIFTY26JUN24000CE"}
    r._frozen_universe = set(r._active_symbols)
    r._mirror_authoritative_candle_engine = Mock()
    r._dynamic_add_blocked_market_closed = Mock(return_value=True)
    r._config = StrategyRunnerConfig()
    r._logger = _SilentLogger()
    candidate = "NFO:NIFTY26JUN24100CE"

    assert r.add_symbol(candidate) is False
    assert candidate not in r._symbol_state
    assert candidate not in r._active_symbols
    assert candidate not in r._frozen_universe
