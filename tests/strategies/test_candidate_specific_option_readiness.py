from __future__ import annotations

import dataclasses
import time
from collections import deque
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from nifty_scalper_bot.strategies.runner import (
    ExecutionModeSnapshot,
    OptionSideReadiness,
    SignalExecutionResult,
    StrategyRunner,
)
from nifty_scalper_bot.strategies.signal_generator import Signal


def _runner() -> StrategyRunner:
    runner = object.__new__(StrategyRunner)
    runner._active_selected_ce = "NFO:CE"
    runner._active_selected_pe = "NFO:PE"
    runner._runtime_live_orders_armed = True
    runner._logger = SimpleNamespace(info=lambda *a, **k: None)
    return runner


def _snap(ce_ok: bool, pe_ok: bool):
    return {
        "CE": OptionSideReadiness(
            "CE",
            "NFO:CE",
            1,
            ce_ok,
            ce_ok,
            True,
            50 if ce_ok else 49,
            50,
            ce_ok,
            ce_ok,
            () if ce_ok else ("history_cold",),
        ),
        "PE": OptionSideReadiness(
            "PE",
            "NFO:PE",
            2,
            pe_ok,
            pe_ok,
            True,
            30 if pe_ok else 29,
            30,
            pe_ok,
            pe_ok,
            () if pe_ok else ("quote_missing",),
        ),
    }


def test_readiness_for_candidate_symbol_returns_candidate_side(monkeypatch):
    runner = _runner()
    monkeypatch.setattr(
        runner, "_option_side_readiness_snapshot", lambda **_: _snap(True, False)
    )
    assert runner._readiness_for_candidate_symbol("NFO:CE").executable is True
    pe = runner._readiness_for_candidate_symbol("NFO:PE")
    assert pe is not None
    assert pe.side == "PE"
    assert pe.executable is False
    assert pe.blockers == ("quote_missing",)


def test_near_atm_readiness_rechecks_own_symbol_not_selected_pointer(monkeypatch):
    runner = _runner()
    candidate = "NFO:NIFTY26O1925350PE"
    runner._current_active_contract_selection = lambda: SimpleNamespace(
        option_symbols=(candidate, "NFO:CE", "NFO:PE")
    )
    seen = []

    def snapshot(**kwargs):
        seen.append(kwargs)
        if not kwargs.get("pe_symbol"):
            return _snap(True, True)
        return {
            "PE": OptionSideReadiness(
                "PE",
                candidate,
                99,
                True,
                True,
                True,
                4,
                5,
                False,
                False,
                ("history_cold",),
            )
        }

    runner._option_side_readiness_snapshot = snapshot
    ready = runner._readiness_for_candidate_symbol(candidate)
    assert ready is not None and ready.symbol == candidate
    assert ready.executable is False
    assert ready.blockers == ("history_cold",)
    assert seen[-1]["pe_symbol"] == candidate


def test_near_atm_missing_own_readiness_fails_closed(monkeypatch):
    runner = _runner()
    candidate = "NFO:NIFTY26O1925350PE"
    runner._current_active_contract_selection = lambda: SimpleNamespace(
        option_symbols=(candidate, "NFO:CE", "NFO:PE")
    )
    runner._option_side_readiness_snapshot = lambda **kwargs: _snap(True, True)
    ready = runner._readiness_for_candidate_symbol(candidate)
    assert ready is not None and ready.symbol == candidate
    assert not ready.executable
    assert ready.blockers == ("candidate_readiness_unverified",)


def test_independent_required_bars_are_preserved_in_snapshot(monkeypatch):
    runner = _runner()
    monkeypatch.setattr(
        runner, "_option_side_readiness_snapshot", lambda **_: _snap(False, True)
    )
    ce = runner._readiness_for_candidate_symbol("NFO:CE")
    pe = runner._readiness_for_candidate_symbol("NFO:PE")
    assert ce.required_bars == 50 and ce.history_count == 49 and not ce.history_ready
    assert pe.required_bars == 30 and pe.history_count == 30 and pe.history_ready


def test_desired_only_subscription_is_not_ready(monkeypatch):
    runner = _runner()
    mdm = SimpleNamespace(
        _token_by_symbol={"NFO:CE": 1, "NFO:PE": 2},
        _desired_tokens={1},
        _subscribed_tokens=set(),
        _confirmed_subscriptions=set(),
        _active_subscribed_symbols=set(),
        _ws=SimpleNamespace(_tokens=set()),
    )
    runner._market_data = mdm
    runner._indicator_engine = SimpleNamespace(get_history=lambda sym: [1] * 50)
    runner._current_active_contract_selection = lambda: SimpleNamespace(
        selected_ce="NFO:CE", selected_pe="NFO:PE"
    )
    runner._get_cached_quote_for_live_entry = lambda sym: {
        "ltp": 100,
        "bid": 99,
        "ask": 101,
        "depth_available": True,
        "tick_age_ms": 100,
    }
    runner._is_tradable_symbol = lambda sym: True
    runner._selected_option_has_real_depth = lambda sym: True
    runner._required_bars_for_symbol = lambda sym: 50
    snap = runner._option_side_readiness_snapshot()
    assert snap["CE"].subscription_requested is True
    assert snap["CE"].subscribed is False


def test_current_generation_fresh_tick_can_prove_subscription(monkeypatch):
    runner = _runner()
    mdm = SimpleNamespace(
        _token_by_symbol={"NFO:CE": 1, "NFO:PE": 2},
        _desired_tokens=set(),
        _subscribed_tokens=set(),
        _confirmed_subscriptions=set(),
        _active_subscribed_symbols=set(),
        _ws=SimpleNamespace(_tokens=set()),
        _symbol_subscription_generation={"NFO:CE": 7},
        _symbol_first_tick_generation={"NFO:CE": 7},
    )
    runner._market_data = mdm
    runner._indicator_engine = SimpleNamespace(get_history=lambda sym: [1] * 50)
    runner._current_active_contract_selection = lambda: SimpleNamespace(
        selected_ce="NFO:CE", selected_pe=None
    )
    runner._get_cached_quote_for_live_entry = lambda sym: {
        "ltp": 100,
        "bid": 99,
        "ask": 101,
        "depth_available": True,
        "tick_age_ms": 100,
    }
    runner._is_tradable_symbol = lambda sym: True
    runner._selected_option_has_real_depth = lambda sym: True
    runner._required_bars_for_symbol = lambda sym: 50
    assert runner._option_side_readiness_snapshot()["CE"].subscribed is True
    mdm._symbol_first_tick_generation["NFO:CE"] = 6
    assert runner._option_side_readiness_snapshot()["CE"].subscribed is False


class _Logger:
    def debug(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass

    def critical(self, *args, **kwargs):
        pass


class _OrderManager:
    def __init__(self):
        self.plans = []

    def resolve_lot_size(self, symbol):
        return 1

    def _lot_size_for_symbol(self, symbol):
        return 1

    def submit_trade_plan_result(self, plan):
        self.plans.append(plan)
        return SimpleNamespace(
            accepted=True,
            order_id="OID-1",
            broker_attempted=True,
            reason="accepted",
            details={},
        )


def _execution_runner(monkeypatch, *, ce_ok=True, pe_ok=False):
    runner = object.__new__(StrategyRunner)
    runner._logger = _Logger()
    runner._order_manager = _OrderManager()
    runner._runtime_live_orders_armed = True
    runner._order_attempt_window = deque()
    runner._max_order_attempts_per_minute = 999
    runner._signal_reject_cooldown_ts = {}
    runner._execution_reject_cooldown_ts = {}
    runner._underlying_last_signal_ts = {}
    runner._reason_last_signal_ts = {}
    runner._order_failure_cooldown_until = {}
    runner._submitted_entry_order_context = {}
    runner._signal_attempt_debounce_state = {}
    runner._session_date = "2026-07-15"
    runner._last_regime_by_symbol = {}
    runner._last_regime_inputs_by_symbol = {}
    runner._reason_signal_cooldown_seconds = 0.0
    runner._underlying_signal_cooldown_seconds = 0.0
    runner._cooldown_log_throttle_seconds = 0.0
    runner._order_failure_cooldown_seconds = 0.0
    runner._trade_candidate_selector = SimpleNamespace(_last_rejects={})
    runner._position_manager = None
    runner._orchestrator = None
    accepted_notifications = []
    rejected_notifications = []

    def notify_entry_accepted(strategy, side, setup_id=None):
        accepted_notifications.append((strategy, side, setup_id))

    def notify_entry_rejected(strategy, side, setup_id=None, reason=None):
        rejected_notifications.append((strategy, side, setup_id, reason))

    runner._strategy_manager = SimpleNamespace(
        notify_entry_accepted=notify_entry_accepted,
        notify_entry_rejected=notify_entry_rejected,
    )
    runner._accepted_strategy_notifications = accepted_notifications
    runner._rejected_strategy_notifications = rejected_notifications
    runner._active_atm_strike = 25000
    runner._active_option_symbols = {"NFO:CE", "NFO:PE"}
    runner._active_basket_all_symbols = {"NFO:CE", "NFO:PE"}
    runner._active_basket_token_by_symbol = {"NFO:CE": 1, "NFO:PE": 2}
    runner._active_contract_basket = {
        "selected_ce": "NFO:CE",
        "selected_pe": "NFO:PE",
        "token_by_symbol": {"NFO:CE": 1, "NFO:PE": 2},
    }
    runner._market_data = SimpleNamespace(
        _token_by_symbol={
            "NFO:CE": 1,
            "CE": 1,
            "NFO:PE": 2,
            "PE": 2,
            "NFO:OTHERCE": 3,
            "OTHERCE": 3,
        }
    )
    runner._resolve_execution_mode_snapshot = lambda: ExecutionModeSnapshot(
        "paper", False, True, False, False, False
    )
    runner._is_tradable_symbol = lambda symbol: True
    runner._extract_underlying = lambda symbol: "NIFTY"
    runner._reason_order_cooldown_key = lambda **kwargs: "NIFTY:CE:test"
    runner._execution_reject_cooldown_result = lambda *args, **kwargs: None
    runner._reset_execution_state = lambda *args, **kwargs: None
    runner._mark_directional_dedup_failed = lambda **kwargs: None
    runner._apply_directional_signal_dedup = lambda **kwargs: None
    runner._ensure_symbol_execution_ready_result = (
        lambda *args, **kwargs: SimpleNamespace(
            allowed=True, reason="ready", details={}
        )
    )
    runner._prepare_order_state_for_submission = lambda *args, **kwargs: (
        True,
        "ready",
        {},
    )
    runner._strategy_regime_decision = lambda *args, **kwargs: (True, "allowed")
    runner._record_trade_decision_snapshot = lambda **kwargs: setattr(
        runner, "_last_decision", kwargs
    )
    runner._record_trade = lambda *args, **kwargs: None
    runner._reject_signal_execution = (
        lambda *, symbol, trace_id, reason, details=None: SignalExecutionResult(
            False, reason, details=dict(details or {})
        )
    )
    # Exercise the real canonical basket contract rather than a partial
    # selected-only mock that omits generation/token identity.
    snap = _snap(ce_ok, pe_ok)
    runner._option_side_readiness_snapshot = lambda **kwargs: snap
    calls = {"gate": 0}
    real = StrategyRunner._readiness_for_candidate_symbol.__get__(
        runner, StrategyRunner
    )

    def wrapped(symbol, **kwargs):
        calls["gate"] += 1
        return real(symbol, **kwargs)

    runner._readiness_for_candidate_symbol = wrapped
    return runner, calls


def _signal(symbol: str) -> Signal:
    side = "CE" if symbol.upper().endswith("CE") else "PE"
    state = "CONFIRMED_BULL" if side == "CE" else "CONFIRMED_BEAR"
    return Signal(
        "BUY",
        symbol,
        1,
        1.0,
        "test",
        90.0,
        120.0,
        metadata={
            "strategy": "test",
            "strategy_name": "test",
            "strategy_key": "test",
            "strategy_role": "trigger",
            "signal_family": "directional_trigger",
            "setup_id": f"test:{side}:setup-1",
            "setup_name": "test_setup",
            "approval_path": "single_trigger_context_confirmed",
            "direction_contract": {
                "passed": True,
                "side": side,
                "underlying_direction": side,
                "underlying_state": state,
                "source": "test",
            },
            "setup_contract": {
                "passed": True,
                "strategy": "test",
                "setup_id": f"test:{side}:setup-1",
                "reasons": ["fixture"],
            },
            "confirmation_contract": {
                "passed": True,
                "trigger_consensus": False,
                "context_strategies": ["OrderFlow"],
            },
            "confirming_trigger_strategies": [],
            "context_confirmation_strategies": ["OrderFlow"],
        },
    )


@pytest.mark.parametrize("trade_symbol", ["NFO:CE"])
def test_entry_path_allows_ready_ce_candidate_and_submits_order(
    monkeypatch, trade_symbol
):
    runner, calls = _execution_runner(monkeypatch, ce_ok=True, pe_ok=False)
    result = runner._handle_entry_signal_inner(
        _signal(trade_symbol),
        "NSE:NIFTY",
        trade_symbol,
        100.0,
        datetime.now(timezone.utc),
        trace_id="t",
    )
    assert calls["gate"] == 1, (result.reason, result.details)
    assert result.accepted is True
    assert len(runner._order_manager.plans) == 1
    assert runner._order_manager.plans[0].symbol == "NFO:CE"
    provenance = runner._order_manager.plans[0].trade_provenance
    assert provenance["direction_contract"]["passed"] is True
    assert provenance["direction_contract"]["underlying_direction"] == "CE"
    assert provenance["setup_contract"]["passed"] is True
    assert provenance["confirmation_contract"]["passed"] is True
    assert runner._accepted_strategy_notifications == [
        ("test", "CE", "test:CE:setup-1")
    ]


@pytest.mark.parametrize("adjusted", [True, False])
def test_entry_plan_preserves_target_research_facts(monkeypatch, adjusted):
    runner, _ = _execution_runner(monkeypatch, ce_ok=True, pe_ok=False)
    signal = _signal("NFO:CE")
    signal = dataclasses.replace(
        signal,
        metadata={
            **signal.metadata,
            "premium_cost_target_adjusted": adjusted,
            "premium_cost_floor_original_target": 115.0,
            "premium_cost_floor_original_distance": 5.0,
            "premium_cost_adjusted_target": 120.0,
        },
    )
    result = runner._handle_entry_signal_inner(
        signal,
        "NSE:NIFTY",
        "NFO:CE",
        100.0,
        datetime(2026, 10, 1, 4, 0, tzinfo=timezone.utc),
        trace_id="research",
    )
    assert result.accepted
    plan = runner._order_manager.plans[0]
    assert plan.trade_provenance["premium_cost_target_adjusted"] is adjusted
    assert plan.trade_provenance["premium_cost_floor_original_target"] == 115.0
    assert plan.trade_provenance["premium_cost_floor_original_distance"] == 5.0
    assert plan.trade_provenance["premium_cost_adjusted_target"] == 120.0
    assert plan.trade_provenance["contract_expiry"] == plan.contract_expiry


def test_entry_remains_accepted_when_strategy_notification_fails(
    monkeypatch,
) -> None:
    runner, _ = _execution_runner(monkeypatch, ce_ok=True, pe_ok=False)

    def fail_notification(*_args):
        raise RuntimeError("notification failed")

    runner._strategy_manager.notify_entry_accepted = fail_notification

    result = runner._handle_entry_signal_inner(
        _signal("NFO:CE"),
        "NSE:NIFTY",
        "NFO:CE",
        100.0,
        datetime.now(timezone.utc),
        trace_id="t",
    )

    assert result.accepted is True
    assert len(runner._order_manager.plans) == 1


def test_entry_path_rejects_stale_pe_candidate_before_order_manager(monkeypatch):
    runner, calls = _execution_runner(monkeypatch, ce_ok=True, pe_ok=False)
    result = runner._handle_entry_signal_inner(
        _signal("NFO:PE"),
        "NSE:NIFTY",
        "NFO:PE",
        100.0,
        datetime.now(timezone.utc),
        trace_id="t",
    )
    assert calls["gate"] == 1
    assert result.accepted is False
    assert result.reason == "selected_pe_unready"
    assert result.details["candidate_blockers"] == ["quote_missing"]
    assert runner._order_manager.plans == []
    assert runner._accepted_strategy_notifications == []


def test_unreserved_structural_rejection_preserves_research_context(monkeypatch):
    runner, _ = _execution_runner(monkeypatch, ce_ok=True, pe_ok=False)
    events = []
    runner._mark_directional_dedup_failed = lambda **kwargs: events.append(
        ("rollback", kwargs)
    )
    runner._reset_execution_state = lambda symbol: events.append(("reset", symbol))
    runner._decision_research_context = lambda **kwargs: {"marker": "research"}
    signal = _signal("NFO:CE")
    signal = dataclasses.replace(
        signal,
        metadata={
            **signal.metadata,
            "direction_contract": {
                **signal.metadata["direction_contract"],
                "passed": False,
            },
        },
    )

    result = runner._handle_entry_signal_inner(
        signal,
        "NSE:NIFTY",
        "NFO:CE",
        100.0,
        datetime.now(timezone.utc),
        trace_id="characterize",
    )

    assert result.reason == "direction_contract_not_passed"
    assert result.details["research_context"]["marker"] == "research"
    assert events == [("reset", "NSE:NIFTY")]
    assert runner._order_manager.plans == []


@pytest.mark.parametrize("bracket_kind", ["vwap", "range", "distance"])
def test_reserved_structural_rejection_rolls_back_before_reset(
    monkeypatch, bracket_kind
):
    absolute_vwap = bracket_kind == "vwap"
    absolute_range = bracket_kind == "range"
    absolute = absolute_vwap or absolute_range
    runner, _ = _execution_runner(monkeypatch, ce_ok=True, pe_ok=False)
    events = []
    runner._mark_directional_dedup_failed = lambda **kwargs: events.append(
        ("rollback", kwargs)
    )
    runner._reset_execution_state = lambda symbol: events.append(("reset", symbol))
    runner._decision_research_context = lambda **kwargs: {"marker": "research"}
    candidate = SimpleNamespace(
        symbol="NFO:CE",
        entry_price=100.0,
        stop_loss=90.0,
        target=120.0,
        rr=2.0,
        net_rr=1.8,
        spread_pct=1.0,
    )
    selection_args = {}
    capacity_args = {}
    alternate = SimpleNamespace(symbol="NFO:OTHERCE")
    runner._trade_candidate_selector = SimpleNamespace(
        _last_rejects={},
        min_option_premium=25.0,
        max_option_premium=650.0,
        select_ranked_candidates=lambda **kwargs: (
            selection_args.update(kwargs) or [candidate, alternate]
        ),
    )
    runner._select_capital_eligible_candidate = lambda **kwargs: (
        capacity_args.update(kwargs) or (candidate, {})
    )
    signal = _signal("NFO:CE")
    signal = dataclasses.replace(
        signal,
        metadata={
            **signal.metadata,
            "atm_strike": 25000,
            "vwap_structural_invalidation": absolute_vwap,
            "range_option_flow_verified": absolute_range,
            "bracket_anchor_mode": "absolute_level" if absolute else "distance",
            **(
                {
                    "setup_invalidation_premium": signal.stop_loss,
                    "setup_target_premium": signal.take_profit,
                }
                if absolute_vwap
                else {}
            ),
            "candidate_snapshots": [
                {
                    "symbol": "NFO:CE",
                    "side": "CE",
                    "strike": 25000,
                    "bid": 99.0,
                    "ask": 100.0,
                    "ltp": 99.5,
                    "tick_age_ms": 10.0,
                }
            ],
            "direction_contract": {
                **signal.metadata["direction_contract"],
                "passed": False,
            },
        },
    )
    result = runner._handle_entry_signal_inner(
        signal,
        "NSE:NIFTY",
        "NFO:CE",
        100.0,
        datetime.now(timezone.utc),
        trace_id="characterize",
    )
    assert selection_args["absolute_bracket"] == (
        ("NFO:CE", 90.0, 120.0) if absolute else None
    )
    assert capacity_args["preferred_stop_is_absolute"] is absolute
    if absolute:
        assert capacity_args["ranked_candidates"] == [candidate]
    assert result.reason == "direction_contract_not_passed", result
    assert result.details["research_context"]["marker"] == "research"
    assert result.details["research_context"]["rejection_stage"] == "execution"
    assert result.details["selected_candidate"] == "NFO:CE"
    assert events == [
        ("rollback", {"underlying": "NIFTY", "option_side": "CE", "reason": "test"}),
        ("reset", "NSE:NIFTY"),
    ]
    assert runner._order_manager.plans == []


def test_entry_path_rejects_unmapped_nifty_option_before_order_manager(monkeypatch):
    runner, calls = _execution_runner(monkeypatch, ce_ok=True, pe_ok=True)
    result = runner._handle_entry_signal_inner(
        _signal("NFO:OTHERCE"),
        "NSE:NIFTY",
        "NFO:OTHERCE",
        100.0,
        datetime.now(timezone.utc),
        trace_id="t",
    )
    assert calls["gate"] == 0
    assert result.accepted is False
    assert result.reason == "selected_contract_mismatch"
    assert result.details["candidate_symbol"] == "NFO:OTHERCE"
    assert result.details["selected_ce"] == "NFO:CE"
    assert runner._order_manager.plans == []


def test_exit_path_does_not_apply_candidate_entry_gate(monkeypatch):
    runner, calls = _execution_runner(monkeypatch, ce_ok=False, pe_ok=False)
    submitted = []
    runner._underlying_last_signal_ts = {"NIFTY": 123.0}
    runner._reason_last_signal_ts = {"NIFTY:CE:test": 456.0}
    runner._order_manager.place_reduce_only_exit = (
        lambda intent: submitted.append(intent) or "EXIT-1"
    )
    signal = Signal(
        "CLOSE_LONG",
        "NFO:PE",
        1,
        1.0,
        "protective_stop",
        None,
        None,
        metadata={},
    )
    runner._handle_exit_signal(
        signal, "NFO:PE", "NFO:PE", 100.0, datetime.now(timezone.utc)
    )
    assert calls["gate"] == 0
    assert len(submitted) == 1
    assert submitted[0].symbol == "NFO:PE"
    assert runner._underlying_last_signal_ts == {"NIFTY": 123.0}
    assert runner._reason_last_signal_ts == {"NIFTY:CE:test": 456.0}


def test_readiness_snapshot_handles_none_mdm_mappings_fail_closed():
    runner = _runner()
    runner._market_data = SimpleNamespace(
        _token_by_symbol=None,
        _active_subscribed_symbols=None,
        _desired_tokens=None,
        _subscribed_tokens=None,
        _confirmed_subscriptions=None,
        _ws=SimpleNamespace(_tokens=None),
        _symbol_subscription_generation=None,
        _symbol_first_tick_generation=None,
    )
    runner._indicator_engine = SimpleNamespace(get_history=lambda sym: [1] * 50)
    runner._current_active_contract_selection = lambda: SimpleNamespace(
        selected_ce="NFO:CE", selected_pe="NFO:PE"
    )
    runner._get_cached_quote_for_live_entry = lambda sym: {
        "ltp": 100,
        "bid": 99,
        "ask": 101,
        "depth_available": True,
        "tick_age_ms": 100,
    }
    runner._is_tradable_symbol = lambda sym: True
    runner._selected_option_has_real_depth = lambda sym: True
    runner._required_bars_for_symbol = lambda sym: 50
    snap = runner._option_side_readiness_snapshot()
    assert snap["CE"].token is None
    assert snap["CE"].subscribed is False
    assert snap["CE"].executable is False
    assert "subscription_pending" in snap["CE"].blockers
    assert snap["PE"].subscribed is False


def test_entry_path_uses_one_readiness_snapshot_for_candidate_decision(monkeypatch):
    runner, calls = _execution_runner(monkeypatch, ce_ok=True, pe_ok=False)
    snapshot = _snap(True, False)
    snapshot_calls = {"count": 0}

    def snapshot_once(**kwargs):
        snapshot_calls["count"] += 1
        return snapshot

    runner._option_side_readiness_snapshot = snapshot_once
    result = runner._handle_entry_signal_inner(
        _signal("NFO:CE"),
        "NSE:NIFTY",
        "NFO:CE",
        100.0,
        datetime.now(timezone.utc),
        trace_id="t",
    )
    assert result.accepted is True
    assert calls["gate"] == 1
    assert snapshot_calls["count"] == 1
    assert len(runner._order_manager.plans) == 1


def test_live_candidate_selection_skips_unaffordable_ranked_contract() -> None:
    """A valid cheaper same-side candidate must survive the capital screen."""
    runner = object.__new__(StrategyRunner)
    runner._logger = _Logger()
    runner._order_manager = SimpleNamespace(
        _margin_factor=1.1,
        _margin_buffer=0.9,
        resolve_lot_size=lambda _symbol: 65,
    )
    runner._data_hub = SimpleNamespace(
        get_available_balance=lambda force=False: 11_381.0
    )
    runner._risk_manager = SimpleNamespace(available_balance=11_381.0)
    runner._is_symbol_execution_ready = lambda _symbol: False
    runner._ensure_symbol_execution_ready_for_order = (
        lambda _symbol, trace_id=None: True
    )
    expensive = SimpleNamespace(symbol="NFO:NIFTY2681124650CE")
    affordable = SimpleNamespace(symbol="NFO:NIFTY2681124700CE")
    snapshots = [
        {
            "symbol": expensive.symbol,
            "bid": 159.75,
            "ask": 160.00,
            "ltp": 159.90,
        },
        {
            "symbol": affordable.symbol,
            "bid": 120.80,
            "ask": 121.10,
            "ltp": 121.00,
        },
    ]

    selected, decisions = runner._select_capital_eligible_candidate(
        ranked_candidates=[expensive, affordable],
        candidate_snapshots=snapshots,
        is_live_mode=True,
        trace_id="trace-capital",
    )

    assert selected is affordable
    assert decisions[expensive.symbol]["reason"] == "minimum_lot_unaffordable"
    assert decisions[expensive.symbol]["affordable"] is False
    assert decisions[affordable.symbol]["affordable"] is True


def test_live_candidate_selection_fails_closed_when_capacity_is_unknown() -> None:
    runner = object.__new__(StrategyRunner)
    runner._logger = _Logger()
    runner._order_manager = SimpleNamespace(
        _margin_factor=1.1,
        _margin_buffer=0.9,
        resolve_lot_size=lambda _symbol: 65,
    )
    runner._data_hub = None
    runner._risk_manager = SimpleNamespace(available_balance=None)
    runner._is_symbol_execution_ready = lambda _symbol: True
    runner._ensure_symbol_execution_ready_for_order = (
        lambda _symbol, trace_id=None: True
    )
    candidate = SimpleNamespace(symbol="NFO:NIFTY2681124700CE")

    selected, decisions = runner._select_capital_eligible_candidate(
        ranked_candidates=[candidate],
        candidate_snapshots=[
            {"symbol": candidate.symbol, "bid": 120.80, "ask": 121.10}
        ],
        is_live_mode=True,
        trace_id="trace-unknown-capital",
    )

    assert selected is None
    assert decisions[candidate.symbol]["reason"] == "available_balance_unavailable"
    assert decisions[candidate.symbol]["determinate"] is False


def test_capacity_exhaustion_arms_existing_prebroker_risk_cooldown(monkeypatch) -> None:
    """An unchanged risk-impossible setup must not retry on every quote tick."""
    runner, _ = _execution_runner(monkeypatch, ce_ok=True, pe_ok=False)
    runner._resolve_execution_mode_snapshot = lambda: ExecutionModeSnapshot(
        "live", True, False, False, True, True
    )
    runner._trade_candidate_selector = SimpleNamespace(
        min_option_premium=25.0,
        max_option_premium=650.0,
        _last_rejects={},
        select_ranked_candidates=lambda **_kwargs: [SimpleNamespace(symbol="NFO:CE")],
    )
    runner._build_candidate_snapshots_sync_safe = lambda **kwargs: (
        kwargs["existing_snapshots"],
        False,
        "test_fixture",
    )
    runner._select_capital_eligible_candidate = lambda **_kwargs: (
        None,
        {
            "NFO:CE": {
                "reason": "minimum_lot_unaffordable",
                "capacity_blocker": "minimum_stop_risk",
            }
        },
    )
    signal = dataclasses.replace(
        _signal("NFO:CE"),
        metadata={
            "strategy_name": "test",
            "setup_id": "smcv2:test:CE:capacity",
            "atm_strike": 25000,
            "candidate_snapshots": [
                {
                    "symbol": "NFO:CE",
                    "side": "CE",
                    "strike": 25000,
                    "bid": 99.0,
                    "ask": 100.0,
                    "ltp": 99.5,
                    "tick_age_ms": 10.0,
                    "tradable_quote": True,
                    "is_selected_option": True,
                }
            ],
        },
    )

    result = runner._handle_entry_signal_inner(
        signal,
        "NFO:CE",
        "NFO:CE",
        100.0,
        datetime.now(timezone.utc),
        trace_id="risk-impossible",
    )

    assert result.reason == "no_affordable_execution_candidate", result.details
    research = result.details["research_context"]
    assert research["strategy"] == "test"
    assert research["setup_id"] == "smcv2:test:CE:capacity"
    assert research["decision_stage"] == "candidate_selection"
    assert not runner._order_manager.plans
    assert runner._execution_reject_cooldown_ts == {
        "NFO:CE:test:risk_capacity_unavailable": pytest.approx(time.time(), abs=2.0)
    }
    assert runner._rejected_strategy_notifications == [
        (
            "test",
            "CE",
            "smcv2:test:CE:capacity",
            "no_affordable_execution_candidate",
        )
    ]
    runner._exec_reject_runtime_not_ready_seconds = 10.0
    runner._exec_reject_invalid_lot_seconds = 300.0
    runner._exec_reject_rr_seconds = 5.0
    runner._exec_reject_margin_seconds = 30.0
    runner._exec_reject_position_seconds = 15.0
    retry = StrategyRunner._execution_reject_cooldown_result(
        runner, "NFO:CE", "test", time.time(), "risk-repeat"
    )
    assert retry is not None
    assert retry.reason == "risk_capacity_unavailable_reject_cooldown"
    assert retry.details["broker_attempted"] is False


def test_final_contract_gate_checks_canonical_basket_membership_and_token() -> None:
    runner = object.__new__(StrategyRunner)
    selected_ce = "NFO:NIFTY2681124650CE"
    selected_pe = "NFO:NIFTY2681124650PE"
    replacement = "NFO:NIFTY2681124700CE"
    runner._logger = _Logger()
    runner._compute_eval_option_whitelist = lambda *args: set()
    runner._active_contract_basket = {
        "selected_ce": selected_ce,
        "selected_pe": selected_pe,
        "option_symbols": [selected_ce, selected_pe, replacement],
        "token_by_symbol": {selected_ce: 1, selected_pe: 2, replacement: 3},
        "basket_version": "generation-7",
    }
    runner._market_data = SimpleNamespace(
        _token_by_symbol={selected_ce: 1, selected_pe: 2, replacement: 3}
    )
    snapshot = {
        "CE": OptionSideReadiness(
            "CE", selected_ce, 1, True, True, True, 50, 50, True, True, ()
        ),
        "PE": OptionSideReadiness(
            "PE", selected_pe, 2, True, True, True, 50, 50, True, True, ()
        ),
    }

    # Near-ATM candidates drawn from the same authoritative generation are
    # eligible without a replacement-bypass flag.
    assert (
        runner._candidate_contract_mismatch_details(replacement, snapshot=snapshot)
        is None
    )
    # Even an approved replacement outside the basket must fail closed.
    outside = "NFO:NIFTY2681124750CE"
    assert (
        runner._candidate_contract_mismatch_details(
            outside, snapshot=snapshot, approved_replacement_symbol=outside
        )
        is not None
    )
    # Token drift after selection is an identity failure, not a quote fallback.
    runner._market_data._token_by_symbol[replacement] = 99
    mismatch = runner._candidate_contract_mismatch_details(
        replacement, snapshot=snapshot, approved_replacement_symbol=replacement
    )
    assert mismatch is not None
    assert mismatch["reason"] == "active_basket_contract_identity_mismatch"
    assert mismatch["basket_version"] == "generation-7"
    runner._market_data._token_by_symbol[replacement] = 3
    runner._active_contract_basket["token_by_symbol"].pop(replacement)
    assert (
        runner._candidate_contract_mismatch_details(
            replacement, snapshot=snapshot, approved_replacement_symbol=replacement
        )
        is not None
    )


def test_contract_generation_guard_precedes_order_plan_dispatch() -> None:
    from pathlib import Path

    source = Path("src/nifty_scalper_bot/strategies/runner.py").read_text()
    handler = source[source.index("    def _handle_entry_signal_inner(") :]
    assert "candidate_contract_generation = (" in handler
    assert "current_generation != candidate_contract_generation" in handler
    assert 'reason="candidate_basket_generation_changed"' in handler
    assert handler.index("current_generation != candidate_contract_generation") < (
        handler.index("plan = TradePlan(")
    )


def test_live_candidate_selection_prefers_signal_contract_when_affordable() -> None:
    """Do not replace an executable affordable strategy contract just for rank."""
    runner = object.__new__(StrategyRunner)
    runner._logger = _Logger()
    runner._order_manager = SimpleNamespace(
        _margin_factor=1.1,
        _margin_buffer=0.9,
        resolve_lot_size=lambda _symbol: 65,
    )
    runner._data_hub = SimpleNamespace(
        get_available_balance=lambda force=False: 9_170.0
    )
    runner._risk_manager = SimpleNamespace(available_balance=9_170.0)
    runner._is_symbol_execution_ready = lambda _symbol: True
    runner._ensure_symbol_execution_ready_for_order = (
        lambda _symbol, trace_id=None: True
    )
    signal_contract = SimpleNamespace(symbol="NFO:NIFTY2681824300CE")
    higher_ranked_neighbor = SimpleNamespace(symbol="NFO:NIFTY2681824350CE")
    snapshots = [
        {
            "symbol": higher_ranked_neighbor.symbol,
            "bid": 49.0,
            "ask": 49.15,
            "ltp": 49.10,
        },
        {
            "symbol": signal_contract.symbol,
            "bid": 73.55,
            "ask": 73.70,
            "ltp": 73.65,
        },
    ]

    selected, decisions = runner._select_capital_eligible_candidate(
        ranked_candidates=[higher_ranked_neighbor, signal_contract],
        candidate_snapshots=snapshots,
        is_live_mode=True,
        trace_id="trace-prefer-signal",
        preferred_symbol=signal_contract.symbol,
    )

    assert selected is signal_contract
    assert decisions[signal_contract.symbol]["affordable"] is True


def test_live_candidate_falls_back_when_signal_contract_unaffordable() -> None:
    """Preserve capital-aware replacement when the original cannot fund one lot."""
    runner = object.__new__(StrategyRunner)
    runner._logger = _Logger()
    runner._order_manager = SimpleNamespace(
        _margin_factor=1.1,
        _margin_buffer=0.9,
        resolve_lot_size=lambda _symbol: 65,
    )
    runner._data_hub = SimpleNamespace(
        get_available_balance=lambda force=False: 8_500.0
    )
    runner._risk_manager = SimpleNamespace(available_balance=8_500.0)
    runner._is_symbol_execution_ready = lambda _symbol: True
    runner._ensure_symbol_execution_ready_for_order = (
        lambda _symbol, trace_id=None: True
    )
    signal_contract = SimpleNamespace(symbol="NFO:NIFTY2681824250CE")
    affordable_neighbor = SimpleNamespace(symbol="NFO:NIFTY2681824300CE")
    snapshots = [
        {
            "symbol": affordable_neighbor.symbol,
            "bid": 73.55,
            "ask": 73.70,
            "ltp": 73.65,
        },
        {
            "symbol": signal_contract.symbol,
            "bid": 141.8,
            "ask": 142.0,
            "ltp": 141.9,
        },
    ]

    selected, decisions = runner._select_capital_eligible_candidate(
        ranked_candidates=[affordable_neighbor, signal_contract],
        candidate_snapshots=snapshots,
        is_live_mode=True,
        trace_id="trace-fallback",
        preferred_symbol=signal_contract.symbol,
    )

    assert decisions[signal_contract.symbol]["affordable"] is False
    assert selected is affordable_neighbor


def test_entry_plan_preserves_context_confirmation_provenance(monkeypatch) -> None:
    runner, _ = _execution_runner(monkeypatch, ce_ok=True, pe_ok=False)
    signal = _signal("NFO:CE")
    signal.metadata.update(
        {
            "approval_path": "single_trigger_context_confirmed",
            "strategy_key": "vwap_pro",
            "strategy_role": "trigger",
            "signal_family": "directional_trigger",
            "setup_name": "continuation_pullback",
            "direction_contract": {
                "passed": True,
                "side": "CE",
                "underlying_direction": "CE",
                "underlying_state": "CONFIRMED_BULL",
                "source": "spot_futures_agree",
            },
            "setup_contract": {
                "passed": True,
                "strategy": "VWAPPro",
                "setup_id": "test:CE:setup-1",
                "reasons": ["premium_above_vwap"],
            },
            "confirmation_contract": {
                "passed": True,
                "trigger_consensus": False,
                "context_strategies": ["OrderFlow"],
            },
            "confirming_trigger_strategies": ["VWAPPro"],
            "context_confirmation_strategies": ["OrderFlow"],
            "context_confirmation_evidence": [
                {
                    "strategy": "OrderFlow",
                    "flow_confirmation_source": "temporal_ofi",
                    "ofi_1s_normalized": 0.22,
                    "depth_imbalance": 0.28,
                }
            ],
        }
    )

    result = runner._handle_entry_signal_inner(
        signal,
        "NSE:NIFTY",
        "NFO:CE",
        100.0,
        datetime.now(timezone.utc),
        trace_id="confirmation-trace",
    )

    assert result.accepted is True
    provenance = runner._order_manager.plans[0].trade_provenance
    assert provenance["approval_path"] == "single_trigger_context_confirmed"
    assert provenance["strategy_key"] == "vwap_pro"
    assert provenance["strategy_role"] == "trigger"
    assert provenance["signal_family"] == "directional_trigger"
    assert provenance["setup_name"] == "continuation_pullback"
    assert provenance["direction_contract"]["passed"] is True
    assert provenance["setup_contract"]["strategy"] == "VWAPPro"
    assert provenance["confirmation_contract"]["context_strategies"] == ["OrderFlow"]
    assert provenance["confirming_trigger_strategies"] == ["VWAPPro"]
    assert provenance["context_confirmation_strategies"] == ["OrderFlow"]
    assert provenance["context_confirmation_evidence"] == [
        {
            "strategy": "OrderFlow",
            "flow_confirmation_source": "temporal_ofi",
            "ofi_1s_normalized": 0.22,
            "depth_imbalance": 0.28,
        }
    ]


def test_latest_terminal_execution_rejection_survives_later_acceptance() -> None:
    runner = object.__new__(StrategyRunner)
    runner._logger = _Logger()

    rejected = runner._emit_signal_execution_result(
        symbol="NFO:NIFTY2681124700CE",
        trace_id="trace-rejected",
        result=SignalExecutionResult(
            False, "candidate_basket_generation_changed", details={"secret": "omit"}
        ),
        broker_attempted=False,
    )
    assert rejected is True
    latest = runner._latest_execution_rejection
    assert latest["reason"] == "candidate_basket_generation_changed"
    assert latest["broker_attempted"] is False
    assert latest["trace_id"] == "trace-rejected"
    assert "secret" not in latest

    accepted = runner._emit_signal_execution_result(
        symbol="NFO:NIFTY2681124700CE",
        trace_id="trace-accepted",
        result=SignalExecutionResult(True, "submitted", order_id="oid"),
        broker_attempted=True,
    )
    assert accepted is True
    assert runner._latest_execution_rejection == latest


@pytest.mark.parametrize("actual_viable", [True, False])
def test_runner_does_not_veto_actual_viable_bracket_for_hypothetical_floor(
    monkeypatch, actual_viable
):
    from nifty_scalper_bot.strategies import runner as runner_module

    runner, _ = _execution_runner(monkeypatch, ce_ok=True, pe_ok=False)
    monkeypatch.setattr(
        runner_module,
        "apply_cost_aware_risk_floor",
        lambda signal, **kwargs: signal.with_metadata(
            premium_cost_floor_viable=False,
            premium_cost_target_repair_viable=actual_viable,
        ),
    )
    result = runner._handle_entry_signal_inner(
        _signal("NFO:CE"),
        "NSE:NIFTY",
        "NFO:CE",
        100.0,
        datetime.now(timezone.utc),
        trace_id="actual-bracket",
    )
    assert result.accepted is actual_viable
    assert len(runner._order_manager.plans) == int(actual_viable)
    if not actual_viable:
        assert result.reason == "premium_cost_geometry_unviable"


@pytest.mark.parametrize(
    "frozen_key", ["frozen_direction_bias", "frozen_underlying_direction_bias"]
)
@pytest.mark.parametrize("signal_age", [1.0, 6.0, -1.0])
@pytest.mark.parametrize(
    ("selected", "in_basket", "distance", "selected_only", "expected"),
    [
        (True, True, 0, False, "option_token_missing"),
        (False, True, 50, True, "non_executable_candidate"),
        (False, False, 50, False, "candidate_not_in_active_basket"),
        (False, True, 150, False, "candidate_not_selected_or_near_atm"),
        (False, True, 50, False, "option_token_missing"),
    ],
)
def test_frozen_direction_preserves_candidate_policy(
    monkeypatch,
    selected,
    in_basket,
    distance,
    selected_only,
    expected,
    frozen_key,
    signal_age,
):
    runner = _runner()
    runner._logger = _Logger()
    symbol = "NFO:NIFTY2681124700CE"
    runner._active_selected_ce = symbol if selected else "NFO:OTHERCE"
    runner._active_option_symbols = {symbol} if in_basket else set()
    runner._active_atm_strike = 24700 - distance
    runner._extract_strike_from_symbol = lambda _: 24700
    runner._runtime_indicators = {
        symbol: {"underlying_direction_bias": "PE", "context_age_seconds": 1.0}
    }
    runner._runtime_data_hard_ready = True
    runner._runtime_evaluation_ready = True
    runner._runtime_readiness_reason = "ready"
    runner._resolve_execution_mode_snapshot = lambda: ExecutionModeSnapshot(
        "live", True, False, False, True, True
    )
    runner._order_manager_kill_switch_status_for_entry = lambda: (False, {})
    runner._risk_kill_switch_triggered = lambda: False
    runner._get_cached_quote_for_live_entry = lambda _: None
    runner._is_tradable_symbol = lambda _: True
    runner._required_bars_for_symbol = lambda _: 50
    runner._indicator_engine = SimpleNamespace(get_history=lambda _: [1] * 50)
    runner._is_option_symbol_tick_fresh = lambda *a, **k: True
    monkeypatch.setenv("LIVE_ENTRY_SELECTED_ONLY", "1" if selected_only else "0")
    monkeypatch.setenv("LIVE_ENTRY_MAX_NEAR_ATM_DISTANCE", "100")
    monkeypatch.setenv("SIGNAL_MAX_EXECUTION_AGE_SECONDS", "5")
    signal = SimpleNamespace(
        metadata={
            frozen_key: "CE",
            "signal_age_seconds": signal_age,
            "trigger_conditions_met": signal_age != 1.0,
        }
    )

    ready, reason, details = runner._symbol_live_entry_ready(symbol, signal=signal)

    assert not ready
    if signal_age == 1.0:
        assert reason == expected
        assert details["direction_bias"] == "CE"
        assert details["context_direction_conflict_overridden"] is True
    else:
        assert reason == "context_direction_conflict"
        assert details["direction_bias"] == "PE"


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize(
    ("corruption", "expected"),
    [
        (None, "range_vwap_final_order_cash_risk_or_contract_mismatch"),
        ("valid_final_risk", "order_submitted"),
        (
            "mismatched_final_lot",
            "range_vwap_final_order_cash_risk_or_contract_mismatch",
        ),
        ("missing_attestation", "direction_contract_incomplete"),
        ("unavailable_state", "direction_contract_incomplete"),
        ("wrong_source", "direction_contract_incomplete"),
        ("no_reversal_exemption", "direction_contract_incomplete"),
        ("wrong_side", "direction_contract_incomplete"),
        ("no_option_flow", "direction_contract_incomplete"),
        ("reversal_disabled", "direction_contract_incomplete"),
        ("not_range_strategy", "direction_contract_incomplete"),
        ("missing_direction_field", "direction_contract_incomplete"),
        ("failed_direction", "direction_contract_not_passed"),
        ("transition", "direction_contract_incomplete"),
    ],
)
def test_verified_neutral_range_manager_vote_reaches_final_cash_risk_check(
    monkeypatch,
    side,
    corruption,
    expected,
):
    from nifty_scalper_bot.core.strategy_manager import (
        StrategyEvidence,
        StrategyManager,
    )

    for name, value in {
        "EXECUTION_MODE": "LIVE",
        "ENABLE_LIVE": "true",
        "ENABLE_RANGE_VWAP_LIVE": "true",
        "PAPER__ENABLED": "false",
        "PAPER_MODE": "false",
        "SHADOW_MODE": "false",
    }.items():
        monkeypatch.setenv(name, value)
    runner, _ = _execution_runner(monkeypatch, ce_ok=True, pe_ok=True)
    runner._risk_manager = SimpleNamespace(remaining_entry_risk_budget=lambda: 1200.0)
    symbol = f"NFO:{side}"
    manager = StrategyManager.__new__(StrategyManager)
    manager._last_no_signal_decision_by_symbol = {}
    original = _signal(symbol)
    original = dataclasses.replace(
        original,
        reason="RangeVWAPReclaim",
        metadata={
            **original.metadata,
            "strategy": "RangeVWAPReclaim",
            "strategy_name": "RangeVWAPReclaim",
            "role": "trigger",
            "side": side,
            "trade_side": side,
            "contract_side": side,
            "setup_pass": True,
            "trigger_conditions_met": True,
            "is_selected_option": True,
            "candidate_selected": True,
            "quote_usable_for_order_plan": True,
            "quote_depth_valid": True,
            "tradable_quote": True,
            "spread_pct": 0.2,
            "required_data_present": True,
            "stale_data_used": False,
            "range_option_flow_verified": True,
            "range_structure": {
                "qualified": True,
                "side": side,
                "reversal_direction_source": "two_completed_futures_candles",
            },
            # Deliberately omit final repricing proof. The runner must
            # reach its independent cash-risk veto, not submit an order.
            "option_cost_risk": {
                "qualified": True,
                "model_only": True,
                "worst_stop_loss_including_costs": 700.0,
                "net_reward_risk": 1.6,
            },
        },
    )
    evidence = StrategyEvidence(
        strategy="RangeVWAPReclaim",
        side=side,
        reasons=["fixture"],
        metadata=dict(original.metadata),
    )
    approved = manager._combine_strategy_votes(
        symbol=symbol,
        signals=[(original, evidence)],
        indicators={
            "underlying_direction_state": "NEUTRAL",
            "range_neutral_context_verified": True,
            "regime": "RANGE",
            "context_fresh": True,
            "context_age_seconds": 0.1,
            "direction_context_source": "spot_futures_neutral",
            "selected_ce": "NFO:CE",
            "selected_pe": "NFO:PE",
        },
    )
    assert approved is not None
    contract = approved.metadata["direction_contract"]
    assert contract["underlying_direction"] == ""
    assert contract["range_neutral_context_verified"] is True
    if corruption == "missing_attestation":
        contract.pop("range_neutral_context_verified")
    elif corruption == "unavailable_state":
        contract["underlying_state"] = "UNAVAILABLE"
    elif corruption == "wrong_source":
        contract["source"] = "spot_futures_agree"
    elif corruption == "no_reversal_exemption":
        contract["reversal_exemption"] = False
    elif corruption == "wrong_side":
        contract["side"] = "PE" if side == "CE" else "CE"
    elif corruption == "no_option_flow":
        approved.metadata["range_option_flow_verified"] = False
    elif corruption == "reversal_disabled":
        monkeypatch.setenv("ENABLE_RANGE_VWAP_LIVE", "false")
    elif corruption == "not_range_strategy":
        approved.metadata["strategy"] = "VWAPPro"
    elif corruption == "missing_direction_field":
        contract.pop("underlying_direction")
    elif corruption == "failed_direction":
        contract["passed"] = False
    elif corruption == "transition":
        contract["underlying_state"] = "TRANSITION"
    elif corruption in {"valid_final_risk", "mismatched_final_lot"}:
        candidate = SimpleNamespace(
            symbol=symbol,
            entry_price=100.0,
            stop_loss=91.0,
            target=120.0,
            rr=2.22,
            net_rr=1.8,
            spread_pct=1.0,
        )
        runner._trade_candidate_selector = SimpleNamespace(
            _last_rejects={},
            min_option_premium=25.0,
            max_option_premium=650.0,
            select_ranked_candidates=lambda **_: [candidate],
        )
        runner._select_capital_eligible_candidate = lambda **_: (candidate, {})
        runner._order_manager.resolve_lot_size = lambda _: 65
        runner._order_manager._lot_size_for_symbol = lambda _: 65
        approved = dataclasses.replace(approved, quantity=1, stop_loss=91.0)
        approved.metadata.update(
            {
                "atm_strike": 25000,
                "bracket_anchor_mode": "absolute_level",
                "option_cost_risk": {
                    **approved.metadata["option_cost_risk"],
                    "observed_contract_lot_size": (
                        65 if corruption == "valid_final_risk" else 50
                    ),
                    "slippage_each_side_bps": 25.0,
                    "stop_price_model": 91.0,
                    "modeled_stressed_stop_fill_price": 90.5,
                    "modeled_extra_exit_spread_points": 0.2,
                    "vwap_limited_target_price_model": 120.0,
                },
                "candidate_snapshots": [
                    {
                        "symbol": symbol,
                        "side": side,
                        "strike": 25000,
                        "bid": 99.0,
                        "ask": 100.0,
                        "ltp": 99.5,
                        "tick_age_ms": 10.0,
                    }
                ],
            }
        )

    result = runner._handle_entry_signal_inner(
        approved,
        "NSE:NIFTY",
        symbol,
        100.0,
        datetime(2026, 10, 1, 4, 0, tzinfo=timezone.utc),
        trace_id="neutral-range",
    )
    assert result.reason == expected, result
    if corruption == "valid_final_risk":
        assert result.accepted
        assert len(runner._order_manager.plans) == 1
        assert (
            runner._order_manager.plans[0].trade_provenance["direction_contract"]
            == contract
        )
    else:
        assert not result.accepted
        assert runner._order_manager.plans == []


@pytest.mark.parametrize(
    ("first_age_ms", "second_age_ms", "expected"),
    [(100, 61000, True), (61000, 100, False)],
)
def test_candidate_readiness_uses_same_quote_for_price_and_age(
    monkeypatch, first_age_ms, second_age_ms, expected
):
    """A changed quote must not lend its age to a different BBO."""
    runner = _runner()
    symbol = "NFO:NIFTY26D2926000CE"
    runner._active_selected_pe = None
    runner._current_active_contract_selection = lambda: SimpleNamespace(
        selected_ce=symbol, selected_pe=None
    )
    runner._market_data = SimpleNamespace(
        _token_by_symbol={symbol: 123},
        _desired_tokens={123},
        _confirmed_subscriptions={123},
    )
    runner._indicator_engine = SimpleNamespace(get_history=lambda _: [1] * 5)
    runner._required_bars_for_symbol = lambda _: 5
    monkeypatch.setenv("REQUIRE_FULL_DEPTH_FOR_EXECUTION", "false")
    monkeypatch.setenv("SPREAD_MAX_PCT", "12.5")
    seen = []
    quotes = iter(
        [
            {"ltp": 100, "bid": 99, "ask": 101, "tick_age_ms": first_age_ms},
            {"ltp": 100, "bid": 95, "ask": 105, "tick_age_ms": second_age_ms},
        ]
    )

    def read_quote(candidate):
        seen.append(candidate)
        return next(quotes)

    runner._get_cached_quote_for_live_entry = read_quote
    ready = runner._option_side_readiness_snapshot()["CE"]
    assert ready.quote_fresh is expected
    assert ready.executable is expected
    assert seen == [symbol]


@pytest.mark.parametrize(
    "invalid",
    [
        {"tick_age_ms": 100, "tradable_quote": False},
        {"tick_age_ms": 100, "hard_readiness_eligible": False},
        {"timestamp_ms": 9999999999999, "tick_age_ms": 100},
        {"tick_age_ms": -100},
        {},
    ],
)
def test_candidate_readiness_does_not_borrow_time_or_override_negative_quote(
    monkeypatch, invalid
):
    runner = _runner()
    symbol = "NFO:NIFTY26D2926000CE"
    runner._active_selected_pe = None
    runner._current_active_contract_selection = lambda: SimpleNamespace(
        selected_ce=symbol, selected_pe=None
    )
    runner._market_data = SimpleNamespace(
        _token_by_symbol={symbol: 123},
        _desired_tokens={123},
        _confirmed_subscriptions={123},
        time_since_last_tick=lambda _: 0.1,
    )
    runner._data_hub = None
    runner._indicator_engine = SimpleNamespace(get_history=lambda _: [1] * 5)
    runner._required_bars_for_symbol = lambda _: 5
    monkeypatch.setenv("REQUIRE_FULL_DEPTH_FOR_EXECUTION", "false")
    monkeypatch.setenv("SPREAD_MAX_PCT", "12.5")
    runner._get_cached_quote_for_live_entry = lambda _: {
        "ltp": 100,
        "bid": 99,
        "ask": 101,
        **invalid,
    }
    ready = runner._option_side_readiness_snapshot()["CE"]
    assert not ready.quote_fresh
    assert not ready.executable
    assert "quote_missing" in ready.blockers
