from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from nifty_scalper_bot.core.market_regime import RegimeSnapshot
from nifty_scalper_bot.core.market_regime_manager import MarketRegimeManager
from nifty_scalper_bot.data.market_regime import MarketRegimeDetector
from nifty_scalper_bot.strategies.runner import StrategyRunner, StrategyRunnerConfig

OPTION = "NFO:NIFTY26JUN23800CE"
SPOT = "NSE:NIFTY"
FUT = "NFO:NIFTY26JUNFUT"


class QuoteHub:
    def quote_update_version(self, symbol: str) -> int:  # noqa: ARG002
        return 7


class EvalCounter:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self) -> None:
        self.calls += 1


def _runner(*, cfg: StrategyRunnerConfig | None = None) -> StrategyRunner:
    r = StrategyRunner.__new__(StrategyRunner)
    r._config = cfg or StrategyRunnerConfig()
    r._data_hub = QuoteHub()
    r._market_data = None
    r._last_tick = {}
    r._last_periodic_eval_at_by_symbol = {}
    r._last_eval_bar_key_by_symbol = {}
    r._last_eval_direction_generation_by_symbol = {}
    r._last_strategy_eval_wall_ts_by_symbol = {}
    r._last_pregate_log_at_by_symbol_reason = {}
    r._quote_update_versions = {OPTION: 7}
    r._candle_versions = {OPTION: 1, SPOT: 1, FUT: 1}
    r._last_bar_ts = {}
    r._data_phase = {OPTION: "LIVE", SPOT: "LIVE", FUT: "LIVE"}
    r._logger = logging.getLogger("same-bar-pregate-test")
    r._active_selected_ce = OPTION
    r._active_selected_pe = "NFO:NIFTY26JUN23800PE"
    r._active_option_symbols = {OPTION, r._active_selected_pe}
    r._active_basket_token_by_symbol = {OPTION: 123, r._active_selected_pe: 456}
    r._active_symbols = {OPTION, SPOT, FUT}
    r._subscribed_tokens = {123, 456}
    return r


class DirectionAwareStrategyManager:
    def __init__(self) -> None:
        self.decision = None

    def get_last_no_signal_decision(self, symbol: str):  # noqa: ANN201, ARG002
        return self.decision


def _run_eval_if_allowed(
    runner: StrategyRunner,
    evaluator: EvalCounter,
    symbol: str = OPTION,
    *,
    bar_key="bar-1",
) -> str:
    skipped, reason, details = runner._should_skip_symbol_eval(
        symbol, {"ltp": 100.0}, bar_key=bar_key
    )
    if skipped:
        return reason
    runner._mark_symbol_eval_allowed(symbol, bar_key=details.get("bar_key"))
    evaluator.evaluate()
    return reason


def test_same_bar_tick_within_5_seconds_does_not_call_strategy_again(
    monkeypatch,
) -> None:
    runner = _runner()
    evaluator = EvalCounter()
    clock = [100.0]
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.monotonic", lambda: clock[0]
    )

    assert _run_eval_if_allowed(runner, evaluator, bar_key="bar-1") == "ok"
    clock[0] = 102.0
    assert (
        _run_eval_if_allowed(runner, evaluator, bar_key="bar-1")
        == "same_bar_periodic_eval_throttled"
    )
    assert evaluator.calls == 1


def test_same_bar_tick_after_5_seconds_allows_periodic_evaluation(monkeypatch) -> None:
    runner = _runner()
    evaluator = EvalCounter()
    clock = [100.0]
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.monotonic", lambda: clock[0]
    )

    assert _run_eval_if_allowed(runner, evaluator, bar_key="bar-1") == "ok"
    clock[0] = 105.1
    assert _run_eval_if_allowed(runner, evaluator, bar_key="bar-1") == "ok"
    assert evaluator.calls == 2


def test_new_candle_allows_evaluation_immediately(monkeypatch) -> None:
    runner = _runner()
    evaluator = EvalCounter()
    clock = [100.0]
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.monotonic", lambda: clock[0]
    )

    assert _run_eval_if_allowed(runner, evaluator, bar_key="bar-1") == "ok"
    clock[0] = 101.0
    assert _run_eval_if_allowed(runner, evaluator, bar_key="bar-2") == "ok"
    assert evaluator.calls == 2


def test_context_symbols_are_not_blocked_by_option_quality_gates() -> None:
    runner = _runner()
    evaluator = EvalCounter()

    assert _run_eval_if_allowed(runner, evaluator, SPOT, bar_key="spot-bar") == "ok"
    assert _run_eval_if_allowed(runner, evaluator, FUT, bar_key="fut-bar") == "ok"
    assert evaluator.calls == 2


def test_same_bar_skip_does_not_affect_hydration_active_basket_or_subscriptions(
    monkeypatch,
) -> None:
    runner = _runner()
    evaluator = EvalCounter()
    clock = [100.0]
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.monotonic", lambda: clock[0]
    )
    assert _run_eval_if_allowed(runner, evaluator, bar_key="bar-1") == "ok"

    before_phase = dict(runner._data_phase)
    before_ce = runner._active_selected_ce
    before_pe = runner._active_selected_pe
    before_tokens = dict(runner._active_basket_token_by_symbol)
    before_subscribed = set(runner._subscribed_tokens)
    clock[0] = 102.0

    skipped, reason, _details = runner._should_skip_symbol_eval(
        OPTION, {}, bar_key="bar-1"
    )

    assert skipped is True
    assert reason == "same_bar_periodic_eval_throttled"
    assert runner._data_phase == before_phase
    assert runner._active_selected_ce == before_ce
    assert runner._active_selected_pe == before_pe
    assert runner._active_basket_token_by_symbol == before_tokens
    assert runner._subscribed_tokens == before_subscribed


def test_same_bar_skip_log_includes_bar_key_elapsed_interval_and_quote_version(
    caplog, monkeypatch
) -> None:
    runner = _runner()
    evaluator = EvalCounter()
    clock = [100.0]
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.monotonic", lambda: clock[0]
    )
    assert _run_eval_if_allowed(runner, evaluator, bar_key="bar-1") == "ok"
    clock[0] = 102.0
    skipped, reason, details = runner._should_skip_symbol_eval(
        OPTION, {}, bar_key="bar-1"
    )

    with caplog.at_level(logging.DEBUG, logger="same-bar-pregate-test"):
        runner._log_eval_pregate_skip(OPTION, reason, details)

    assert skipped is True
    record = next(
        rec
        for rec in caplog.records
        if getattr(rec, "event", "") == "RUNNER_EVAL_PREGATE_SKIPPED"
    )
    assert record.levelno == logging.DEBUG
    assert record.reason == "same_bar_periodic_eval_throttled"
    assert record.bar_key == "bar-1"
    assert record.same_bar_elapsed_s == 2.0
    assert record.same_bar_interval_s == 5.0
    assert record.quote_update_version == 7


def test_runtime_same_bar_interval_has_three_second_lower_bound(monkeypatch) -> None:
    runner = _runner(cfg=StrategyRunnerConfig(same_bar_periodic_eval_seconds=1.0))
    evaluator = EvalCounter()
    clock = [100.0]
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.monotonic", lambda: clock[0]
    )

    assert _run_eval_if_allowed(runner, evaluator, bar_key="bar-1") == "ok"
    clock[0] = 102.5
    assert (
        _run_eval_if_allowed(runner, evaluator, bar_key="bar-1")
        == "same_bar_periodic_eval_throttled"
    )
    clock[0] = 103.1
    assert _run_eval_if_allowed(runner, evaluator, bar_key="bar-1") == "ok"
    assert evaluator.calls == 2


def test_new_direction_generation_retries_context_rejection_within_same_bar(
    monkeypatch, caplog
) -> None:
    runner = _runner()
    manager = DirectionAwareStrategyManager()
    runner._strategy_manager = manager
    evaluator = EvalCounter()
    mono_clock = [100.0]
    wall_clock = [1_000.0]
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.monotonic", lambda: mono_clock[0]
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.time", lambda: wall_clock[0]
    )
    caplog.set_level(logging.INFO, logger="same-bar-pregate-test")

    assert _run_eval_if_allowed(runner, evaluator, bar_key="bar-1") == "ok"
    manager.decision = SimpleNamespace(
        final_block_reason="underlying_direction_conflict",
        reason="underlying_direction_conflict",
        created_ts=1_000.1,
    )
    runner._candle_versions[SPOT] = 2
    mono_clock[0] = 101.0
    wall_clock[0] = 1_001.0

    assert _run_eval_if_allowed(runner, evaluator, bar_key="bar-1") == "ok"
    assert evaluator.calls == 2
    assert any(
        getattr(record, "event", "") == "RUNNER_CONTEXT_GENERATION_REEVALUATION"
        for record in caplog.records
    )


def test_new_direction_generation_does_not_retry_non_context_rejection(
    monkeypatch,
) -> None:
    runner = _runner()
    manager = DirectionAwareStrategyManager()
    runner._strategy_manager = manager
    evaluator = EvalCounter()
    mono_clock = [100.0]
    wall_clock = [1_000.0]
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.monotonic", lambda: mono_clock[0]
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.time", lambda: wall_clock[0]
    )

    assert _run_eval_if_allowed(runner, evaluator, bar_key="bar-1") == "ok"
    manager.decision = SimpleNamespace(
        final_block_reason="single_trigger_context_score_below_min",
        reason="single_trigger_context_score_below_min",
        created_ts=1_000.1,
    )
    runner._candle_versions[SPOT] = 2
    mono_clock[0] = 101.0
    wall_clock[0] = 1_001.0

    assert (
        _run_eval_if_allowed(runner, evaluator, bar_key="bar-1")
        == "same_bar_periodic_eval_throttled"
    )
    assert evaluator.calls == 1


def test_stale_context_rejection_cannot_bypass_same_bar_throttle(monkeypatch) -> None:
    runner = _runner()
    manager = DirectionAwareStrategyManager()
    runner._strategy_manager = manager
    evaluator = EvalCounter()
    mono_clock = [100.0]
    wall_clock = [1_000.0]
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.monotonic", lambda: mono_clock[0]
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.time", lambda: wall_clock[0]
    )

    manager.decision = SimpleNamespace(
        final_block_reason="underlying_direction_unresolved",
        reason="underlying_direction_unresolved",
        created_ts=999.0,
    )
    assert _run_eval_if_allowed(runner, evaluator, bar_key="bar-1") == "ok"
    runner._candle_versions[SPOT] = 2
    mono_clock[0] = 101.0
    wall_clock[0] = 1_001.0

    assert (
        _run_eval_if_allowed(runner, evaluator, bar_key="bar-1")
        == "same_bar_periodic_eval_throttled"
    )
    assert evaluator.calls == 1


@pytest.mark.parametrize(
    ("reason", "blocked_at", "advance", "retry"),
    [
        ("regime_volume_alignment_pending", "regime_gate", True, True),
        ("regime_volume_alignment_pending", "regime_gate", False, False),
        ("regime_volume_alignment_refresh_overdue", "regime_gate", True, True),
        ("regime_volume_alignment_refresh_overdue", "regime_gate", False, False),
        ("regime_volume_alignment_refresh_overdue", "context_contract", True, False),
        ("regime_unknown", "regime_gate", True, False),
        ("regime_low_activity", "regime_gate", True, False),
        ("regime_transition_unconfirmed", "regime_gate", True, False),
        ("regime_volume_alignment_pending", "context_contract", True, False),
    ],
)
def test_selected_same_bar_retries_only_recoverable_regime_pairing(
    monkeypatch, reason, blocked_at, advance, retry
) -> None:
    runner = _runner()
    manager = DirectionAwareStrategyManager()
    runner._strategy_manager = manager
    runner._required_bars_for_symbol = lambda _: 5
    runner._last_same_bar_eval_ts_by_symbol = {OPTION: 1000.0}
    runner._last_eval_price_by_symbol = {OPTION: 100.0}
    runner._last_same_bar_eval_block_reason_by_symbol = {}
    runner._last_same_bar_eval_block_detail_by_symbol = {}
    monkeypatch.setenv("RUNNER_ENABLE_INTRABAR_STRATEGY_EVAL", "true")
    monkeypatch.setenv("RUNNER_INTRABAR_EVAL_SELECTED_SECONDS", "10")
    wall_clock = [1000.0]
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.time", lambda: wall_clock[0]
    )
    runner._mark_symbol_eval_allowed(OPTION, bar_key="bar-1")
    wall_clock[0] = 1001.0
    manager.decision = SimpleNamespace(
        final_block_reason="regime_gate_block",
        blocked_at=blocked_at,
        reason=reason,
        created_ts=1000.1,
    )
    if advance:
        runner._candle_versions[FUT] += 1
    kwargs = dict(symbol=OPTION, price=100.0, tick={}, candle_count=50, now_ts=1001.0)
    assert runner._same_bar_eval_reason(**kwargs) == (
        "same_bar_context_generation_eval" if retry else None
    )
    skipped, _, _ = runner._should_skip_symbol_eval(OPTION, {}, bar_key="bar-1")
    assert skipped is not retry
    if retry:
        runner._mark_symbol_eval_allowed(OPTION, bar_key="bar-1")
        assert runner._same_bar_eval_reason(**kwargs) is None


@pytest.mark.parametrize(
    "prior_reason",
    [
        "regime_transition_unconfirmed",
        "regime_low_activity",
        "regime_volume_alignment_refresh_overdue",
    ],
)
def test_selected_option_retries_after_regime_confirms_without_new_candle(
    monkeypatch,
    prior_reason: str,
) -> None:
    runner = _runner()
    manager = DirectionAwareStrategyManager()
    regime = MarketRegimeManager(MarketRegimeDetector(), transition_confirmations=2)
    regime._indicator_settings["require_completed_evidence"] = True
    manager._regime_manager = regime
    runner._strategy_manager = manager
    runner._required_bars_for_symbol = lambda _: 5
    runner._last_same_bar_eval_ts_by_symbol = {OPTION: 1000.0}
    runner._last_eval_price_by_symbol = {OPTION: 100.0}
    runner._last_same_bar_eval_block_reason_by_symbol = {}
    runner._last_same_bar_eval_block_detail_by_symbol = {}
    monkeypatch.setenv("RUNNER_ENABLE_INTRABAR_STRATEGY_EVAL", "true")
    wall_clock = [1000.0]
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.time", lambda: wall_clock[0]
    )

    def snapshot(name: str, bar: float, observed: float) -> RegimeSnapshot:
        return RegimeSnapshot(
            symbol=regime._indicator_symbol,
            regime=name,
            confidence=0.9,
            reason="test",
            updated_at=observed,
            adjustments={"completed_bar_timestamp": bar},
        )

    if prior_reason == "regime_low_activity":
        regime.ingest_snapshot(snapshot("low_activity", 780.0, 998.0))
        runner._mark_symbol_eval_allowed(OPTION, bar_key="bar-1")
    regime.ingest_snapshot(snapshot("range", 840.0, 999.0))
    if prior_reason != "regime_low_activity":
        runner._mark_symbol_eval_allowed(OPTION, bar_key="bar-1")
    manager.decision = SimpleNamespace(
        blocked_at="regime_gate",
        final_block_reason="regime_gate_block",
        reason=prior_reason,
        created_ts=1000.1,
    )
    wall_clock[0] = 1001.0
    kwargs = dict(symbol=OPTION, price=100.0, tick={}, candle_count=50, now_ts=1001.0)
    assert runner._same_bar_eval_reason(**kwargs) is None

    regime.ingest_snapshot(snapshot("range", 900.0, 1001.0))
    assert regime.get_current_regime() == "range"
    assert runner._same_bar_eval_reason(**kwargs) == "same_bar_context_generation_eval"
    assert not runner._should_skip_symbol_eval(OPTION, {}, bar_key="bar-1")[0]
    assert runner._candle_versions == {OPTION: 1, SPOT: 1, FUT: 1}

    runner._mark_symbol_eval_allowed(OPTION, bar_key="bar-1")
    assert runner._same_bar_eval_reason(**kwargs) is None
    regime.ingest_snapshot(snapshot("unknown", 960.0, 1021.0))
    assert runner._same_bar_eval_reason(**kwargs) is None


@pytest.mark.parametrize(
    "prior_reason",
    ["regime_volume_alignment_pending", "regime_volume_alignment_refresh_overdue"],
)
def test_pairing_hold_does_not_retry_when_only_confirmation_disappears(
    monkeypatch,
    prior_reason,
) -> None:
    runner = _runner()
    manager = DirectionAwareStrategyManager()
    marker = [("regime_confirmation", 840, "range")]
    manager._regime_manager = SimpleNamespace(
        get_directional_evaluation_generation=lambda: marker[0] if marker else None,
    )
    runner._strategy_manager = manager
    wall_clock = [1000.0]
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.time", lambda: wall_clock[0]
    )
    runner._mark_symbol_eval_allowed(OPTION, bar_key="bar-1")
    manager.decision = SimpleNamespace(
        blocked_at="regime_gate",
        final_block_reason="regime_gate_block",
        reason=prior_reason,
        created_ts=1000.1,
    )
    wall_clock[0] = 1001.0
    marker.clear()
    assert not runner._direction_context_retry_due(OPTION)[
        "direction_context_retry_due"
    ]
    runner._candle_versions[FUT] += 1
    assert runner._direction_context_retry_due(OPTION)["direction_context_retry_due"]


@pytest.mark.parametrize(
    "previous_reason",
    [
        "regime_unknown",
        "regime_transition_unconfirmed",
        "regime_volume_alignment_pending",
        "regime_context_safety_revalidation_failed",
    ],
)
def test_selected_option_retries_on_guarded_pending_raw_trend_before_confirmation(
    monkeypatch, previous_reason
):
    # Only the existing opt-in pilot is in scope. The new bar is already in
    # the runner; the asynchronous classifier publication is the sole change.
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("ALLOW_REAL_BROKER", "true")
    monkeypatch.setenv("ENABLE_GUARDED_VWAP_LIVE", "true")
    monkeypatch.setenv("REGIME_CONTEXT_ONLY_LIVE", "false")
    for flag in (
        "PAPER__ENABLED",
        "PAPER_MODE",
        "SHADOW_MODE",
        "BROKER_SIMULATION",
        "REPLAY_ISOLATED_PROCESS",
    ):
        monkeypatch.setenv(flag, "false")
    monkeypatch.setenv("RUNNER_ENABLE_INTRABAR_STRATEGY_EVAL", "true")
    now = [1_800_000_125.0]
    monkeypatch.setattr("nifty_scalper_bot.strategies.runner.time.time", lambda: now[0])
    runner = _runner()
    strategy_manager = DirectionAwareStrategyManager()
    quote = {"symbol": SPOT, "ltp": 25000.0, "timestamp_ms": now[0] * 1000}
    regime = MarketRegimeManager(
        MarketRegimeDetector(),
        datahub=SimpleNamespace(get_quote=lambda _s, **_kw: quote),
        regime_settings={"symbol": SPOT, "require_completed_evidence": True},
        transition_confirmations=2,
    )
    strategy_manager._regime_manager = regime
    runner._strategy_manager = strategy_manager
    runner._required_bars_for_symbol = lambda _: 5
    runner._last_same_bar_eval_ts_by_symbol = {OPTION: now[0]}
    runner._last_eval_price_by_symbol = {OPTION: 100.0}
    runner._last_same_bar_eval_block_reason_by_symbol = {}
    runner._last_same_bar_eval_block_detail_by_symbol = {}

    def snapshot(name, bar, confidence=0.8):
        return RegimeSnapshot(
            SPOT,
            name,
            confidence,
            "futures_vwap_structure",
            bar + 60,
            {
                "completed_bar_timestamp": bar,
                "completed_reference_price": 25000.0,
                "intrabar_event_move_points": 35.0,
                "structural_selection_policy": "futures_led",
                "futures_structure_side": "CE" if name == "trend" else None,
                "volatility_risk_confidence": 0.0,
            },
        )

    bar = now[0] - 65
    regime.ingest_snapshot(snapshot("range", bar - 120))
    regime.ingest_snapshot(snapshot("range", bar - 60))
    runner._mark_symbol_eval_allowed(OPTION, bar_key="bar-1")
    strategy_manager.decision = SimpleNamespace(
        blocked_at="regime_gate",
        final_block_reason="regime_gate_block",
        reason=previous_reason,
        created_ts=now[0] + 0.1,
    )
    now[0] += 1
    regime.ingest_snapshot(snapshot("trend", bar))
    assert regime.get_current_regime() == "range"
    assert not regime.can_trade()
    assert regime.evaluate_trade(
        context={"symbol": OPTION, "vwap_retest_probe": True}
    ).allowed
    kwargs = dict(symbol=OPTION, price=100.0, tick={}, candle_count=50, now_ts=now[0])
    assert runner._same_bar_eval_reason(**kwargs) == "same_bar_context_generation_eval"
    assert not runner._should_skip_symbol_eval(OPTION, {}, bar_key="bar-1")[0]
    assert runner._candle_versions == {OPTION: 1, SPOT: 1, FUT: 1}
    runner._mark_symbol_eval_allowed(OPTION, bar_key="bar-1")
    assert runner._same_bar_eval_reason(**kwargs) is None
    monkeypatch.setenv("ENABLE_GUARDED_VWAP_LIVE", "false")
    assert not regime.evaluate_trade(
        context={"symbol": OPTION, "vwap_retest_probe": True}
    ).allowed
    assert not runner._direction_context_retry_due(OPTION)[
        "direction_context_retry_due"
    ]


@pytest.mark.parametrize(
    "change, expected",
    [
        ("fresh", True),
        ("stale", False),
        ("no_depth", False),
        ("crossed", False),
        ("old_decision", False),
        ("flow", False),
        ("not_selected", False),
        ("operator_interval", False),
        ("fallback", True),
        ("flow_wait", False),
        ("flow_due", True),
        ("flow_nan", False),
        ("ltp_only", False),
    ],
)
def test_selected_book_retry(monkeypatch, change, expected):
    runner = _runner()
    manager = DirectionAwareStrategyManager()
    runner._strategy_manager = manager
    clock = [100.0]
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.monotonic", lambda: clock[0]
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.time.time", lambda: clock[0] + 900
    )
    monkeypatch.setenv("RUNNER_ENABLE_INTRABAR_STRATEGY_EVAL", "true")
    monkeypatch.setenv(
        "RUNNER_EVAL_MIN_INTERVAL_MS", "4000" if change == "operator_interval" else "0"
    )
    runner._mark_symbol_eval_allowed(OPTION, bar_key="bar")
    manager.decision = SimpleNamespace(
        symbol=OPTION,
        category="strategy_no_trigger",
        blocked_at="strategy_structural_contract",
        trigger_vote_count=1 if change == "flow" else 0,
        created_ts=999.0 if change == "old_decision" else 1000.1,
        strategy_reasons={
            "VWAPPro": "vwap_context_native_executable_price_unconfirmed"
        },
    )
    if change in {"not_selected", "fallback"}:
        runner._active_selected_ce = None
        runner._independent_premium_fallback_eligible = lambda s: (
            s == OPTION and change == "fallback"
        )
    if change.startswith("flow_"):
        manager.decision.category = "strategy_confirmation_missing"
        manager.decision.trigger_vote_count = 1
        manager.decision.blocked_at = "context_contract"
        manager.decision.flow_recheck_at = {
            "flow_wait": 104.0,
            "flow_due": 103.0,
            "flow_nan": float("nan"),
        }[change]
    book = {
        "bid": 102.65,
        "ask": 102.60 if change == "crossed" else 102.70,
        "tradable_quote": True,
        "source_timestamp_valid": True,
        "depth_available": change != "no_depth",
        "last_tick_ts_ms": 999000 if change == "stale" else 1003000,
    }
    runner._last_tick[OPTION] = book
    tick = {"ltp": 102.65} if change == "ltp_only" else book
    clock[0] = 102.9
    assert runner._should_skip_symbol_eval(OPTION, tick, bar_key="bar")[0]
    clock[0] = 103.1
    skip, _, details = runner._should_skip_symbol_eval(OPTION, tick, bar_key="bar")
    assert (not skip) is expected
    key = "flow_retry" if change.startswith("flow_") else "vwap_price_retry"
    assert (key in details) is expected
    if not skip:
        runner._mark_symbol_eval_allowed(OPTION, bar_key="bar")
        assert runner._should_skip_symbol_eval(OPTION, tick, bar_key="bar")[0]
