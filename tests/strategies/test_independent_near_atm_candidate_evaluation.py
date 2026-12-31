from __future__ import annotations

import dataclasses
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from tests.strategies.test_candidate_risk_affordability import _Logger, _order_manager
from tests.strategies.test_candidate_specific_option_readiness import (
    OptionSideReadiness,
    _execution_runner,
    _signal,
)
from tests.strategies.test_runner_symbol_role_gate import _independent_fallback_runner

from nifty_scalper_bot.strategies.runner import (
    EntryEvaluationRoute,
    ExecutionModeSnapshot,
    StrategyRunner,
)
from nifty_scalper_bot.strategies.signal_generator import Signal
from nifty_scalper_bot.strategies.trade_selector import TradeCandidateSelector


def _selector_runner(
    *, ready: dict[str, bool] | None = None, balance: float = 30_000.0
) -> StrategyRunner:
    runner = object.__new__(StrategyRunner)
    runner._logger = _Logger()
    runner._order_manager = _order_manager(balance=balance)
    runner._order_manager._risk_manager.settings.per_trade_risk_pct = 5.0
    runner._order_manager._risk_manager._switches.max_day_loss = balance * 0.05
    runner._data_hub = SimpleNamespace(
        get_available_balance=lambda force=False: balance
    )
    runner._risk_manager = SimpleNamespace(available_balance=balance)
    runner._capital_block_counter = 0
    ready_map = ready or {}
    runner._is_symbol_execution_ready = lambda symbol: ready_map.get(symbol, True)
    runner._ensure_symbol_execution_ready_for_order = (
        lambda symbol, trace_id=None: ready_map.get(symbol, True)
    )
    return runner


@pytest.mark.parametrize("cash_fallback", [False, True])
@pytest.mark.parametrize(
    "atm_defect",
    ["stale_quote", "wide_spread", "unaffordable"],
)
def test_atm_defect_does_not_block_independently_valid_near_atm(
    monkeypatch, cash_fallback, atm_defect
) -> None:
    bot, _manager, _risk, orders, selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch, cash_fallback=cash_fallback)
    )
    if atm_defect == "stale_quote":
        quotes[selected]["tick_age_ms"] = 100_000
    elif atm_defect == "wide_spread":
        quotes[selected].update(bid=20.0, ask=80.0)
    else:
        quotes[selected].update(ltp=220.0, bid=219.9, ask=220.1)
        if cash_fallback:
            snapshot = bot._runtime_capacity_snapshot
            bot._runtime_capacity_snapshot = (
                snapshot[0],
                snapshot[1],
                snapshot[2],
                {
                    **snapshot[3],
                    selected: {
                        **snapshot[3][selected],
                        "cash_affordable": False,
                        "affordable": False,
                    },
                },
            )
        else:
            # Keep the ITM alternative independently valid while ATM cash
            # cannot fund one lot at the executable ask.
            orders.resolve_lot_size = lambda _symbol: 65
            bot._order_manager = orders
            bot._runtime_capacity_snapshot = (
                time.monotonic(),
                (selected, bot._active_selected_pe),
                dict(bot._active_basket_token_by_symbol),
                {
                    selected: {
                        "determinate": True,
                        "cash_affordable": False,
                        "affordable": False,
                    },
                    candidate: {
                        "determinate": True,
                        "cash_affordable": True,
                        "affordable": True,
                    },
                },
            )

    assert bot._independent_premium_fallback_eligible(candidate) is True
    assert (
        bot._entry_evaluation_route(candidate) == EntryEvaluationRoute.OPTION_CANDIDATE
    )
    assert (
        bot._entry_evaluation_route(selected) == EntryEvaluationRoute.OPTION_CANDIDATE
    )


@pytest.mark.parametrize("cash_fallback", [False, True])
@pytest.mark.parametrize(
    "candidate_defect",
    ["stale_quote", "wide_spread", "below_floor", "stale_bar"],
)
def test_invalid_near_atm_is_rejected_even_when_atm_is_impaired(
    monkeypatch, cash_fallback, candidate_defect
) -> None:
    bot, _manager, _risk, _orders, selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch, cash_fallback=cash_fallback)
    )
    quotes[selected]["tick_age_ms"] = 100_000
    if candidate_defect == "stale_quote":
        quotes[candidate]["tick_age_ms"] = 100_000
    elif candidate_defect == "wide_spread":
        quotes[candidate].update(bid=40.0, ask=80.0)
    elif candidate_defect == "below_floor":
        quotes[candidate]["ltp"] = 20.0
        quotes[candidate].update(bid=19.9, ask=20.1)
    else:
        bot._last_bar_ts[candidate] = datetime.fromtimestamp(
            1_700_000_000, tz=timezone.utc
        )

    assert bot._independent_premium_fallback_eligible(candidate) is False
    assert bot._entry_evaluation_route(candidate) == EntryEvaluationRoute.CONTEXT_ONLY


def test_selector_evaluates_near_atm_universe_before_final_choice(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("PAPER_MODE", "false")
    monkeypatch.setenv("PAPER__ENABLED", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.trade_selector.expiry_theta_block",
        lambda: (False, "ok"),
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.trade_selector.midday_pause_block",
        lambda: (False, "ok"),
    )
    preferred = "NFO:NIFTY26JUN24000CE"
    alternative = "NFO:NIFTY26JUN23950CE"
    snapshots = [
        {
            "symbol": preferred,
            "side": "CE",
            "strike": 24000,
            "bid": 139.9,
            "ask": 140.1,
            "ltp": 140.0,
            "tick_age_ms": 100_000,
            "real_ticks_last_60s": 5,
            "atr_option": 2.0,
        },
        {
            "symbol": alternative,
            "side": "CE",
            "strike": 23950,
            "bid": 54.85,
            "ask": 55.05,
            "ltp": 55.0,
            "tick_age_ms": 100,
            "real_ticks_last_60s": 5,
            "atr_option": 2.0,
        },
    ]
    selector = TradeCandidateSelector(
        min_option_premium=40.0,
        max_option_premium=650.0,
        max_tick_age_s=2.5,
        max_option_spread_pct=1.0,
        require_real_ticks_last_60s=2,
        lot_size_resolver=lambda _symbol: 65,
    )
    ranked = selector.select_ranked_candidates(
        direction_bias="CE",
        atm_strike=24000,
        snapshots=snapshots,
        gross_rr=2.0,
    )
    ranked_symbols = [item.symbol for item in ranked]
    assert preferred not in ranked_symbols
    assert alternative in ranked_symbols

    runner = _selector_runner()
    runner._active_option_symbols = {preferred, alternative}
    selected, decisions = runner._select_capital_eligible_candidate(
        ranked_candidates=ranked,
        candidate_snapshots=snapshots,
        is_live_mode=True,
        trace_id="stale-atm-valid-near-atm",
        preferred_symbol=preferred,
        preferred_entry_price=140.0,
        preferred_stop_loss=128.0,
    )
    assert selected is not None
    assert selected.symbol == alternative
    assert alternative in decisions
    assert decisions[alternative]["affordable"] is True


def test_selector_selects_affordable_near_atm_when_atm_is_unaffordable() -> None:
    preferred = SimpleNamespace(
        symbol="NFO:NIFTY26JUN24000CE", entry_price=220.0, stop_loss=210.0
    )
    alternative = SimpleNamespace(
        symbol="NFO:NIFTY26JUN23950CE", entry_price=55.0, stop_loss=50.0
    )
    runner = _selector_runner(balance=12_000.0)
    runner._active_option_symbols = {preferred.symbol, alternative.symbol}
    selected, decisions = runner._select_capital_eligible_candidate(
        ranked_candidates=[preferred, alternative],
        candidate_snapshots=[
            {"symbol": preferred.symbol, "bid": 219.9, "ask": 220.0},
            {"symbol": alternative.symbol, "bid": 54.9, "ask": 55.0},
        ],
        is_live_mode=True,
        trace_id="unaffordable-atm-valid-near-atm",
        preferred_symbol=preferred.symbol,
        preferred_entry_price=220.0,
        preferred_stop_loss=210.0,
    )
    assert selected is alternative
    assert decisions[preferred.symbol]["affordable"] is False
    assert decisions[alternative.symbol]["affordable"] is True
    assert decisions[preferred.symbol]["capacity_blocker"] in {"cash", "risk"}


def test_selector_skips_unready_atm_and_keeps_ready_near_atm() -> None:
    preferred = SimpleNamespace(
        symbol="NFO:NIFTY26JUN24000CE", entry_price=80.0, stop_loss=74.0
    )
    alternative = SimpleNamespace(
        symbol="NFO:NIFTY26JUN23950CE", entry_price=55.0, stop_loss=50.0
    )
    runner = _selector_runner(ready={preferred.symbol: False, alternative.symbol: True})
    runner._active_option_symbols = {preferred.symbol, alternative.symbol}
    selected, decisions = runner._select_capital_eligible_candidate(
        ranked_candidates=[preferred, alternative],
        candidate_snapshots=[
            {"symbol": preferred.symbol, "bid": 79.9, "ask": 80.0},
            {"symbol": alternative.symbol, "bid": 54.9, "ask": 55.0},
        ],
        is_live_mode=True,
        trace_id="unready-atm-valid-near-atm",
        preferred_symbol=preferred.symbol,
        preferred_entry_price=80.0,
        preferred_stop_loss=74.0,
    )
    assert selected is alternative
    assert decisions[preferred.symbol]["reason"] == "execution_not_ready"
    assert decisions[alternative.symbol]["affordable"] is True


def _make_atm_binding_eligible(bot, selected, quotes, *, cash_fallback: bool) -> None:
    quotes[selected].update(ltp=100.0, bid=99.9, ask=100.1, tick_age_ms=100)
    bot._last_bar_ts[selected] = datetime.now(timezone.utc)
    bot._history_ready_by_symbol[selected] = True
    if cash_fallback:
        snapshot = bot._runtime_capacity_snapshot
        bot._runtime_capacity_snapshot = (
            snapshot[0],
            snapshot[1],
            snapshot[2],
            {
                **snapshot[3],
                selected: {
                    **snapshot[3][selected],
                    "determinate": True,
                    "cash_affordable": True,
                    "affordable": True,
                },
            },
        )


@pytest.mark.parametrize("cash_fallback", [False, True])
def test_eligible_atm_keeps_default_live_from_ranking_alternatives(
    monkeypatch, cash_fallback
) -> None:
    bot, _manager, _risk, _orders, selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch, cash_fallback=cash_fallback)
    )
    monkeypatch.delenv("LIVE_NEAR_ATM_UNIVERSE_RANKING_ENABLED", raising=False)
    _make_atm_binding_eligible(bot, selected, quotes, cash_fallback=cash_fallback)

    assert bot._selected_atm_binding_eligible(selected) is True
    assert bot._independent_premium_fallback_eligible(candidate) is False
    assert bot._entry_evaluation_route(candidate) == EntryEvaluationRoute.CONTEXT_ONLY
    assert (
        bot._entry_evaluation_route(selected) == EntryEvaluationRoute.OPTION_CANDIDATE
    )


@pytest.mark.parametrize("cash_fallback", [False, True])
def test_universe_ranking_while_atm_eligible_is_opt_in_default_off(
    monkeypatch, cash_fallback
) -> None:
    bot, _manager, _risk, _orders, selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch, cash_fallback=cash_fallback)
    )
    _make_atm_binding_eligible(bot, selected, quotes, cash_fallback=cash_fallback)
    monkeypatch.setenv("LIVE_NEAR_ATM_UNIVERSE_RANKING_ENABLED", "true")

    assert bot._independent_premium_fallback_eligible(candidate) is True
    assert (
        bot._entry_evaluation_route(candidate) == EntryEvaluationRoute.OPTION_CANDIDATE
    )


def test_selector_keeps_eligible_atm_and_does_not_rank_alternatives() -> None:
    preferred = SimpleNamespace(
        symbol="NFO:NIFTY26JUN24000CE", entry_price=80.0, stop_loss=74.0
    )
    alternative = SimpleNamespace(
        symbol="NFO:NIFTY26JUN23950CE", entry_price=55.0, stop_loss=50.0
    )
    runner = _selector_runner()
    runner._active_option_symbols = {preferred.symbol, alternative.symbol}
    runner._selected_atm_binding_eligible = lambda symbol: symbol == preferred.symbol
    selected, decisions = runner._select_capital_eligible_candidate(
        ranked_candidates=[alternative, preferred],
        candidate_snapshots=[
            {"symbol": preferred.symbol, "bid": 79.9, "ask": 80.0},
            {"symbol": alternative.symbol, "bid": 54.9, "ask": 55.0},
        ],
        is_live_mode=True,
        trace_id="eligible-atm-keeps-atm",
        preferred_symbol=preferred.symbol,
        preferred_entry_price=80.0,
        preferred_stop_loss=74.0,
    )
    assert selected is preferred
    assert preferred.symbol in decisions
    assert alternative.symbol not in decisions


def test_lone_near_atm_snapshot_is_not_rejected_for_not_being_selected() -> None:
    from pathlib import Path

    source = Path("src/nifty_scalper_bot/strategies/runner.py").read_text(
        encoding="utf-8"
    )
    marker = "EXECUTION_SINGLE_CANDIDATE_SCREEN"
    block_start = source.index(marker)
    block_end = source.index("ranked_candidates =", block_start)
    block = source[block_start:block_end]
    assert "lone_near_atm" in block
    assert "(is_selected or lone_near_atm)" in block
    assert "is_selected\n                        and is_fresh" not in block


def test_final_selected_contract_guard_and_bracket_binding_are_preserved() -> None:
    import ast
    from pathlib import Path

    source = Path("src/nifty_scalper_bot/strategies/runner.py").read_text(
        encoding="utf-8"
    )
    handler = source[source.index("    def _handle_entry_signal_inner(") :]
    function = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef)
        and node.name == "_handle_entry_signal_inner"
    )
    guard = next(
        node
        for node in ast.walk(function)
        if isinstance(node, ast.If)
        and ast.unparse(node.test)
        == (
            "contract_bound_bracket or contract_bound_flow_proof "
            "or contract_bound_guarded_retest"
        )
    )
    # All three contract-specific proofs must retain the originating strike.
    assert len(guard.body) == 1
    assert ast.unparse(guard.body[0]) == (
        "ranked_candidates = [item for item in ranked_candidates "
        "if normalize_symbol(item.symbol) == normalize_symbol(signal.symbol)]"
    )
    guard_source = ast.get_source_segment(source, guard)
    assert guard_source is not None
    assert "Never transfer to another strike." in guard_source
    bracket_filter = handler.index(guard_source)
    capital_select = handler.index("self._select_capital_eligible_candidate(")
    final_guard = handler.index("self._candidate_contract_mismatch_details(")
    assert bracket_filter < capital_select < final_guard
    assert 'reason="selected_contract_mismatch"' in handler
    assert (
        'metadata["_runner_approved_replacement_symbol"] = selected_symbol' in handler
    )


def _live_selection_runner(
    monkeypatch, *, selected: str, alternative: str, alternative_ready: bool = True
):
    runner, _calls = _execution_runner(monkeypatch, ce_ok=True, pe_ok=False)
    runner._resolve_execution_mode_snapshot = lambda: ExecutionModeSnapshot(
        "live", True, False, False, True, True
    )
    runner._active_selected_ce = selected
    runner._active_selected_pe = "NFO:NIFTY26JUN24000PE"
    runner._active_atm_strike = 24000
    runner._active_option_symbols = {selected, alternative, runner._active_selected_pe}
    runner._active_basket_all_symbols = set(runner._active_option_symbols)
    runner._active_basket_token_by_symbol = {
        selected: 1,
        alternative: 2,
        runner._active_selected_pe: 3,
    }
    runner._active_contract_basket = {
        "selected_ce": selected,
        "selected_pe": runner._active_selected_pe,
        "option_symbols": [selected, alternative, runner._active_selected_pe],
        "token_by_symbol": dict(runner._active_basket_token_by_symbol),
        "basket_version": "generation-review",
        "expiry": "2026-06-25",
    }
    runner._market_data = SimpleNamespace(
        _token_by_symbol=dict(runner._active_basket_token_by_symbol)
    )
    runner._option_side_readiness_snapshot = lambda **kwargs: {
        "CE": (
            OptionSideReadiness(
                "CE",
                alternative,
                2,
                True,
                alternative_ready,
                True,
                50,
                50,
                True,
                alternative_ready,
                () if alternative_ready else ("quote_missing",),
            )
            if kwargs.get("ce_symbol") == alternative
            else OptionSideReadiness(
                "CE", selected, 1, True, True, True, 50, 50, True, True, ()
            )
        ),
        "PE": OptionSideReadiness(
            "PE",
            runner._active_selected_pe,
            3,
            False,
            False,
            True,
            30,
            30,
            False,
            False,
            ("quote_missing",),
        ),
    }
    runner._strategy_manager._regime_manager = SimpleNamespace(
        can_trade=lambda **_kwargs: True,
        get_filter_reasons=lambda: (),
    )
    runner._decision_research_context = lambda **_kwargs: {"marker": "review"}
    runner._independent_premium_fallback_eligible = lambda symbol: symbol == alternative
    runner._build_candidate_snapshots_sync_safe = lambda **kwargs: (
        kwargs["existing_snapshots"],
        False,
        "review_fixture",
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.expiry_theta_block",
        lambda: (False, "ok"),
    )
    return runner


@pytest.mark.parametrize("alternative_ready", [True, False])
def test_selector_binds_near_atm_alternative_as_authoritative_trade_contract(
    monkeypatch,
    alternative_ready,
) -> None:
    selected = "NFO:NIFTY26JUN24000CE"
    alternative = "NFO:NIFTY26JUN23950CE"
    runner = _live_selection_runner(
        monkeypatch,
        selected=selected,
        alternative=alternative,
        alternative_ready=alternative_ready,
    )
    atm_candidate = SimpleNamespace(
        symbol=selected,
        entry_price=140.0,
        stop_loss=128.0,
        target=164.0,
        rr=2.0,
        net_rr=1.6,
        spread_pct=8.0,
        tick_age_s=120.0,
    )
    alt_candidate = SimpleNamespace(
        symbol=alternative,
        entry_price=55.05,
        stop_loss=50.05,
        target=65.05,
        rr=2.0,
        net_rr=1.7,
        spread_pct=0.36,
        tick_age_s=0.1,
    )
    runner._trade_candidate_selector = SimpleNamespace(
        min_option_premium=40.0,
        max_option_premium=650.0,
        _last_rejects={},
        select_ranked_candidates=lambda **_kwargs: [atm_candidate, alt_candidate],
    )
    runner._select_capital_eligible_candidate = (
        StrategyRunner._select_capital_eligible_candidate.__get__(
            runner, StrategyRunner
        )
    )
    runner._is_symbol_execution_ready = lambda symbol: symbol == alternative
    runner._ensure_symbol_execution_ready_for_order = (
        lambda symbol, trace_id=None: symbol == alternative
    )
    runner._order_manager = _order_manager(balance=30_000.0)
    runner._order_manager._risk_manager.settings.per_trade_risk_pct = 5.0
    runner._order_manager._risk_manager._switches.max_day_loss = 1_500.0
    runner._order_manager.plans = []

    def submit(plan):
        runner._order_manager.plans.append(plan)
        return SimpleNamespace(
            accepted=True,
            order_id="OID-ALT",
            broker_attempted=True,
            reason="accepted",
            details={},
        )

    runner._order_manager.submit_trade_plan_result = submit
    runner._order_manager.resolve_lot_size = lambda _symbol: 65
    runner._order_manager._lot_size_for_symbol = lambda _symbol: 65
    runner._data_hub = SimpleNamespace(
        get_available_balance=lambda force=False: 30_000.0
    )
    runner._risk_manager = SimpleNamespace(available_balance=30_000.0)

    signal = _signal(alternative)
    signal = dataclasses.replace(
        signal,
        stop_loss=50.05,
        take_profit=65.05,
        metadata={
            **signal.metadata,
            "atm_strike": 24000,
            "setup_id": "own-near-atm-setup",
            "confirmation_contract": {
                **signal.metadata["confirmation_contract"],
                "order_flow_symbol": alternative,
            },
            "_independent_premium_fallback": True,
            "_independent_premium_selected_origin": selected,
            "candidate_snapshots": [
                {
                    "symbol": selected,
                    "side": "CE",
                    "strike": 24000,
                    "bid": 20.0,
                    "ask": 80.0,
                    "ltp": 50.0,
                    "tick_age_ms": 100_000,
                    "tradable_quote": False,
                },
                {
                    "symbol": alternative,
                    "side": "CE",
                    "strike": 23950,
                    "bid": 54.85,
                    "ask": 55.05,
                    "ltp": 55.0,
                    "tick_age_ms": 100,
                    "tradable_quote": True,
                    "is_selected_option": False,
                },
            ],
        },
    )

    result = runner._handle_entry_signal_inner(
        signal,
        "NSE:NIFTY",
        alternative,
        55.05,
        datetime.now(timezone.utc),
        trace_id="authoritative-near-atm",
    )

    if not alternative_ready:
        assert result.accepted is False
        assert result.reason == "candidate_option_unready"
        assert result.details["candidate_blockers"] == ["quote_missing"]
        assert runner._order_manager.plans == []
        return
    assert result.accepted is True, (result.reason, result.details)
    assert len(runner._order_manager.plans) == 1
    plan = runner._order_manager.plans[0]
    assert plan.symbol == alternative
    assert plan.stop_loss == pytest.approx(50.05)
    # Cost-floor materialization may lift the alternative's own target; it must
    # not inherit the stale ATM candidate target of 164.0.
    assert plan.take_profit != pytest.approx(164.0)
    assert plan.take_profit > plan.entry_price
    assert plan.trade_provenance["runner_approved_replacement_symbol"] == alternative
    assert plan.trade_provenance["confirmation_contract"]["order_flow_symbol"] == (
        alternative
    )
    assert plan.instrument_token == 2


def test_stale_atm_does_not_contaminate_independent_near_atm_signal(
    monkeypatch,
) -> None:
    bot, manager, _risk, orders, selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch)
    )
    quotes[selected].update(tick_age_ms=100_000, bid=20.0, ask=80.0, ltp=50.0)
    price = quotes[candidate]["ltp"]
    own_stop = price - 5.0
    own_target = price + 10.0
    manager.generate_signal.return_value = Signal(
        "BUY",
        candidate,
        75,
        0.9,
        "VWAPPro",
        own_stop,
        own_target,
        metadata={
            "strategy": "VWAPPro",
            "setup_id": "own-candidate-closed-bar",
            "confirmation_contract": {
                "passed": True,
                "order_flow_symbol": candidate,
            },
        },
    )
    captured = []
    bot._schedule_signal_preparation = (
        lambda signal, _price, _now, _trace: captured.append(signal) or (True, None)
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
            "trace_id": "independent-own-setup-stale-atm",
        },
    )

    assert len(captured) == 1
    assert captured[0].symbol == candidate
    assert captured[0].stop_loss == pytest.approx(own_stop)
    assert captured[0].take_profit == pytest.approx(own_target)
    assert captured[0].metadata["setup_id"] == "own-candidate-closed-bar"
    assert captured[0].metadata["confirmation_contract"]["order_flow_symbol"] == (
        candidate
    )
    assert captured[0].metadata["_independent_premium_selected_origin"] == selected
    orders.submit.assert_not_called()


def test_selected_alternative_still_fails_final_token_revalidation(monkeypatch) -> None:
    selected = "NFO:NIFTY26JUN24000CE"
    alternative = "NFO:NIFTY26JUN23950CE"
    runner = _live_selection_runner(
        monkeypatch, selected=selected, alternative=alternative
    )
    runner._market_data._token_by_symbol[alternative] = 99
    mismatch = runner._candidate_contract_mismatch_details(
        alternative,
        approved_replacement_symbol=alternative,
    )
    assert mismatch is not None
    assert mismatch["reason"] == "active_basket_contract_identity_mismatch"
    outside = "NFO:NIFTY26JUN24100CE"
    assert (
        runner._candidate_contract_mismatch_details(
            outside, approved_replacement_symbol=outside
        )
        is not None
    )


@pytest.mark.parametrize("proof", ["vwap_bracket", "smc_sustained_flow"])
def test_contract_bound_proof_cannot_transfer_off_signal_contract(
    monkeypatch,
    proof,
) -> None:
    selected = "NFO:NIFTY26JUN24000CE"
    alternative = "NFO:NIFTY26JUN23950CE"
    runner = _live_selection_runner(
        monkeypatch, selected=selected, alternative=alternative
    )
    atm_candidate = SimpleNamespace(
        symbol=selected,
        entry_price=80.0,
        stop_loss=74.0,
        target=92.0,
        rr=2.0,
        net_rr=1.6,
        spread_pct=0.4,
    )
    alt_candidate = SimpleNamespace(
        symbol=alternative,
        entry_price=55.0,
        stop_loss=50.0,
        target=65.0,
        rr=2.0,
        net_rr=1.7,
        spread_pct=0.3,
    )
    capacity_args = {}
    runner._trade_candidate_selector = SimpleNamespace(
        min_option_premium=40.0,
        max_option_premium=650.0,
        _last_rejects={},
        select_ranked_candidates=lambda **_kwargs: [atm_candidate, alt_candidate],
    )
    runner._select_capital_eligible_candidate = lambda **kwargs: (
        capacity_args.update(kwargs) or (atm_candidate, {})
    )
    signal = _signal(selected)
    signal = dataclasses.replace(
        signal,
        metadata={
            **signal.metadata,
            "atm_strike": 24000,
            **(
                {
                    "vwap_structural_invalidation": True,
                    "bracket_anchor_mode": "absolute_level",
                    "setup_invalidation_premium": signal.stop_loss,
                    "setup_target_premium": signal.take_profit,
                }
                if proof == "vwap_bracket"
                else {
                    "strategy": "SMC",
                    "strategy_name": "SMC",
                    "confirmation_contract": {
                        **signal.metadata["confirmation_contract"],
                        "smc_sustained_flow_confirmed": True,
                    },
                }
            ),
            "candidate_snapshots": [
                {
                    "symbol": selected,
                    "side": "CE",
                    "strike": 24000,
                    "bid": 79.9,
                    "ask": 80.0,
                    "ltp": 79.95,
                    "tick_age_ms": 100,
                },
                {
                    "symbol": alternative,
                    "side": "CE",
                    "strike": 23950,
                    "bid": 54.9,
                    "ask": 55.0,
                    "ltp": 54.95,
                    "tick_age_ms": 100,
                },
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
        selected,
        80.0,
        datetime.now(timezone.utc),
        trace_id="contract-bound-bracket",
    )
    assert [item.symbol for item in capacity_args["ranked_candidates"]] == [selected]
    assert result.accepted is False
    assert runner._order_manager.plans == []


def test_live_admission_defaults_remain_on_existing_switches(monkeypatch) -> None:
    bot, _manager, _risk, _orders, selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch)
    )
    quotes[selected]["tick_age_ms"] = 100_000
    monkeypatch.delenv("INDEPENDENT_ITM_PREMIUM_FALLBACK_ENABLED", raising=False)
    monkeypatch.delenv("LIVE_ENTRY_SELECTED_ONLY", raising=False)
    monkeypatch.delenv("LIVE_NEAR_ATM_UNIVERSE_RANKING_ENABLED", raising=False)
    assert bot._independent_premium_fallback_eligible(candidate) is True

    monkeypatch.setenv("LIVE_ENTRY_SELECTED_ONLY", "true")
    assert bot._independent_premium_fallback_eligible(candidate) is False

    monkeypatch.setenv("LIVE_ENTRY_SELECTED_ONLY", "false")
    monkeypatch.setenv("INDEPENDENT_ITM_PREMIUM_FALLBACK_ENABLED", "false")
    assert bot._independent_premium_fallback_eligible(candidate) is False


@pytest.mark.parametrize("cash_fallback", [False, True])
def test_selected_atm_failed_absolute_net_rr_opens_independent_evaluation(
    monkeypatch, cash_fallback
) -> None:
    import nifty_scalper_bot.strategies.trade_selector as selector_module

    monkeypatch.setattr(selector_module, "expiry_theta_block", lambda: (False, ""))
    monkeypatch.setattr(selector_module, "midday_pause_block", lambda: (False, ""))
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "1.5")
    monkeypatch.delenv("LIVE_NEAR_ATM_UNIVERSE_RANKING_ENABLED", raising=False)
    bot, _manager, _risk, orders, selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch, cash_fallback=cash_fallback)
    )
    _make_atm_binding_eligible(bot, selected, quotes, cash_fallback=cash_fallback)
    selector = TradeCandidateSelector(
        min_option_premium=40.0,
        max_option_premium=650.0,
        max_option_spread_pct=1.0,
        require_real_ticks_last_60s=2,
        lot_size_resolver=lambda _symbol: 65,
    )
    bot._trade_candidate_selector = selector
    snapshot = {
        **quotes[selected],
        "symbol": selected,
        "side": "CE",
        "strike": 24000,
        "real_ticks_last_60s": 5,
    }
    assert bot._selected_atm_binding_eligible(selected)
    assert not bot._independent_premium_fallback_eligible(candidate)
    assert not selector.select_ranked_candidates(
        direction_bias="CE",
        atm_strike=24000,
        snapshots=[snapshot],
        absolute_bracket=(selected, 95.1, 108.1),
    )
    assert selector._last_rejects["net_rr_insufficient"] == 1
    bot._record_selected_atm_net_rr_rejection(selected)
    assert not bot._selected_atm_binding_eligible(selected)
    assert bot._independent_premium_fallback_eligible(candidate)
    assert (
        bot._entry_evaluation_route(candidate) == EntryEvaluationRoute.OPTION_CANDIDATE
    )
    orders.submit.assert_not_called()

    # A changed book is not itself proof that the same bracket now passes.
    quotes[selected].update(ltp=100.1, bid=99.95, ask=100.15)
    assert not bot._selected_atm_binding_eligible(selected)
    assert bot._independent_premium_fallback_eligible(candidate)

    # A materially improved executable ask clears the original bracket.
    quotes[selected].update(ltp=97.2, bid=96.95, ask=97.15)
    assert bot._selected_atm_binding_eligible(selected)
    assert not bot._independent_premium_fallback_eligible(candidate)


def test_expired_net_rr_rejection_cannot_expand_live_evaluation(monkeypatch) -> None:
    bot, _manager, _risk, _orders, selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch)
    )
    _make_atm_binding_eligible(bot, selected, quotes, cash_fallback=False)
    bot._selected_atm_net_rr_rejections = {
        selected: (
            time.monotonic() - 60.0,
            95.1,
            108.1,
            65,
        )
    }
    assert bot._selected_atm_binding_eligible(selected)
    assert not bot._independent_premium_fallback_eligible(candidate)


def test_absolute_rr_rejection_is_scoped_to_last_selection(monkeypatch) -> None:
    import nifty_scalper_bot.strategies.trade_selector as selector_module

    monkeypatch.setattr(selector_module, "expiry_theta_block", lambda: (False, ""))
    monkeypatch.setattr(selector_module, "midday_pause_block", lambda: (False, ""))
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "1.5")
    selected = "NFO:NIFTY26JUN24000CE"
    other = "NFO:NIFTY26JUN23950CE"
    selector = TradeCandidateSelector(
        min_option_premium=40.0,
        max_option_premium=650.0,
        max_option_spread_pct=1.0,
        require_real_ticks_last_60s=2,
        lot_size_resolver=lambda _symbol: 65,
    )
    snapshot = {
        "symbol": selected,
        "side": "CE",
        "strike": 24000,
        "ltp": 100.0,
        "bid": 99.9,
        "ask": 100.1,
        "tick_age_ms": 100,
        "real_ticks_last_60s": 5,
    }
    assert not selector.select_ranked_candidates(
        direction_bias="CE",
        atm_strike=24000,
        snapshots=[snapshot],
        absolute_bracket=(selected, 95.1, 108.1),
    )
    assert selector._last_absolute_net_rr_rejection == (selected, 95.1, 108.1, 65)
    # Another call, including an early gate failure, cannot reuse old evidence.
    monkeypatch.setattr(
        selector_module, "expiry_theta_block", lambda: (True, "blocked")
    )
    assert not selector.select_ranked_candidates(
        direction_bias="CE",
        atm_strike=24000,
        snapshots=[snapshot],
        absolute_bracket=(other, 95.1, 108.1),
    )
    assert selector._last_absolute_net_rr_rejection is None


def test_live_handler_records_own_absolute_rr_failure_without_order(
    monkeypatch,
) -> None:
    import nifty_scalper_bot.strategies.trade_selector as selector_module

    monkeypatch.setattr(selector_module, "expiry_theta_block", lambda: (False, ""))
    monkeypatch.setattr(selector_module, "midday_pause_block", lambda: (False, ""))
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "1.5")
    selected = "NFO:NIFTY26JUN24000CE"
    alternative = "NFO:NIFTY26JUN23950CE"
    runner = _live_selection_runner(
        monkeypatch, selected=selected, alternative=alternative
    )
    runner._selected_atm_net_rr_rejections = {}
    runner._trade_candidate_selector = TradeCandidateSelector(
        min_option_premium=40.0,
        max_option_premium=650.0,
        max_option_spread_pct=1.0,
        require_real_ticks_last_60s=2,
        lot_size_resolver=lambda _symbol: 65,
    )
    signal = _signal(selected)
    signal = dataclasses.replace(
        signal,
        stop_loss=95.1,
        take_profit=108.1,
        metadata={
            **signal.metadata,
            "atm_strike": 24000,
            "vwap_structural_invalidation": True,
            "bracket_anchor_mode": "absolute_level",
            "candidate_snapshots": [
                {
                    "symbol": selected,
                    "side": "CE",
                    "strike": 24000,
                    "ltp": 100.0,
                    "bid": 99.9,
                    "ask": 100.1,
                    "tick_age_ms": 100,
                    "real_ticks_last_60s": 5,
                }
            ],
        },
    )
    result = runner._handle_entry_signal_inner(
        signal,
        "NSE:NIFTY",
        selected,
        100.1,
        datetime.now(timezone.utc),
        trace_id="selected-absolute-rr-rejected",
    )
    assert not result.accepted
    assert result.reason == "no_execution_ready_candidate", (
        result.reason,
        result.details,
    )
    assert selected in runner._selected_atm_net_rr_rejections
    assert runner._order_manager.plans == []
