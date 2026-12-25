from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from tests.strategies.test_candidate_risk_affordability import _Logger, _order_manager
from tests.strategies.test_runner_symbol_role_gate import _independent_fallback_runner

from nifty_scalper_bot.strategies.runner import EntryEvaluationRoute, StrategyRunner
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


@pytest.mark.parametrize("cash_fallback", [False, True])
def test_recovered_atm_does_not_veto_independently_valid_near_atm(
    monkeypatch, cash_fallback
) -> None:
    bot, _manager, _risk, _orders, selected, candidate, quotes = (
        _independent_fallback_runner(monkeypatch, cash_fallback=cash_fallback)
    )
    if cash_fallback:
        quotes[selected].update(ltp=100.0, bid=99.9, ask=100.1)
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
    else:
        quotes[selected]["ltp"] = 45.0

    assert bot._independent_premium_fallback_eligible(candidate) is True
    assert (
        bot._entry_evaluation_route(candidate) == EntryEvaluationRoute.OPTION_CANDIDATE
    )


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
    from pathlib import Path

    source = Path("src/nifty_scalper_bot/strategies/runner.py").read_text(
        encoding="utf-8"
    )
    handler = source[source.index("    def _handle_entry_signal_inner(") :]
    assert "if contract_bound_bracket:" in handler
    assert "Never transfer to another strike." in handler
    assert "ranked_candidates = [" in handler
    bracket_filter = handler.index("if contract_bound_bracket:")
    capital_select = handler.index("self._select_capital_eligible_candidate(")
    final_guard = handler.index("self._candidate_contract_mismatch_details(")
    assert bracket_filter < capital_select < final_guard
    assert 'reason="selected_contract_mismatch"' in handler
    assert (
        'metadata["_runner_approved_replacement_symbol"] = selected_symbol' in handler
    )
