"""Armed setups survive routine ATM rotation while their contract stays live."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from tests.strategies.test_candidate_specific_option_readiness import (
    _execution_runner,
    _signal,
)
from tests.strategies.test_smc_liquidity_v2 import (
    CE,
    FUTURES,
    SPOT,
    FakeIndicatorEngine,
    _bar,
    _base_rows,
    _indicators,
)

from nifty_scalper_bot.core import strategy_live_safety as live_safety
from nifty_scalper_bot.execution.order_manager_core import OrderManager
from nifty_scalper_bot.strategies import setup_lifecycle as lifecycle
from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    SMCStrategyConfig,
)
from nifty_scalper_bot.strategies.elite_strategies.smc_liquidity import SMCStrategy
from nifty_scalper_bot.strategies.runner import (
    ExecutionModeSnapshot,
    OptionSideReadiness,
    StrategyRunner,
)
from nifty_scalper_bot.strategies.setup_lifecycle import (
    SetupLifecycleRegistry,
    SetupStage,
)
from nifty_scalper_bot.strategies.signal_generator import Signal

PE_25350 = "NFO:NIFTY26O1925350PE"
CE_25350 = "NFO:NIFTY26O1925350CE"
PE_25300 = "NFO:NIFTY26O1925300PE"
CE_25300 = "NFO:NIFTY26O1925300CE"
TOKEN_25350_PE = 25350
NEAR_ATM_BASKET = (
    CE_25300,
    PE_25300,
    CE_25350,
    PE_25350,
    "NFO:NIFTY26O1925250CE",
    "NFO:NIFTY26O1925250PE",
)


def _fresh_registry(monkeypatch) -> SetupLifecycleRegistry:
    registry = SetupLifecycleRegistry(limit=128)
    monkeypatch.setattr(lifecycle, "SETUP_LIFECYCLE", registry)
    return registry


def _smc_strategy(rows):
    return SMCStrategy(
        SMCStrategyConfig(),
        FakeIndicatorEngine({FUTURES: rows, SPOT: rows}),
    )


def _active_smc_records(registry: SetupLifecycleRegistry, setup_id: str):
    return [
        item for item in registry.snapshot()["active"] if item["setup_id"] == setup_id
    ]


def _terminal_reason(registry: SetupLifecycleRegistry, setup_id: str) -> str | None:
    for item in registry._records.values():
        if item.setup_id == setup_id:
            return item.reason
    return None


def test_smc_sweep_expiry_closes_lifecycle_before_rotation(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("SMC_CONFIRMATION_MAX_MINUTES", "5")
    registry = _fresh_registry(monkeypatch)
    rows = _base_rows()
    strategy = _smc_strategy(rows)
    sweep = _bar(30, open_=23988, high=23991, low=23974, close=23984, volume=2400)
    rows.append(sweep)
    assert (
        strategy.generate_signal(
            CE, _indicators(latest_bar_ts=sweep["timestamp"]), 102.0
        )
        is None
    )
    setup_id = strategy._setup_id(FUTURES, "CE", sweep["timestamp"])
    assert _active_smc_records(registry, setup_id)

    indicators = _indicators(latest_bar_ts=sweep["timestamp"])
    indicators["smc_evaluation_epoch"] = sweep["timestamp"].timestamp() + 301
    indicators["last_tick_ts_ms"] = int(
        (sweep["timestamp"] + timedelta(seconds=301)).timestamp() * 1000
    )
    assert strategy.generate_signal(CE, indicators, 103.0) is None
    assert strategy.last_no_vote_reason == "smc_sweep_expired"
    assert _active_smc_records(registry, setup_id) == []
    assert registry.snapshot()["terminal_counts"][SetupStage.EXPIRED.value] >= 1
    assert _terminal_reason(registry, setup_id) == "smc_sweep_expired"

    expired = registry.expire_unselected_option_setups(
        CE_25300,
        PE_25300,
        active_option_symbols=NEAR_ATM_BASKET,
    )
    assert expired == 0
    assert _terminal_reason(registry, setup_id) == "smc_sweep_expired"
    assert "selected_option_contract_rotated" not in (
        registry.snapshot()["retained_terminal_nonaccepted_counts_by_stage_reason"].get(
            "EXPIRED", {}
        )
    )


def test_smc_sweep_invalidation_closes_lifecycle_immediately(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    registry = _fresh_registry(monkeypatch)
    rows = _base_rows()
    strategy = _smc_strategy(rows)
    sweep = _bar(30, open_=23988, high=23991, low=23974, close=23984, volume=2500)
    rows.append(sweep)
    assert (
        strategy.generate_signal(
            CE, _indicators(latest_bar_ts=sweep["timestamp"]), 138.60
        )
        is None
    )
    setup_id = strategy._setup_id(FUTURES, "CE", sweep["timestamp"])
    assert _active_smc_records(registry, setup_id)

    invalidation = _bar(
        31, open_=23984, high=23987, low=23970, close=23972, volume=2200
    )
    rows.append(invalidation)
    assert (
        strategy.generate_signal(
            CE, _indicators(latest_bar_ts=invalidation["timestamp"]), 138.60
        )
        is None
    )
    assert strategy.last_no_vote_reason == "smc_sweep_invalidated"
    assert _active_smc_records(registry, setup_id) == []
    assert registry.snapshot()["terminal_counts"][SetupStage.INVALIDATED.value] >= 1
    assert _terminal_reason(registry, setup_id) == "smc_sweep_invalidated"


def test_live_smc_sweep_expired_closes_lifecycle_record(monkeypatch) -> None:
    registry = _fresh_registry(monkeypatch)
    setup_id = "smcv2:NFO:NIFTY26OCTFUT:PE:2026-10-26T08:33:00+00:00"
    registry.transition(
        SetupStage.TRIGGER_QUALIFIED,
        strategy="SMC",
        setup_id=setup_id,
        symbol=PE_25350,
        side="PE",
        reason="smc_independent_confirmation_missing",
    )
    now = datetime(2026, 10, 26, 8, 39, 27, tzinfo=timezone.utc)
    signal = Signal(
        "BUY",
        PE_25350,
        1,
        1.0,
        "SMC",
        90.0,
        120.0,
        metadata={
            "strategy": "SMC",
            "setup_id": setup_id,
            "sweep_timestamp": now - timedelta(seconds=389),
            "contract_side": "PE",
        },
    )
    block = live_safety._approved_smc_freshness_block(signal, now_epoch=now.timestamp())
    assert block is not None
    assert block["reason"] == "live_smc_sweep_expired"
    live_safety._close_live_smc_freshness_lifecycle(signal, block)
    assert _active_smc_records(registry, setup_id) == []
    assert _terminal_reason(registry, setup_id) == "live_smc_sweep_expired"
    assert (
        registry.expire_unselected_option_setups(
            CE_25300,
            PE_25300,
            active_option_symbols=(CE_25300, PE_25300),
        )
        == 0
    )
    assert _terminal_reason(registry, setup_id) == "live_smc_sweep_expired"


def test_atm_shift_keeps_armed_contract_while_still_subscribed() -> None:
    registry = SetupLifecycleRegistry()
    registry.transition(
        SetupStage.TRIGGER_QUALIFIED,
        strategy="SMC",
        setup_id="smcv2:armed-25350pe",
        symbol=PE_25350,
        side="PE",
        reason="underlying_liquidity_sweep",
    )
    registry.transition(
        SetupStage.ARMED,
        strategy="VWAPPro",
        setup_id="vwap:25350ce",
        symbol=CE_25350,
        side="CE",
    )

    kept = registry.expire_unselected_option_setups(
        CE_25300,
        PE_25300,
        active_option_symbols=NEAR_ATM_BASKET,
    )
    assert kept == 0
    active = {item["symbol"] for item in registry.snapshot()["active"]}
    assert PE_25350 in active
    assert CE_25350 in active

    dropped = registry.expire_unselected_option_setups(
        CE_25300,
        PE_25300,
        active_option_symbols=(CE_25300, PE_25300),
    )
    assert dropped == 2
    status = registry.snapshot()
    assert status["active_count"] == 0
    assert status["retained_terminal_nonaccepted_counts_by_stage_reason"] == {
        "EXPIRED": {"selected_option_contract_rotated": 2}
    }


def test_option_rotation_wiring_uses_active_subscribed_universe() -> None:
    from pathlib import Path

    source = Path("src/nifty_scalper_bot/core/app.py").read_text()
    committed = source.index("committed_ce, committed_pe =")
    expired = source.index("expire_unselected_option_setups(", committed)
    rotation = source[committed : expired + 220]
    assert "latest_symbols" in rotation
    assert "active_option_symbols" in rotation


def _token_map(symbols: tuple[str, ...] | list[str]) -> dict[str, int]:
    tokens = {}
    for index, symbol in enumerate(symbols, start=1):
        tokens[symbol] = TOKEN_25350_PE if symbol == PE_25350 else 1000 + index
    return tokens


def _live_rotation_runner(monkeypatch, *, option_symbols, selected_ce, selected_pe):
    runner, _calls = _execution_runner(monkeypatch, ce_ok=True, pe_ok=True)
    tokens = _token_map(option_symbols)
    runner._resolve_execution_mode_snapshot = lambda: ExecutionModeSnapshot(
        "live", True, False, False, True, True
    )
    runner._active_selected_ce = selected_ce
    runner._active_selected_pe = selected_pe
    runner._active_atm_strike = 25350 if selected_pe == PE_25350 else 25300
    runner._active_option_symbols = set(option_symbols)
    runner._active_basket_all_symbols = set(option_symbols)
    runner._active_basket_token_by_symbol = dict(tokens)
    runner._active_contract_basket = {
        "selected_ce": selected_ce,
        "selected_pe": selected_pe,
        "atm_strike": runner._active_atm_strike,
        "option_symbols": list(option_symbols),
        "token_by_symbol": dict(tokens),
        "basket_version": "generation-25350",
        "expiry": "2026-10-19",
    }
    runner._market_data = SimpleNamespace(_token_by_symbol=dict(tokens))

    def readiness_snapshot(*, ce_symbol=None, pe_symbol=None):
        ce = ce_symbol or runner._active_selected_ce
        pe = pe_symbol or runner._active_selected_pe
        return {
            "CE": OptionSideReadiness(
                "CE",
                ce,
                tokens[ce],
                True,
                True,
                True,
                50,
                50,
                True,
                True,
                (),
            ),
            "PE": OptionSideReadiness(
                "PE",
                pe,
                tokens[pe],
                True,
                True,
                True,
                50,
                50,
                True,
                True,
                (),
            ),
        }

    runner._option_side_readiness_snapshot = readiness_snapshot
    runner._strategy_manager._regime_manager = SimpleNamespace(
        can_trade=lambda **_kwargs: True,
        get_filter_reasons=lambda: (),
    )
    runner._data_hub = SimpleNamespace(
        get_available_balance=lambda force=False: 30_000.0
    )
    runner._risk_manager = SimpleNamespace(available_balance=30_000.0)
    runner._order_manager.resolve_lot_size = lambda _symbol: 1
    armed_candidate = SimpleNamespace(
        symbol=PE_25350,
        entry_price=100.0,
        stop_loss=90.0,
        target=120.0,
        rr=2.0,
        net_rr=1.6,
        spread_pct=1.0,
        tick_age_s=0.1,
    )
    runner._trade_candidate_selector = SimpleNamespace(
        _last_rejects={},
        select_ranked_candidates=lambda **_kwargs: [armed_candidate],
    )
    runner._select_capital_eligible_candidate = lambda **kwargs: (
        (kwargs.get("ranked_candidates") or [armed_candidate])[0],
        {PE_25350: {"reason": "ok"}},
    )
    runner._build_candidate_snapshots_sync_safe = lambda **kwargs: (
        kwargs["existing_snapshots"],
        False,
        "rotation_fixture",
    )
    runner._execution_candidate_basket_cache = {}
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.expiry_theta_block",
        lambda: (False, "ok"),
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner.apply_cost_aware_risk_floor",
        lambda signal, **_kwargs: signal.with_metadata(
            premium_cost_floor_viable=True,
            premium_cost_target_repair_viable=True,
        ),
    )
    return runner


def _rotate_after_generation_capture(runner, new_basket: dict) -> None:
    captured = {"done": False}
    real = StrategyRunner._current_active_contract_selection.__get__(
        runner, StrategyRunner
    )

    def wrapped():
        selection = real()
        if not captured["done"]:
            captured["done"] = True
            runner._active_contract_basket = dict(new_basket)
            runner._active_selected_ce = new_basket["selected_ce"]
            runner._active_selected_pe = new_basket["selected_pe"]
            runner._active_atm_strike = new_basket["atm_strike"]
            runner._active_option_symbols = set(new_basket["option_symbols"])
            runner._active_basket_token_by_symbol = dict(new_basket["token_by_symbol"])
            runner._market_data._token_by_symbol = dict(new_basket["token_by_symbol"])
        return selection

    runner._current_active_contract_selection = wrapped


def _armed_pe_signal() -> Signal:
    signal = _signal(PE_25350)
    return signal.__class__(
        signal.action,
        PE_25350,
        signal.quantity,
        signal.confidence,
        signal.reason,
        90.0,
        120.0,
        metadata={
            **signal.metadata,
            "strategy": "SMC",
            "setup_id": "smcv2:armed-25350pe",
            "atm_strike": 25350,
            "confirmation_contract": {
                **signal.metadata["confirmation_contract"],
                "order_flow_symbol": PE_25350,
            },
            "candidate_snapshots": [
                {
                    "symbol": PE_25350,
                    "side": "PE",
                    "strike": 25350,
                    "bid": 99.5,
                    "ask": 100.5,
                    "ltp": 100.0,
                    "tick_age_ms": 100,
                    "tradable_quote": True,
                    "is_selected_option": True,
                },
                {
                    "symbol": PE_25300,
                    "side": "PE",
                    "strike": 25300,
                    "bid": 79.5,
                    "ask": 80.5,
                    "ltp": 80.0,
                    "tick_age_ms": 100,
                    "tradable_quote": True,
                    "is_selected_option": False,
                },
            ],
        },
    )


def _submit_armed_pe(runner, signal: Signal):
    return runner._handle_entry_signal_inner(
        signal,
        PE_25350,
        PE_25350,
        100.0,
        datetime.now(timezone.utc),
        trace_id="armed-rotation",
    )


def test_generation_bump_allows_same_contract_token_and_geometry(monkeypatch) -> None:
    runner = _live_rotation_runner(
        monkeypatch,
        option_symbols=NEAR_ATM_BASKET,
        selected_ce=CE_25350,
        selected_pe=PE_25350,
    )
    tokens = _token_map(NEAR_ATM_BASKET)
    _rotate_after_generation_capture(
        runner,
        {
            "selected_ce": CE_25300,
            "selected_pe": PE_25300,
            "atm_strike": 25300,
            "option_symbols": list(NEAR_ATM_BASKET),
            "token_by_symbol": dict(tokens),
            "basket_version": "generation-25300",
            "expiry": "2026-10-19",
        },
    )
    result = _submit_armed_pe(runner, _armed_pe_signal())
    assert result.accepted is True, (result.reason, result.details)
    assert runner._order_manager.plans[0].symbol == PE_25350
    assert runner._order_manager.plans[0].stop_loss == pytest.approx(90.0)
    assert runner._order_manager.plans[0].take_profit == pytest.approx(120.0)
    plan = runner._order_manager.plans[0]
    # Exercise the real OrderManager contract resolver, not only the
    # accepting fake submitter. Old basket metadata would be rejected.
    active = OrderManager._active_contract_for_trade_plan(
        SimpleNamespace(_active_contract_basket=runner._active_contract_basket),
        plan,
    )
    assert active is not None
    assert active["instrument_token"] == plan.instrument_token == TOKEN_25350_PE
    assert active["basket_version"] == plan.basket_version == "generation-25300"
    assert plan.trade_provenance["runner_approved_replacement_symbol"] == PE_25350


def test_generation_bump_hard_blocks_when_armed_contract_dropped(monkeypatch) -> None:
    runner = _live_rotation_runner(
        monkeypatch,
        option_symbols=NEAR_ATM_BASKET,
        selected_ce=CE_25350,
        selected_pe=PE_25350,
    )
    remaining = tuple(symbol for symbol in NEAR_ATM_BASKET if symbol != PE_25350)
    tokens = _token_map(remaining)
    _rotate_after_generation_capture(
        runner,
        {
            "selected_ce": CE_25300,
            "selected_pe": PE_25300,
            "atm_strike": 25300,
            "option_symbols": list(remaining),
            "token_by_symbol": tokens,
            "basket_version": "generation-dropped",
            "expiry": "2026-10-19",
        },
    )
    result = _submit_armed_pe(runner, _armed_pe_signal())
    assert result.accepted is False
    assert result.reason == "candidate_basket_generation_changed"
    assert runner._order_manager.plans == []


def test_generation_bump_hard_blocks_token_mismatch(monkeypatch) -> None:
    runner = _live_rotation_runner(
        monkeypatch,
        option_symbols=NEAR_ATM_BASKET,
        selected_ce=CE_25350,
        selected_pe=PE_25350,
    )
    tokens = _token_map(NEAR_ATM_BASKET)
    tokens[PE_25350] = 99999
    _rotate_after_generation_capture(
        runner,
        {
            "selected_ce": CE_25300,
            "selected_pe": PE_25300,
            "atm_strike": 25300,
            "option_symbols": list(NEAR_ATM_BASKET),
            "token_by_symbol": tokens,
            "basket_version": "generation-token-drift",
            "expiry": "2026-10-19",
        },
    )
    result = _submit_armed_pe(runner, _armed_pe_signal())
    assert result.accepted is False
    assert result.reason == "candidate_basket_generation_changed"
    assert runner._order_manager.plans == []


def test_generation_bump_hard_blocks_mutated_contract_geometry(monkeypatch) -> None:
    runner = _live_rotation_runner(
        monkeypatch,
        option_symbols=NEAR_ATM_BASKET,
        selected_ce=CE_25350,
        selected_pe=PE_25350,
    )
    tokens = _token_map(NEAR_ATM_BASKET)
    _rotate_after_generation_capture(
        runner,
        {
            "selected_ce": CE_25300,
            "selected_pe": PE_25300,
            "atm_strike": 25300,
            "option_symbols": list(NEAR_ATM_BASKET),
            "token_by_symbol": dict(tokens),
            "basket_version": "generation-geometry",
            "expiry": "2026-10-19",
        },
    )
    signal = _armed_pe_signal()

    def transfer_geometry(**_kwargs):
        transferred = SimpleNamespace(
            symbol=PE_25300,
            entry_price=80.0,
            stop_loss=70.0,
            target=100.0,
            rr=2.0,
            net_rr=1.6,
            spread_pct=1.0,
            tick_age_s=0.1,
        )
        return transferred, {PE_25300: {"reason": "forced_transfer"}}

    runner._select_capital_eligible_candidate = transfer_geometry
    result = _submit_armed_pe(runner, signal)
    assert result.accepted is False
    assert runner._order_manager.plans == []
    helper = runner._armed_contract_generation_change_details(
        order_symbol=PE_25300,
        armed_symbol=PE_25350,
        candidate_generation=SimpleNamespace(
            option_symbols=NEAR_ATM_BASKET,
            selected_ce=CE_25350,
            selected_pe=PE_25350,
            token_by_symbol=_token_map(NEAR_ATM_BASKET),
            basket_version="generation-25350",
        ),
        current_generation=SimpleNamespace(
            option_symbols=NEAR_ATM_BASKET,
            selected_ce=CE_25300,
            selected_pe=PE_25300,
            token_by_symbol=_token_map(NEAR_ATM_BASKET),
            basket_version="generation-geometry",
        ),
        armed_stop_loss=90.0,
        armed_take_profit=120.0,
        current_stop_loss=70.0,
        current_take_profit=100.0,
        armed_order_flow_symbol=PE_25350,
        current_order_flow_symbol=PE_25300,
    )
    assert helper is not None
    assert helper["reason"] == "armed_contract_geometry_transferred"


def test_generation_bump_still_enforces_final_quote_safety(monkeypatch) -> None:
    runner = _live_rotation_runner(
        monkeypatch,
        option_symbols=NEAR_ATM_BASKET,
        selected_ce=CE_25350,
        selected_pe=PE_25350,
    )
    tokens = _token_map(NEAR_ATM_BASKET)
    _rotate_after_generation_capture(
        runner,
        {
            "selected_ce": CE_25300,
            "selected_pe": PE_25300,
            "atm_strike": 25300,
            "option_symbols": list(NEAR_ATM_BASKET),
            "token_by_symbol": dict(tokens),
            "basket_version": "generation-stale-quote",
            "expiry": "2026-10-19",
        },
    )
    runner._option_side_readiness_snapshot = lambda **_kwargs: {
        "CE": OptionSideReadiness(
            "CE", CE_25300, tokens[CE_25300], True, True, True, 50, 50, True, True, ()
        ),
        "PE": OptionSideReadiness(
            "PE",
            PE_25350,
            tokens[PE_25350],
            False,
            False,
            True,
            50,
            50,
            False,
            False,
            ("quote_missing",),
        ),
    }
    result = _submit_armed_pe(runner, _armed_pe_signal())
    assert result.accepted is False
    assert result.reason == "candidate_basket_generation_changed"
    assert result.details["reason"] == "armed_contract_readiness_unverified"
    assert runner._order_manager.plans == []


@pytest.mark.parametrize(
    "failure", ["unknown_token", "missing_membership", "cold_history"]
)
def test_generation_bump_requires_own_contract_evidence(monkeypatch, failure) -> None:
    runner = _live_rotation_runner(
        monkeypatch,
        option_symbols=NEAR_ATM_BASKET,
        selected_ce=CE_25350,
        selected_pe=PE_25350,
    )
    tokens = _token_map(NEAR_ATM_BASKET)
    source = runner._active_contract_basket
    new = {
        **source,
        "selected_ce": CE_25300,
        "selected_pe": PE_25300,
        "basket_version": "new",
    }
    from nifty_scalper_bot.core.active_basket import (
        active_contract_selection_from_basket,
    )

    before = active_contract_selection_from_basket(source)
    if failure == "unknown_token":
        runner._market_data._token_by_symbol.pop(PE_25350)
    elif failure == "missing_membership":
        new["selected_pe"] = PE_25350
        new["option_symbols"] = [s for s in NEAR_ATM_BASKET if s != PE_25350]
    else:
        runner._option_side_readiness_snapshot = lambda **_kwargs: {
            "PE": OptionSideReadiness(
                "PE",
                PE_25350,
                tokens[PE_25350],
                True,
                True,
                True,
                10,
                50,
                False,
                False,
                ("history_cold",),
            )
        }
    after = active_contract_selection_from_basket(new)
    block = runner._armed_contract_generation_change_details(
        order_symbol=PE_25350,
        armed_symbol=PE_25350,
        candidate_generation=before,
        current_generation=after,
        armed_stop_loss=90.0,
        armed_take_profit=120.0,
        current_stop_loss=90.0,
        current_take_profit=120.0,
    )
    assert block is not None
    assert (
        block["reason"]
        == {
            "unknown_token": "armed_contract_token_mismatch",
            "missing_membership": "armed_contract_dropped_from_active_basket",
            "cold_history": "armed_contract_readiness_unverified",
        }[failure]
    )


def test_smc_source_closes_lifecycle_at_expiry_invalidation_pops() -> None:
    from pathlib import Path

    source = Path(
        "src/nifty_scalper_bot/strategies/elite_strategies/smc_liquidity.py"
    ).read_text()
    for reason, stage in (
        ("smc_sweep_expired", "SetupStage.EXPIRED"),
        ("smc_confirmed_vote_expired", "SetupStage.EXPIRED"),
        ("smc_sweep_invalidated", "SetupStage.INVALIDATED"),
        ("smc_direction_conflict", "SetupStage.INVALIDATED"),
    ):
        idx = source.index(f'self._no_vote("{reason}")')
        window = source[max(0, idx - 520) : idx]
        assert "self._events.pop(event_key, None)" in window
        assert "_terminalize_setup(" in window
        assert stage in window
    # Contract-local premium breach closes a contract-scoped lifecycle record
    # without deleting the shared underlying sweep or poisoning its lifecycle.
    prem_idx = source.rindex('self._no_vote("smc_pre_entry_premium_invalidated")')
    prem_window = source[max(0, prem_idx - 720) : prem_idx]
    assert "self._events.pop(event_key, None)" not in prem_window
    assert "invalidated_symbols.add(symbol)" in prem_window
    assert "transition_setup(" in prem_window
    assert "contract_setup_id" in prem_window
    assert "SetupStage.INVALIDATED" in prem_window


@pytest.mark.parametrize("distance", [0, 0.0, "0", None])
def test_single_atm_snapshot_is_not_treated_as_unknown_distance(
    monkeypatch, distance
) -> None:
    runner = _live_rotation_runner(
        monkeypatch,
        option_symbols=NEAR_ATM_BASKET,
        selected_ce=CE_25350,
        selected_pe=PE_25350,
    )
    signal = _armed_pe_signal()
    signal.metadata["candidate_snapshots"] = [
        {
            **signal.metadata["candidate_snapshots"][0],
            "atm_strike": 25350,
            "strike_distance_from_atm": distance,
        }
    ]
    runner._trade_candidate_selector.min_option_premium = 40.0
    runner._trade_candidate_selector.max_option_premium = 650.0
    runner._trade_candidate_selector.option_strike_window_each_side = 2
    runner._live_entry_candidate_eligibility = lambda *a, **kw: (True, "ready")

    result = _submit_armed_pe(runner, signal)

    assert result.accepted, (result.reason, result.details)
    assert len(runner._order_manager.plans) == 1


@pytest.mark.parametrize("distance", [-1, "nan", "bad", float("inf")])
def test_single_candidate_rejects_invalid_distance(monkeypatch, distance) -> None:
    runner = _live_rotation_runner(
        monkeypatch,
        option_symbols=NEAR_ATM_BASKET,
        selected_ce=CE_25350,
        selected_pe=PE_25350,
    )
    signal = _armed_pe_signal()
    signal.metadata["candidate_snapshots"] = [
        {
            **signal.metadata["candidate_snapshots"][0],
            "atm_strike": 25350,
            "strike_distance_from_atm": distance,
        }
    ]
    runner._trade_candidate_selector.min_option_premium = 40.0
    runner._trade_candidate_selector.max_option_premium = 650.0
    runner._trade_candidate_selector.option_strike_window_each_side = 2
    runner._live_entry_candidate_eligibility = lambda *a, **kw: (True, "ready")

    result = _submit_armed_pe(runner, signal)

    assert result.reason == "candidate_basket_inadequate"
    assert not runner._order_manager.plans


@pytest.mark.parametrize("failure", ["quote", "contract"])
def test_late_replacement_failure_cannot_reuse_rejected_original(
    monkeypatch, failure
) -> None:
    runner = _live_rotation_runner(
        monkeypatch,
        option_symbols=NEAR_ATM_BASKET,
        selected_ce=CE_25350,
        selected_pe=PE_25350,
    )
    signal = _signal(PE_25350)
    signal.metadata["atm_strike"] = 25350
    signal.metadata["candidate_snapshots"] = _armed_pe_signal().metadata[
        "candidate_snapshots"
    ]
    original = SimpleNamespace(
        symbol=PE_25350,
        entry_price=100.0,
        stop_loss=90.0,
        target=120.0,
        rr=2.0,
        net_rr=1.6,
        spread_pct=1.0,
        tick_age_s=0.1,
    )
    alternative = SimpleNamespace(
        symbol=PE_25300,
        entry_price=80.0,
        stop_loss=70.0,
        target=100.0,
        rr=2.0,
        net_rr=1.6,
        spread_pct=1.0,
        tick_age_s=0.1,
    )
    runner._trade_candidate_selector.select_ranked_candidates = lambda **kw: [
        original,
        alternative,
    ]
    runner._select_capital_eligible_candidate = lambda **kw: (
        alternative,
        {
            PE_25350: {"reason": "minimum_lot_risk_unaffordable"},
            PE_25300: {"reason": "affordable"},
        },
    )
    runner._candidate_replacement_contract_guard = lambda **kw: (
        "expiry_mismatch" if failure == "contract" else None,
        {},
    )
    runner._ensure_symbol_execution_ready_result = lambda symbol, **kw: SimpleNamespace(
        allowed=failure != "quote" or symbol != PE_25300,
        reason="quote_stale",
        details={},
    )

    result = _submit_armed_pe(runner, signal)

    assert not result.accepted
    assert result.reason == "candidate_replacement_changed", result
    assert result.details["replacement_blocker"] == (
        "quote_not_tradable" if failure == "quote" else "expiry_mismatch"
    )
    assert not runner._order_manager.plans
