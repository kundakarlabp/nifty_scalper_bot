from __future__ import annotations

from types import SimpleNamespace

from nifty_scalper_bot.core.app import (
    _gate_runner_symbol_add,
    _history_lookback_minutes,
    _symbol_history_requirement,
)


class _IndicatorEngine:
    def __init__(self, history_by_symbol: dict[str, int]) -> None:
        self._history_by_symbol = history_by_symbol

    def get_history(self, symbol: str):
        return [object()] * int(self._history_by_symbol.get(symbol, 0))


class _Runner:
    def __init__(self, required: int = 50) -> None:
        self._required_candles = required
        self._history_by_symbol: dict[str, int] = {}
        self._indicator_engine = _IndicatorEngine(self._history_by_symbol)
        self.added: list[str] = []

    def add_symbol(self, sym: str) -> None:
        self.added.append(sym)


class _Mdm:
    def __init__(self, bars_by_symbol: dict[str, int], required: int = 50) -> None:
        self._min_required_bars = required
        self._bars_by_symbol = bars_by_symbol

    def get_ohlc_bars(self, sym: str):
        return [object()] * int(self._bars_by_symbol.get(sym, 0))


def _ctx(runner: _Runner, mdm: _Mdm) -> SimpleNamespace:
    return SimpleNamespace(
        strategy_runner=runner,
        market_data_manager=mdm,
        data_hub=None,
    )


def test_startup_runner_add_gate_resolved_and_unresolved() -> None:
    runner = _Runner(required=55)
    mdm = _Mdm({"NSE:NIFTY": 80, "NFO:NIFTY24500CE": 20}, required=60)
    ctx = _ctx(runner, mdm)
    pending: set[str] = set()

    token_map = {"NSE:NIFTY": 256265, "NFO:NIFTY24500CE": 1234}
    unresolved: list[str] = []
    for sym in ["NSE:NIFTY", "NFO:NIFTY24500CE", "NFO:NIFTY24500PE"]:
        tok = token_map.get(sym)
        if not tok:
            unresolved.append(sym)
            continue
        _gate_runner_symbol_add(ctx, sym, pending)

    assert runner.added == ["NSE:NIFTY"]
    assert "NFO:NIFTY24500CE" in pending
    assert unresolved == ["NFO:NIFTY24500PE"]


def test_active_basket_deferred_add_then_single_promotion() -> None:
    symbol = "NFO:NIFTY24600CE"
    runner = _Runner(required=50)
    mdm = _Mdm({symbol: 30}, required=50)
    ctx = _ctx(runner, mdm)
    pending: set[str] = set()

    assert _gate_runner_symbol_add(ctx, symbol, pending) is False
    assert runner.added == []
    assert symbol in pending

    mdm._bars_by_symbol[symbol] = 75
    runner._history_by_symbol[symbol] = 75
    assert _gate_runner_symbol_add(ctx, symbol, pending) is True
    assert runner.added == [symbol]
    assert symbol not in pending


def test_symbol_history_requirement_uses_max_threshold() -> None:
    runner = _Runner(required=75)
    mdm = _Mdm({}, required=60)
    ctx = _ctx(runner, mdm)
    assert _symbol_history_requirement(ctx) == 75


def test_history_fetch_lookback_grows_with_requirement() -> None:
    assert _history_lookback_minutes(50) == 180
    assert _history_lookback_minutes(240) > 240
    assert _history_lookback_minutes(500) > _history_lookback_minutes(240)


def test_empty_snapshot_is_not_runner_hydration_evidence() -> None:
    symbol = "NSE:NIFTY"
    runner = _Runner()
    mdm = _Mdm({})
    mdm.get_symbol_snapshot = lambda _symbol: SimpleNamespace(ltp=None, tick_age_s=None)
    ctx = _ctx(runner, mdm)
    pending: set[str] = set()

    assert not _gate_runner_symbol_add(
        ctx, symbol, pending, token=256265, source="dynamic_universe"
    )
    assert pending == {symbol}
    assert not runner.added

    mdm.get_symbol_snapshot = lambda _symbol: SimpleNamespace(
        ltp=24_000, tick_age_s=0.0
    )
    assert _gate_runner_symbol_add(
        ctx, symbol, pending, token=256265, source="dynamic_universe"
    )
    assert runner.added == [symbol]
    assert not pending


def test_runner_declining_admission_leaves_symbol_pending() -> None:
    symbol = "NFO:NIFTY24600CE"
    runner = _Runner()
    runner._history_by_symbol[symbol] = 75
    runner.add_symbol = lambda _symbol: False
    ctx = _ctx(runner, _Mdm({symbol: 75}))
    pending: set[str] = set()

    assert not _gate_runner_symbol_add(ctx, symbol, pending, token=1234)
    assert pending == {symbol}


def test_retry_requires_token_and_both_histories_then_adds_once() -> None:
    from nifty_scalper_bot.core.app import _retry_pending_runner_symbols

    symbol = "NFO:NIFTY24600CE"
    unresolved = "NFO:NIFTY24600PE"
    runner = _Runner()
    mdm = _Mdm({symbol: 30, unresolved: 75})
    ctx = _ctx(runner, mdm)
    runner._history_by_symbol.update({symbol: 75, unresolved: 75})
    pending = {symbol, unresolved}
    token_map = {symbol: 1234}

    _retry_pending_runner_symbols(ctx, pending, token_map)
    assert pending == {symbol, unresolved}
    assert not runner.added

    mdm._bars_by_symbol[symbol] = 75
    _retry_pending_runner_symbols(ctx, pending, token_map)
    _retry_pending_runner_symbols(ctx, pending, token_map)

    assert runner.added == [symbol]
    assert pending == {unresolved}


def test_cold_startup_context_subscribes_without_reporting_quote_ready(caplog) -> None:
    symbol = "NSE:NIFTY"
    runner = _Runner()
    mdm = _Mdm({})
    mdm.get_symbol_snapshot = lambda _symbol: SimpleNamespace(ltp=None, tick_age_s=None)
    pending: set[str] = set()
    with caplog.at_level("INFO"):
        assert _gate_runner_symbol_add(_ctx(runner, mdm), symbol, pending, token=256265)
    assert runner.added == [symbol]
    assert "reason=context_subscribed_awaiting_data" in caplog.text
    assert "quote_ready_history_pending" not in caplog.text


def test_gate_does_not_hydrate_twice_after_canonical_sync(monkeypatch) -> None:
    from unittest.mock import Mock

    from nifty_scalper_bot.core import app

    symbol = "NFO:NIFTY24600CE"
    runner = _Runner()
    runner.sync_history_from_mdm = Mock()
    runner._hydrate_from_mdm_cache = Mock()
    sync = Mock(return_value={"runner_after": 75})
    monkeypatch.setattr(app, "sync_symbol_history_to_runner", sync)
    pending: set[str] = set()

    assert _gate_runner_symbol_add(
        _ctx(runner, _Mdm({symbol: 75})), symbol, pending, token=1234
    )
    sync.assert_called_once()
    runner._hydrate_from_mdm_cache.assert_not_called()
    assert runner.added == [symbol]
