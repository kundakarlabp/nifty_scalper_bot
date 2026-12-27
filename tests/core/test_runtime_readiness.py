from types import SimpleNamespace
import pytest
from nifty_scalper_bot.core import app

class Runner:
    def __init__(self):
        self._indicator_engine = SimpleNamespace(get_history=lambda s: self.hist.get(s, []))
        self.hist = {}
    def sync_history_from_mdm(self, sym, *, required_bars, reason, role=None, request_if_short=False):
        self.hist[sym] = [object()] * required_bars
        return SimpleNamespace(runner_bars=required_bars, indicator_bars=required_bars, success=True, failure_reason=None)
    def set_runtime_readiness(self, **kwargs):
        pass

class MDM:
    def __init__(self):
        self.store = {'NSE:NIFTY':[1]}
    def get_ohlc_bars(self, s, limit=None):
        v=self.store.get(s,[])
        return v[-limit:] if limit else v
    def get_symbol_snapshot(self,s):
        return {'ltp':1}
    async def ensure_history(self, sym, **kwargs):
        bars = kwargs.get('target_bars') or kwargs.get('required_bars') or 30
        self.store[sym]=[{'open':1,'high':1,'low':1,'close':1,'volume':1} for _ in range(bars)]
        return SimpleNamespace(minimum_ready=True, target_ready=True, fetched_rows=bars, accepted_rows=bars, failure_reason=None)
    def update_hydration_status(self,s,b):
        pass

@pytest.mark.asyncio
async def test_selected_options_force_hydration_reaches_exec_ready():
    mdm=MDM(); r=Runner()
    ctx=SimpleNamespace(settings=SimpleNamespace(execution_mode='LIVE'),market_data_manager=mdm,strategy_runner=r,broker_client=object(),order_manager=object(),active_trading_universe={'spot_symbol':'NSE:NIFTY','selected_ce':'NFO:CE','selected_pe':'NFO:PE','option_symbols':['NFO:CE','NFO:PE']})
    await app._recompute_and_push_runtime_readiness(ctx, reason='t')
    assert len(mdm.get_ohlc_bars('NFO:CE')) >= 5
    assert len(r.hist.get('NFO:CE', [])) >= 5

@pytest.mark.asyncio
async def test_fresh_basket_selection_overrides_stale_ctx_selected_symbols():
    mdm=MDM(); r=Runner()
    ctx=SimpleNamespace(settings=SimpleNamespace(execution_mode='LIVE'),market_data_manager=mdm,strategy_runner=r,broker_client=object(),order_manager=object(),selected_ce='OLDCE',selected_pe='OLDPE',active_trading_universe={'spot_symbol':'NSE:NIFTY','selected_ce':'NEWCE','selected_pe':'NEWPE','option_symbols':['NEWCE','NEWPE']})
    await app._recompute_and_push_runtime_readiness(ctx, reason='t')
    assert ctx.selected_ce=='NEWCE' and ctx.selected_pe=='NEWPE'


def _indicator_sync_ctx(bars: list[int]) -> SimpleNamespace:
    symbol = "NFO:NIFTY26NOV24900CE"
    return SimpleNamespace(
        strategy_runner=SimpleNamespace(
            _required_candles=30,
            _active_symbols={symbol},
        ),
        indicator_engine=SimpleNamespace(
            has_min_bars=lambda sym, required: sym == symbol and bars[0] >= required,
            get_history=lambda sym: [object()] * bars[0] if sym == symbol else [],
        ),
        data_hub=SimpleNamespace(indicators_ready=False),
        market_regime_manager=SimpleNamespace(indicators_ready=False),
        live_orders_armed=False,
    )


def test_live_indicator_sync_rearms_only_after_real_history_and_hard_readiness(
    monkeypatch,
):
    monkeypatch.setenv("READINESS_OPTION_EVAL_MIN_BARS", "30")
    bars = [25]
    ctx = _indicator_sync_ctx(bars)
    assert app._sync_indicator_readiness(ctx, data_hard_ready=True) is False

    bars[0] = 30
    assert app._sync_indicator_readiness(ctx, data_hard_ready=True) is True
    assert ctx.data_hub.indicators_ready is True
    assert ctx.market_regime_manager.indicators_ready is True
    assert ctx.live_orders_armed is False

    # A failed canonical readiness gate must revoke the global indicator flag.
    assert app._sync_indicator_readiness(ctx, data_hard_ready=False) is False
    assert ctx.data_hub.indicators_ready is False
    assert ctx.market_regime_manager.indicators_ready is False

    # Regressing indicator history also revokes readiness.
    bars[0] = 29
    assert app._sync_indicator_readiness(ctx, data_hard_ready=True) is False


def test_live_indicator_sync_fails_closed_when_runner_missing():
    ctx = SimpleNamespace(
        strategy_runner=None,
        indicator_engine=None,
        data_hub=SimpleNamespace(indicators_ready=True),
    )
    assert app._sync_indicator_readiness(ctx, data_hard_ready=True) is False
    assert ctx.data_hub.indicators_ready is False


def test_option_eval_warmup_does_not_wait_for_unrelated_strategy_minimum(monkeypatch):
    monkeypatch.setenv("READINESS_OPTION_EVAL_MIN_BARS", "5")
    bars = [4]
    ctx = _indicator_sync_ctx(bars)
    assert ctx.strategy_runner._required_candles == 30
    assert app._sync_indicator_readiness(ctx, data_hard_ready=True) is False
    bars[0] = 5
    assert app._sync_indicator_readiness(ctx, data_hard_ready=True) is True
    # Global context/basket hard readiness still owns arming.
    assert ctx.live_orders_armed is False
    assert app._sync_indicator_readiness(ctx, data_hard_ready=False) is False


@pytest.mark.parametrize("configured_floor", ["0", "-5"])
def test_invalid_nonpositive_option_floor_never_marks_empty_history_ready(
    monkeypatch, configured_floor
):
    monkeypatch.setenv("READINESS_OPTION_EVAL_MIN_BARS", configured_floor)
    ctx = _indicator_sync_ctx([0])
    assert app._sync_indicator_readiness(ctx, data_hard_ready=True) is False
    assert ctx.data_hub.indicators_ready is False
    assert ctx.live_orders_armed is False


def test_strategy_specific_warmup_unblocks_live_evaluation_without_arming(monkeypatch):
    from nifty_scalper_bot.core import strategy_live_safety as guard

    monkeypatch.setenv("READINESS_OPTION_EVAL_MIN_BARS", "5")
    monkeypatch.setenv("OPTION_EVAL_MIN_BARS", "5")
    bars = [5]
    ctx = _indicator_sync_ctx(bars)
    manager = SimpleNamespace(
        _data_hub=ctx.data_hub, _indicator_engine=ctx.indicator_engine
    )
    symbol = next(iter(ctx.strategy_runner._active_symbols))
    monkeypatch.setattr(guard, "_is_live", lambda _manager: True)
    monkeypatch.setattr(guard, "_latest_underlying_bar_fresh_block", lambda *_: None)
    monkeypatch.setattr(guard, "_context_fresh_block", lambda *_: None)

    app._sync_indicator_readiness(ctx, data_hard_ready=True)
    assert guard._evaluation_readiness_block(manager, symbol) is None
    assert ctx.live_orders_armed is False

    monkeypatch.setattr(
        guard, "_context_fresh_block", lambda *_: {"reason": "stale_context"}
    )
    assert (
        guard._evaluation_readiness_block(manager, symbol)["reason"] == "stale_context"
    )
    app._sync_indicator_readiness(ctx, data_hard_ready=False)
    assert (
        guard._evaluation_readiness_block(manager, symbol)["reason"]
        == "live_hub_indicators_not_ready"
    )
