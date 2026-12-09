from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from time import time
from types import SimpleNamespace

import pytest

from nifty_scalper_bot.execution import (
    market_aware_profit_extension as profit_extension,
)
from nifty_scalper_bot.execution.market_aware_profit_extension import (
    ContinuationDecision,
    assess_continuation,
    extend_final_target_if_supported,
    tighten_market_aware_floor,
)
from nifty_scalper_bot.execution.ownership import BoundBracketManager
from nifty_scalper_bot.execution.runtime_bracket_manager import RuntimeBracketManager

SYMBOL = "NFO:NIFTY2681124500CE"
FUTURE = "NFO:NIFTY26AUGFUT"


class FakeMarketData:
    def __init__(self, *, strong: bool = True) -> None:
        self.strong = strong
        self.quotes = {
            SYMBOL: {
                "symbol": SYMBOL,
                "ltp": 120.0,
                "bid": 119.8,
                "ask": 120.1,
                "volume": 180_000 if strong else 40_000,
                "oi": 145_000 if strong else 80_000,
                "iv": 0.24 if strong else 0.16,
            },
            "NSE:NIFTY": {
                "symbol": "NSE:NIFTY",
                "ltp": 24_720.0 if strong else 24_610.0,
            },
            FUTURE: {
                "symbol": FUTURE,
                "ltp": 24_755.0 if strong else 24_620.0,
                "received_at": time(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "timestamp_source": "exchange_timestamp",
                "source_timestamp_valid": True,
            },
            "NFO:NIFTY2681124500PE": {
                "symbol": "NFO:NIFTY2681124500PE",
                "ltp": 88.0,
                "oi": 210_000 if strong else 70_000,
            },
        }

    def get_quote(self, symbol: str, allow_pull: bool = False):
        del allow_pull
        return self.quotes.get(symbol)

    def get_oi(self, symbol: str):
        quote = self.quotes.get(symbol) or {}
        return quote.get("oi")

    def get_iv(self, symbol: str):
        quote = self.quotes.get(symbol) or {}
        return quote.get("iv")

    def get_greeks(self, symbol: str):
        if symbol == SYMBOL:
            return {"delta": 0.57, "gamma": 0.014, "theta": -0.21}
        return None

    def get_active_contract_basket(self):
        return {
            "spot_symbol": "NSE:NIFTY",
            "futures_symbol": FUTURE,
            "selected_ce": SYMBOL,
            "selected_pe": "NFO:NIFTY2681124500PE",
            "option_symbols": [SYMBOL, "NFO:NIFTY2681124500PE"],
        }


class FakeIndicatorEngine:
    def __init__(self, *, strong: bool = True) -> None:
        self.strong = strong

    def get_history(self, symbol: str, count=None, *, field="close"):
        if symbol != FUTURE or field != "bars":
            return []
        now = datetime.now(timezone.utc)
        bars = [
            {
                "timestamp": now - timedelta(minutes=21 - i),
                "volume": 500_000.0,
                "is_complete": True,
                "is_provisional": False,
            }
            for i in range(20)
        ]
        bars.append(
            {
                "timestamp": now - timedelta(minutes=1),
                "volume": 920_000.0 if self.strong else 310_000.0,
                "is_complete": True,
                "is_provisional": False,
            }
        )
        return bars[-count:] if count is not None else bars

    def get_indicators(self, symbol: str, names):
        del names
        if symbol == SYMBOL:
            return {
                "exchange_vwap": 113.0 if self.strong else 123.0,
                "ema_fast": 116.0 if self.strong else 114.0,
                "ema_slow": 112.0 if self.strong else 118.0,
                "adx": 28.0 if self.strong else 13.0,
                "atr": 3.0,
                "volume": 180_000 if self.strong else 40_000,
                "avg_volume": 90_000,
            }
        if symbol == "NSE:NIFTY":
            return {
                "ltp": 24_720.0 if self.strong else 24_610.0,
                "exchange_vwap": 24_665.0,
                "ema_fast": 24_700.0 if self.strong else 24_635.0,
                "ema_slow": 24_670.0 if self.strong else 24_680.0,
                "adx": 27.0 if self.strong else 14.0,
                "volume": 1_800_000 if self.strong else 700_000,
                "avg_volume": 1_000_000,
                "regime": "TREND_UP" if self.strong else "CHOPPY",
            }
        if symbol == FUTURE:
            return {
                "ltp": 24_755.0 if self.strong else 24_620.0,
                "exchange_vwap": 24_690.0,
                "ema_fast": 24_735.0 if self.strong else 24_640.0,
                "ema_slow": 24_700.0 if self.strong else 24_690.0,
                "adx": 29.0 if self.strong else 13.0,
                "volume": 920_000 if self.strong else 310_000,
                "avg_volume": 500_000,
                "futures_volume_ratio": 1.84 if self.strong else 0.62,
                "regime": "TREND_UP" if self.strong else "CHOPPY",
            }
        return {}


class FakeManager:
    def __init__(self, *, strong: bool = True) -> None:
        self._market_data = FakeMarketData(strong=strong)
        self._indicator_engine = FakeIndicatorEngine(strong=strong)
        self._recent_ticks = {
            SYMBOL: (
                [112.0, 114.0, 116.0, 118.0, 120.0]
                if strong
                else [122.0, 121.5, 121.0, 120.5, 120.0]
            )
        }
        self.saved = 0

    def _breakeven_cost_per_unit(self, bracket):
        del bracket
        return 0.8

    def save_state(self):
        self.saved += 1


def _bracket(*, protected: bool = True, quantity: int = 65):
    return SimpleNamespace(
        bracket_id="entry-1",
        entry_order_id="entry-1",
        trade_lifecycle_id="entry-1",
        symbol=SYMBOL,
        side="BUY",
        quantity=quantity,
        remaining_quantity=quantity,
        entry_price=100.0,
        initial_sl_trigger_price=90.0,
        sl_trigger_price=106.0 if protected else 94.0,
        tp_trigger_price=118.0,
        highest_ltp=120.0,
        lowest_ltp=100.0,
        last_ltp=120.0,
        tp_levels=[],
        trailing_config={},
        trade_provenance={
            "profit_extension_entry_oi": 100_000.0,
            "profit_extension_entry_iv": 0.20,
            "profit_extension_entry_volume": 90_000.0,
            "profit_extension_entry_chain_pcr": 1.0,
        },
        updated_at=0.0,
    )


def _final_tp_action():
    return {
        "decision": "EXIT_TARGET",
        "type": "FINAL_TP",
        "price": 120.0,
        "qty": 65,
        "reason": "HARD_TP_BREACH",
    }


def test_strong_continuation_meets_structural_extension_contract(monkeypatch):
    decision = assess_continuation(FakeManager(strong=True), _bracket(), 120.0)

    assert isinstance(decision, ContinuationDecision)
    assert decision.extend is True
    assert decision.critical_block is False
    assert decision.evidence_count >= 4
    assert "premium_momentum" in decision.positive
    assert "underlying_vwap_alignment" in decision.positive


def test_weak_continuation_does_not_extend(monkeypatch):
    decision = assess_continuation(FakeManager(strong=False), _bracket(), 120.0)

    assert decision.extend is False
    assert decision.extend is False
    assert decision.negative


def test_extension_requires_already_protected_profit_floor(monkeypatch):
    manager = FakeManager(strong=True)
    bracket = _bracket(protected=False)

    result = extend_final_target_if_supported(
        manager,
        bracket,
        120.0,
        _final_tp_action(),
    )

    assert result is not None
    assert result["type"] == "FINAL_TP"
    assert bracket.tp_trigger_price == 118.0
    assert bracket.sl_trigger_price == 94.0


def test_strong_continuation_extends_target_and_never_weakens_stop(monkeypatch):
    monkeypatch.setenv("PROFIT_EXTENSION_STEP_R", "0.75")
    monkeypatch.setenv("PROFIT_EXTENSION_MAX_R", "4.0")
    monkeypatch.setenv("PROFIT_EXTENSION_LOCK_FRACTION", "0.50")
    manager = FakeManager(strong=True)
    bracket = _bracket(protected=True)
    old_sl = bracket.sl_trigger_price
    old_tp = bracket.tp_trigger_price

    result = extend_final_target_if_supported(
        manager,
        bracket,
        120.0,
        _final_tp_action(),
    )

    assert result is None
    assert bracket.tp_trigger_price > old_tp
    assert bracket.sl_trigger_price >= old_sl
    assert bracket.sl_trigger_price < 120.0
    assert bracket.trade_provenance["profit_extension_count"] == 1
    assert manager.saved == 1


def test_one_lot_winner_can_extend_without_fractional_tp1(monkeypatch):
    manager = FakeManager(strong=True)
    bracket = _bracket(quantity=65)

    result = extend_final_target_if_supported(
        manager,
        bracket,
        120.0,
        _final_tp_action(),
    )

    assert result is None
    assert bracket.tp_levels == []
    assert bracket.remaining_quantity == 65
    assert bracket.tp_trigger_price > 118.0


def test_extension_is_bounded_by_max_r(monkeypatch):
    monkeypatch.setenv("PROFIT_EXTENSION_STEP_R", "1.0")
    monkeypatch.setenv("PROFIT_EXTENSION_MAX_R", "2.25")
    manager = FakeManager(strong=True)
    bracket = _bracket()
    bracket.tp_trigger_price = 121.5

    result = extend_final_target_if_supported(
        manager,
        bracket,
        122.0,
        {**_final_tp_action(), "price": 122.0},
    )

    assert result is None
    assert bracket.tp_trigger_price == pytest.approx(122.5)

    second = extend_final_target_if_supported(
        manager,
        bracket,
        123.0,
        {**_final_tp_action(), "price": 123.0},
    )
    assert second is not None
    assert second["type"] == "FINAL_TP"
    assert bracket.tp_trigger_price == pytest.approx(122.5)


def test_weak_market_can_only_tighten_existing_profit_floor(monkeypatch):
    monkeypatch.setenv("PROFIT_WEAK_LOCK_FRACTION", "0.65")
    manager = FakeManager(strong=False)
    bracket = _bracket(protected=True)
    bracket.highest_ltp = 120.0
    old_sl = bracket.sl_trigger_price

    changed = tighten_market_aware_floor(manager, bracket, 120.0)

    assert changed is True
    assert bracket.sl_trigger_price >= old_sl
    assert bracket.sl_trigger_price < 120.0


def test_market_aware_tightening_never_acts_before_one_r(monkeypatch):
    manager = FakeManager(strong=False)
    bracket = _bracket(protected=True)
    bracket.highest_ltp = 108.0
    bracket.last_ltp = 108.0
    old_sl = bracket.sl_trigger_price

    changed = tighten_market_aware_floor(manager, bracket, 108.0)

    assert changed is False
    assert bracket.sl_trigger_price == old_sl


def test_native_exit_hook_never_overrides_hard_stop_or_partial_tp(monkeypatch):
    manager = object.__new__(BoundBracketManager)
    bracket = _bracket()
    calls = []

    def hard_stop(_self, _bracket, _ltp, *, committed_sl=None):
        calls.append(committed_sl)
        return {"decision": "EXIT_STOP", "type": "SL", "reason": "HARD_SL_BREACH"}

    monkeypatch.setattr(RuntimeBracketManager, "_evaluate_exit_fast", hard_stop)
    action = BoundBracketManager._evaluate_exit_fast(
        manager,
        bracket,
        89.0,
        committed_sl=90.0,
    )
    assert action is not None and action["type"] == "SL"
    assert calls == [90.0]

    def partial(_self, _bracket, _ltp, *, committed_sl=None):
        del committed_sl
        return {"decision": "EXIT_TARGET", "type": "PARTIAL_TP", "reason": "TP1 Hit"}

    monkeypatch.setattr(RuntimeBracketManager, "_evaluate_exit_fast", partial)
    action = BoundBracketManager._evaluate_exit_fast(
        manager,
        bracket,
        110.0,
        committed_sl=106.0,
    )
    assert action is not None and action["type"] == "PARTIAL_TP"


def test_native_fill_hook_captures_baseline_after_confirmed_activation(monkeypatch):
    manager = object.__new__(BoundBracketManager)
    bracket = _bracket()
    bracket.entry_confirmed = True
    calls = []

    monkeypatch.setattr(
        RuntimeBracketManager,
        "confirm_entry_fill",
        lambda _self, _order_id, _fill_price, _filled_qty=None: "parent-result",
    )
    monkeypatch.setattr(
        BoundBracketManager,
        "get_bracket",
        lambda _self, _order_id: bracket,
    )
    monkeypatch.setattr(
        BoundBracketManager,
        "save_state",
        lambda _self: calls.append("saved"),
    )
    monkeypatch.setattr(
        profit_extension,
        "capture_entry_market_baseline",
        lambda _manager, _bracket: calls.append("captured") or True,
    )

    result = BoundBracketManager.confirm_entry_fill(manager, "entry-1", 100.0, 65)

    assert result == "parent-result"
    assert calls == ["captured", "saved"]


def test_market_aware_hooks_are_owned_explicitly_by_bound_manager():
    assert "_evaluate_exit_fast" in BoundBracketManager.__dict__
    assert "_apply_trailing_math" in BoundBracketManager.__dict__
    assert "confirm_entry_fill" in BoundBracketManager.__dict__
    assert not hasattr(BoundBracketManager, "_market_aware_profit_extension_installed")


def test_market_aware_profit_floor_reprices_exchange_stop() -> None:
    manager = FakeManager(strong=False)
    bracket = _bracket(protected=True)
    bracket.highest_ltp = 120.0
    calls = []
    manager._sync_exchange_protective_stop = (
        lambda target: calls.append(target.sl_trigger_price) or True
    )

    assert tighten_market_aware_floor(manager, bracket, 120.0) is True

    assert calls == [bracket.sl_trigger_price]


def test_target_extension_requires_broker_profit_stop() -> None:
    manager = FakeManager(strong=True)
    bracket = _bracket(protected=True)
    bracket.exchange_stop_order_id = "broker-stop-1"
    bracket.exchange_stop_trigger_price = 94.0
    before = bracket.tp_trigger_price

    result = extend_final_target_if_supported(
        manager, bracket, 120.0, _final_tp_action()
    )

    assert result is not None
    assert result["type"] == "FINAL_TP"
    assert bracket.tp_trigger_price == before


def test_target_extension_accepts_matching_broker_profit_protection() -> None:
    manager = FakeManager(strong=True)
    bracket = _bracket(protected=True)
    bracket.exchange_stop_order_id = "broker-stop-1"
    bracket.exchange_stop_trigger_price = 106.0

    result = extend_final_target_if_supported(
        manager, bracket, 120.0, _final_tp_action()
    )

    assert result is None
    assert bracket.tp_trigger_price > 118.0


@pytest.mark.parametrize(
    "fault",
    ("no_stop", "pending_modify", "undercovered", "overcovered"),
)
def test_live_target_extension_requires_verified_full_position_stop(fault):
    manager = FakeManager(strong=True)
    manager._is_live_execution = lambda: True
    bracket = _bracket(protected=True)
    bracket.exchange_stop_order_id = "broker-stop-1"
    bracket.exchange_stop_trigger_price = 106.0
    bracket.exchange_stop_quantity = 65
    bracket.exchange_stop_degraded_reason = None
    if fault == "no_stop":
        bracket.exchange_stop_order_id = None
    elif fault == "pending_modify":
        bracket.exchange_stop_degraded_reason = "broker_stop_modify_unverified"
    elif fault == "undercovered":
        bracket.exchange_stop_quantity = 40
    else:
        bracket.exchange_stop_quantity = 80

    action = extend_final_target_if_supported(
        manager, bracket, 120.0, _final_tp_action()
    )

    assert action is not None and action["type"] == "FINAL_TP"
    assert bracket.tp_trigger_price == 118.0
    assert bracket.sl_trigger_price == 106.0


def test_live_target_extension_retains_final_exit_if_ratchet_is_unverified(
    monkeypatch,
):
    manager = FakeManager(strong=True)
    manager._is_live_execution = lambda: True
    bracket = _bracket(protected=True)
    bracket.exchange_stop_order_id = "broker-stop-1"
    bracket.exchange_stop_trigger_price = 106.0
    bracket.exchange_stop_quantity = 65
    bracket.exchange_stop_degraded_reason = None
    monkeypatch.setattr(
        profit_extension,
        "_cached_assessment",
        lambda *_args: ContinuationDecision(
            extend=True,
            evidence_count=4,
            positive=("futures_volume",),
            negative=(),
            critical_block=False,
            snapshot={},
        ),
    )
    calls = []

    def submit_unverified(stop):
        calls.append(stop.sl_trigger_price)
        stop.exchange_stop_degraded_reason = "broker_stop_trigger_mismatch"
        return False

    manager._sync_exchange_protective_stop = submit_unverified
    action = extend_final_target_if_supported(
        manager, bracket, 120.0, _final_tp_action()
    )

    assert calls and calls[0] > 106.0
    assert action is not None and action["type"] == "FINAL_TP"
    assert bracket.tp_trigger_price == 118.0


def test_live_target_extension_requires_new_floor_broker_proof(monkeypatch):
    manager = FakeManager(strong=True)
    manager._is_live_execution = lambda: True
    bracket = _bracket(protected=True)
    bracket.exchange_stop_order_id = "broker-stop-1"
    bracket.exchange_stop_trigger_price = 106.0
    bracket.exchange_stop_quantity = 65
    bracket.exchange_stop_degraded_reason = None
    monkeypatch.setattr(
        profit_extension,
        "_cached_assessment",
        lambda *_args: ContinuationDecision(
            extend=True,
            evidence_count=4,
            positive=("futures_volume",),
            negative=(),
            critical_block=False,
            snapshot={},
        ),
    )
    manager._sync_exchange_protective_stop = lambda _stop: False

    result = extend_final_target_if_supported(
        manager, bracket, 120.0, _final_tp_action()
    )

    assert result is not None and result["type"] == "FINAL_TP"
    assert bracket.exchange_stop_trigger_price == 106.0
    assert bracket.tp_trigger_price == 118.0


def test_live_target_extension_allows_newly_confirmed_profit_floor(monkeypatch):
    manager = FakeManager(strong=True)
    manager._is_live_execution = lambda: True
    bracket = _bracket(protected=True)
    bracket.exchange_stop_order_id = "broker-stop-1"
    bracket.exchange_stop_trigger_price = 106.0
    bracket.exchange_stop_quantity = 65
    bracket.exchange_stop_degraded_reason = None
    monkeypatch.setattr(
        profit_extension,
        "_cached_assessment",
        lambda *_args: ContinuationDecision(
            extend=True,
            evidence_count=4,
            positive=("futures_volume",),
            negative=(),
            critical_block=False,
            snapshot={},
        ),
    )

    def confirm_amend(stop):
        stop.exchange_stop_trigger_price = stop.sl_trigger_price
        stop.exchange_stop_degraded_reason = None
        return True

    manager._sync_exchange_protective_stop = confirm_amend
    result = extend_final_target_if_supported(
        manager, bracket, 120.0, _final_tp_action()
    )

    assert result is None
    assert bracket.tp_trigger_price > 118.0
    assert bracket.exchange_stop_trigger_price >= 110.0


def _adaptive_market(manager, *, bid=115.0, quantity=65, spread=0.2, age=0.0):
    from time import time

    quote = manager._market_data.quotes[SYMBOL]
    quote.update(
        {
            "bid": bid,
            "ask": bid + spread,
            "ltp": bid + 0.05,
            "depth": {"buy": [{"price": bid, "quantity": quantity}]},
            "received_at": time() - age,
        }
    )
    live_probe = getattr(manager, "_is_live_execution", None)
    if callable(live_probe) and live_probe():
        # LIVE book evidence must have verified exchange event time as well
        # as the separate current reception timestamp.
        quote["timestamp"] = (
            datetime.now(timezone.utc) - timedelta(seconds=age)
        ).isoformat()
        quote["timestamp_source"] = "exchange_timestamp"
        quote["source_timestamp_valid"] = True
        if not hasattr(manager, "_exit_quotes"):
            manager._exit_quotes = {SYMBOL: (bid, bid + spread, time())}
    return quote


def test_adaptive_profit_defaults_to_live_broker_only(monkeypatch):
    monkeypatch.delenv("ADAPTIVE_PROFIT_LOCK_ENABLED", raising=False)
    manager = FakeManager(strong=True)

    assert not profit_extension.adaptive_profit_lock_enabled(manager)
    manager._is_live_execution = lambda: False
    assert not profit_extension.adaptive_profit_lock_enabled(manager)
    manager._is_live_execution = lambda: True
    assert profit_extension.adaptive_profit_lock_enabled(manager)


def test_live_adaptive_operator_kill_switch_preserves_legacy_path(monkeypatch):
    manager = FakeManager(strong=True)
    manager._is_live_execution = lambda: True

    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "false")
    assert not profit_extension.adaptive_profit_lock_enabled(manager)
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    assert profit_extension.adaptive_profit_lock_enabled(manager)


def test_live_adaptive_default_requires_real_exchange_protection(monkeypatch):
    monkeypatch.delenv("ADAPTIVE_PROFIT_LOCK_ENABLED", raising=False)
    manager = FakeManager(strong=True)
    manager._is_live_execution = lambda: True
    bracket = _bracket(protected=False)
    _adaptive_market(manager, bid=115)

    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    assert bracket.sl_trigger_price == 94.0
    bracket.exchange_stop_order_id = "broker-stop-1"
    bracket.exchange_stop_trigger_price = 94.0
    bracket.exchange_stop_quantity = 65
    assert profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    assert bracket.sl_trigger_price > 94.0


def test_adaptive_lock_opt_in_preserves_existing_trailing(monkeypatch):
    monkeypatch.delenv("ADAPTIVE_PROFIT_LOCK_ENABLED", raising=False)
    manager = FakeManager(strong=False)
    bracket = _bracket(protected=False)
    _adaptive_market(manager)
    before = bracket.sl_trigger_price

    assert profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115) is False
    assert bracket.sl_trigger_price == before


def test_adaptive_lock_protects_cost_and_fixed_points_before_one_r(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    monkeypatch.setenv("ADAPTIVE_PROFIT_MIN_POINTS", "1.0")
    monkeypatch.setenv("ADAPTIVE_PROFIT_SLIPPAGE_POINTS", "0.5")
    manager = FakeManager(strong=True)
    bracket = _bracket(protected=False)
    quote = _adaptive_market(manager, bid=107.0)

    assert profit_extension.tighten_adaptive_profit_lock(manager, bracket, 107)
    assert bracket.sl_trigger_price >= 102.3
    assert bracket.sl_trigger_price < quote["bid"]
    assert bracket.sl_trigger_price > 94


def test_adaptive_lock_uses_independent_continuation_families(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    strong = FakeManager(strong=True)
    weak = FakeManager(strong=False)
    strong_bracket = _bracket(protected=False)
    weak_bracket = _bracket(protected=False)
    _adaptive_market(strong, bid=115)
    weak_quote = _adaptive_market(weak, bid=115)

    assert profit_extension.tighten_adaptive_profit_lock(strong, strong_bracket, 115)
    profit_extension.tighten_adaptive_profit_lock(weak, weak_bracket, 115)
    weak_bracket._profit_extension_assessed_mono = 0.0
    weak_quote["received_at"] += 0.1
    profit_extension.tighten_adaptive_profit_lock(weak, weak_bracket, 115)
    assert weak_bracket.sl_trigger_price > strong_bracket.sl_trigger_price
    assert weak_bracket.sl_trigger_price <= 114.5


@pytest.mark.parametrize("invalid", ["stale", "missing_depth", "small_qty", "wide"])
def test_adaptive_lock_skips_unexecutable_or_stale_quotes(monkeypatch, invalid):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=False)
    bracket = _bracket(protected=False)
    quote = _adaptive_market(manager)
    if invalid == "stale":
        quote["received_at"] -= 25
    elif invalid == "missing_depth":
        quote.pop("depth")
    elif invalid == "small_qty":
        quote["depth"]["buy"][0]["quantity"] = 20
    elif invalid == "wide":
        quote["ask"] = quote["bid"] + 5

    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    assert bracket.sl_trigger_price == 94.0


@pytest.mark.parametrize("invalid_clock", ["future", "nan", "inf", "future_iso"])
def test_adaptive_lock_rejects_noncausal_or_nonfinite_quote_clock(
    monkeypatch, invalid_clock
):
    from datetime import datetime, timedelta, timezone
    from time import time

    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=True)
    bracket = _bracket(protected=False)
    quote = _adaptive_market(manager, bid=115.0)
    if invalid_clock == "future":
        quote["received_at"] = time() + 120.0
    elif invalid_clock == "nan":
        quote["received_at"] = float("nan")
    elif invalid_clock == "inf":
        quote["received_at"] = float("inf")
    else:
        quote["received_at"] = (
            datetime.now(timezone.utc) + timedelta(seconds=120)
        ).isoformat()

    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115.0)
    assert bracket.sl_trigger_price == 94.0


def test_adaptive_lock_never_reuses_one_quote_as_multiple_confirmations(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=False)
    bracket = _bracket(protected=False)
    quote = _adaptive_market(manager, bid=115)
    profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    first_stop = bracket.sl_trigger_price
    assert profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115) is False
    assert bracket.sl_trigger_price == first_stop

    quote["received_at"] += 0.1
    profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    assert bracket.sl_trigger_price >= first_stop


def test_adaptive_lock_defers_when_exchange_stop_is_unverified(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=False)
    bracket = _bracket(protected=False)
    bracket.exchange_stop_degraded_reason = (
        "broker_stop_status_unverified:MODIFY PENDING"
    )
    _adaptive_market(manager)
    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    assert bracket.sl_trigger_price == 94.0


def test_adaptive_lock_respects_regime_and_original_entry_context(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=True)
    baseline = _bracket(protected=False)
    degraded = _bracket(protected=False)
    degraded.trade_provenance["direction_contract"] = {"passed": False}
    _adaptive_market(manager)
    profit_extension.tighten_adaptive_profit_lock(manager, baseline, 115)
    profit_extension.tighten_adaptive_profit_lock(manager, degraded, 115)
    degraded._profit_extension_assessed_mono = 0.0
    quote = manager._market_data.quotes[SYMBOL]
    quote["received_at"] += 0.1
    profit_extension.tighten_adaptive_profit_lock(manager, degraded, 115)
    assert degraded.sl_trigger_price > baseline.sl_trigger_price


def test_adaptive_live_mode_requires_existing_exchange_protection(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=True)
    manager._is_live_execution = lambda: True
    bracket = _bracket(protected=False)
    _adaptive_market(manager)

    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    assert bracket.sl_trigger_price == 94.0

    bracket.exchange_stop_order_id = "protected-stop-1"
    bracket.exchange_stop_trigger_price = 94.0
    bracket.exchange_stop_quantity = 65
    assert profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    assert bracket.sl_trigger_price > 94.0
    assert "virtual_stop" in bracket.trade_provenance["adaptive_profit_lock"]


def test_adaptive_ignores_disabled_trailing_and_missing_initial_risk(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=True)
    _adaptive_market(manager)
    disabled = _bracket(protected=False)
    disabled.trailing_enabled = False
    assert not profit_extension.tighten_adaptive_profit_lock(manager, disabled, 115)
    assert disabled.sl_trigger_price == 94.0

    missing = _bracket(protected=False)
    missing.initial_sl_trigger_price = 0
    assert not profit_extension.tighten_adaptive_profit_lock(manager, missing, 115)
    assert missing.sl_trigger_price == 94.0


def test_adaptive_rejects_contradictory_top_of_book_quote(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=True)
    bracket = _bracket(protected=False)
    quote = _adaptive_market(manager)
    quote["bid"] = 140.0
    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    assert bracket.sl_trigger_price == 94.0


def test_adaptive_requires_verified_positive_cost_evidence(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=True)
    manager._breakeven_cost_per_unit = lambda _bracket: 0.0
    bracket = _bracket(protected=False)
    _adaptive_market(manager, bid=115)
    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    assert bracket.sl_trigger_price == 94.0


def test_adaptive_atr_does_not_silently_override_strong_giveback(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=True)
    bracket = _bracket(protected=False)
    bracket.trailing_config["_adaptive_profit_state"] = "STRONG"
    _adaptive_market(manager, bid=115)
    strong = ContinuationDecision(
        extend=True,
        evidence_count=5,
        positive=(
            "premium_momentum",
            "underlying_vwap_alignment",
            "futures_volume_confirmation",
        ),
        negative=(),
        critical_block=False,
        snapshot={"regime": "TREND_UP", "futures_volume_verified": True},
    )
    monkeypatch.setattr(profit_extension, "assess_continuation", lambda *_: strong)
    quote = manager._market_data.quotes[SYMBOL]
    profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    quote["received_at"] += 0.1
    profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    # 40% of a 15-point MFE = 6 points. ATR=3 must widen, not
    # silently convert it into a 60%-plus lock via high - ATR.
    assert bracket.sl_trigger_price <= 106.5


def test_adaptive_does_not_confirm_state_from_cached_market_assessment(
    monkeypatch,
):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=True)
    bracket = _bracket(protected=False)
    quote = _adaptive_market(manager, bid=115)
    evaluations = []
    normal = ContinuationDecision(
        extend=False,
        evidence_count=4,
        positive=(),
        negative=(),
        critical_block=False,
        snapshot={"regime": "UNKNOWN"},
    )
    monkeypatch.setattr(
        profit_extension,
        "assess_continuation",
        lambda *_: evaluations.append(1) or normal,
    )
    profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    assert len(evaluations) == 1
    assert bracket.trailing_config["_adaptive_profit_pending_count"] == 1
    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    assert len(evaluations) == 1
    quote["received_at"] += 0.1
    profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    assert len(evaluations) == 1
    bracket._profit_extension_assessed_mono = 0.0
    quote["received_at"] += 0.1
    profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    assert len(evaluations) == 2


@pytest.mark.parametrize(
    ("second_evidence", "futures_verified", "expected_stalled"),
    [
        ("premium_volume_fade", False, False),
        ("futures_volume_fade", False, False),
        ("futures_volume_fade", True, True),
        ("underlying_direction_conflict", False, True),
    ],
)
def test_adaptive_peak_age_requires_deterioration_before_tightening(
    monkeypatch, second_evidence, futures_verified, expected_stalled
):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    monkeypatch.setenv("ADAPTIVE_PROFIT_STALL_SECONDS", "8")
    manager = FakeManager(strong=False)
    bracket = _bracket(protected=False)
    quote = _adaptive_market(manager, bid=115)
    clock = [1000.0]
    monkeypatch.setattr(profit_extension.time, "monotonic", lambda: clock[0])
    weakening = ContinuationDecision(
        extend=False,
        evidence_count=5,
        positive=(),
        negative=("premium_momentum_reversal", second_evidence),
        critical_block=False,
        snapshot={
            "regime": "RANGE",
            "futures_volume_verified": futures_verified,
        },
    )
    monkeypatch.setattr(profit_extension, "assess_continuation", lambda *_: weakening)
    profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115)
    initial = bracket.sl_trigger_price
    quote["bid"] = 113.5
    quote["ask"] = 113.7
    quote["ltp"] = 113.55
    quote["depth"]["buy"][0]["price"] = 113.5
    quote["received_at"] += 0.1
    clock[0] += 9
    profit_extension.tighten_adaptive_profit_lock(manager, bracket, 113.55)
    assert bracket.trailing_config["_adaptive_profit_peak_age_seconds"] >= 8
    assert bracket.sl_trigger_price > initial
    assert bracket.sl_trigger_price < 113.5
    trace = bracket.trade_provenance["adaptive_profit_lock"]
    assert trace["stalled"] is expected_stalled
    assert trace["retention"] == (0.75 if expected_stalled else 0.65)


def test_legacy_fallback_coalesces_only_its_own_trailing_proposals(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "false")
    manager = object.__new__(BoundBracketManager)
    manager._trail_sync_context = threading.local()
    bracket = SimpleNamespace(
        symbol=SYMBOL,
        last_ltp=115.0,
        sl_trigger_price=101.0,
    )
    calls = []

    def canonical(owner, target):
        target.sl_trigger_price = 103
        owner._sync_exchange_protective_stop(target)
        return True

    def market(owner, target, _ltp):
        target.sl_trigger_price = 105
        owner._sync_exchange_protective_stop(target)
        return True

    monkeypatch.setattr(RuntimeBracketManager, "_apply_trailing_math", canonical)
    monkeypatch.setattr(
        RuntimeBracketManager,
        "_sync_exchange_protective_stop",
        lambda _self, target: calls.append(target.sl_trigger_price) or True,
    )
    monkeypatch.setattr(profit_extension, "tighten_market_aware_floor", market)
    monkeypatch.setattr(
        profit_extension,
        "tighten_adaptive_profit_lock",
        lambda *_: (_ for _ in ()).throw(
            AssertionError("adaptive must not compete with the legacy owner")
        ),
    )
    assert manager._apply_trailing_math(bracket)
    assert calls == [105]


def test_adaptive_owner_never_runs_canonical_optional_tiers(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = object.__new__(BoundBracketManager)
    manager._trail_sync_context = threading.local()
    bracket = SimpleNamespace(symbol=SYMBOL, last_ltp=115.0, sl_trigger_price=101.0)
    calls = []
    monkeypatch.setattr(
        RuntimeBracketManager,
        "_apply_trailing_math",
        lambda *_: (_ for _ in ()).throw(
            AssertionError("canonical tier must not pre-tighten the adaptive policy")
        ),
    )
    monkeypatch.setattr(
        profit_extension,
        "tighten_market_aware_floor",
        lambda *_: (_ for _ in ()).throw(
            AssertionError("legacy market floor must not compete with adaptive")
        ),
    )

    def adaptive(owner, target, _ltp):
        target.sl_trigger_price = 105.0
        owner._sync_exchange_protective_stop(target)
        return True

    monkeypatch.setattr(profit_extension, "tighten_adaptive_profit_lock", adaptive)
    monkeypatch.setattr(
        RuntimeBracketManager,
        "_sync_exchange_protective_stop",
        lambda _self, target: calls.append(target.sl_trigger_price) or True,
    )
    assert manager._apply_trailing_math(bracket)
    assert calls == [105.0]


def test_adaptive_missing_quote_does_not_revert_to_ltponly_trailing(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = object.__new__(BoundBracketManager)
    manager._trail_sync_context = threading.local()
    bracket = SimpleNamespace(symbol=SYMBOL, last_ltp=115.0, sl_trigger_price=101.0)
    calls = []
    monkeypatch.setattr(
        RuntimeBracketManager,
        "_apply_trailing_math",
        lambda *_: (_ for _ in ()).throw(
            AssertionError("stale/absent bid must not invoke an LTP fallback")
        ),
    )
    monkeypatch.setattr(
        profit_extension, "tighten_adaptive_profit_lock", lambda *_: False
    )
    monkeypatch.setattr(
        RuntimeBracketManager,
        "_sync_exchange_protective_stop",
        lambda *_: calls.append("modify") or True,
    )
    assert not manager._apply_trailing_math(bracket)
    assert bracket.sl_trigger_price == 101.0
    assert not calls


def test_exchange_sync_coalescer_is_thread_scoped(monkeypatch):
    manager = object.__new__(BoundBracketManager)
    manager._trail_sync_context = threading.local()
    bracket = SimpleNamespace(symbol=SYMBOL, last_ltp=115.0, sl_trigger_price=101.0)
    other = SimpleNamespace(symbol=SYMBOL, last_ltp=115.0, sl_trigger_price=90.0)
    calls = []
    monkeypatch.setattr(
        RuntimeBracketManager,
        "_sync_exchange_protective_stop",
        lambda _self, target: calls.append(target.sl_trigger_price) or True,
    )

    def canonical(owner, target):
        owner._sync_exchange_protective_stop(target)
        owner._sync_exchange_protective_stop(other)
        return True

    monkeypatch.setattr(RuntimeBracketManager, "_apply_trailing_math", canonical)
    monkeypatch.setattr(
        profit_extension, "tighten_market_aware_floor", lambda *_: False
    )
    monkeypatch.setattr(
        profit_extension, "tighten_adaptive_profit_lock", lambda *_: False
    )
    assert manager._apply_trailing_math(bracket)
    assert calls == [90.0, 101.0]


def test_adaptive_enabled_skips_competing_legacy_market_stop(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = object.__new__(BoundBracketManager)
    manager._trail_sync_context = threading.local()
    bracket = SimpleNamespace(
        symbol=SYMBOL,
        last_ltp=115.0,
        sl_trigger_price=101.0,
    )
    calls = []
    monkeypatch.setattr(RuntimeBracketManager, "_apply_trailing_math", lambda *_: False)
    monkeypatch.setattr(
        profit_extension,
        "tighten_market_aware_floor",
        lambda *_: (_ for _ in ()).throw(
            AssertionError("legacy market stop is not allowed in adaptive mode")
        ),
    )

    def adaptive(owner, target, _ltp):
        target.sl_trigger_price = 105
        owner._sync_exchange_protective_stop(target)
        return True

    monkeypatch.setattr(profit_extension, "tighten_adaptive_profit_lock", adaptive)
    monkeypatch.setattr(
        RuntimeBracketManager,
        "_sync_exchange_protective_stop",
        lambda _self, target: calls.append(target.sl_trigger_price) or True,
    )
    assert manager._apply_trailing_math(bracket)
    assert calls == [105]


def test_strategy_aware_adaptive_classification_preserves_vwap_thesis():
    decision = ContinuationDecision(
        extend=False,
        evidence_count=4,
        positive=(
            "premium_momentum",
            "underlying_vwap_alignment",
            "futures_volume_confirmation",
        ),
        negative=(),
        critical_block=False,
        snapshot={"regime": "RANGE", "futures_volume_verified": True},
    )
    vwap = _bracket()
    vwap.trade_provenance["strategy_name"] = "VWAPPro"
    vwap.trade_provenance["setup_name"] = "session_vwap_reentry_live"
    smc = _bracket()
    smc.trade_provenance["strategy_name"] = "SMC"
    reversal = _bracket()
    reversal.trade_provenance["setup_name"] = "failed_breakout_reversal"
    assert profit_extension._adaptive_continuation_state(decision, vwap) == "NORMAL"
    assert profit_extension._adaptive_continuation_state(decision, smc) == "WEAK"
    assert profit_extension._adaptive_continuation_state(decision, reversal) == "NORMAL"


def test_strong_requires_fresh_independent_futures_activity():
    bracket = _bracket()
    bracket.trade_provenance["strategy_name"] = "SMC"
    base = {
        "premium_momentum",
        "premium_volume_expansion",
        "underlying_vwap_alignment",
    }
    case = ContinuationDecision(
        extend=False,
        evidence_count=6,
        positive=tuple(sorted(base)),
        negative=(),
        critical_block=False,
        snapshot={"regime": "TREND_UP", "futures_volume_verified": True},
    )
    assert profit_extension._adaptive_continuation_state(case, bracket) == "NORMAL"
    # Futures volume on its own cannot overrule an out-of-date futures quote.
    stale = ContinuationDecision(
        extend=False,
        evidence_count=7,
        positive=tuple(sorted(base | {"futures_volume_confirmation"})),
        negative=(),
        critical_block=False,
        snapshot={"regime": "TREND_UP", "futures_volume_verified": False},
    )
    assert profit_extension._adaptive_continuation_state(stale, bracket) == "NORMAL"
    fresh = ContinuationDecision(
        extend=False,
        evidence_count=7,
        positive=stale.positive,
        negative=(),
        critical_block=False,
        snapshot={"regime": "TREND_UP", "futures_volume_verified": True},
    )
    assert profit_extension._adaptive_continuation_state(fresh, bracket) == "STRONG"


def test_stale_futures_volume_cannot_count_as_independent_activity():
    manager = FakeManager(strong=True)
    manager._market_data.quotes[FUTURE]["received_at"] = time() - 30
    decision = assess_continuation(manager, _bracket(), 120.0)
    assert decision.snapshot["futures_volume_verified"] is False
    assert "futures_volume_confirmation" not in decision.positive
    assert decision.extend is False


def test_vwap_reversion_keeps_original_final_target():
    manager = FakeManager(strong=True)
    bracket = _bracket()
    bracket.trade_provenance["strategy_name"] = "VWAPPro"
    bracket.trade_provenance["setup_name"] = "session_vwap_reentry_live"
    before = bracket.tp_trigger_price
    action = extend_final_target_if_supported(
        manager, bracket, 120.0, _final_tp_action()
    )
    assert action is not None and action["type"] == "FINAL_TP"
    assert bracket.tp_trigger_price == before


def test_full_cost_model_overrides_capped_breakeven_estimate():
    from nifty_scalper_bot.risk.cost_model import estimate_round_trip_cost

    manager = FakeManager(strong=True)
    manager._breakeven_cost_per_unit = lambda _bracket: 0.10
    bracket = _bracket()
    quote = _adaptive_market(manager, bid=115.0)
    expected = estimate_round_trip_cost(
        entry_price=bracket.entry_price,
        exit_price=quote["bid"],
        quantity=bracket.remaining_quantity,
    ).cost_per_unit
    cost = profit_extension._adaptive_cost_per_unit(manager, bracket, quote["bid"])
    assert cost is not None and cost >= expected


def test_live_adaptive_refuses_unconfirmed_or_undersized_broker_stop(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=True)
    manager._is_live_execution = lambda: True
    bracket = _bracket(protected=False)
    _adaptive_market(manager, bid=115.0)
    bracket.exchange_stop_order_id = "stop-1"
    bracket.exchange_stop_quantity = 65
    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115.0)
    bracket.exchange_stop_trigger_price = 94.0
    bracket.exchange_stop_quantity = 20
    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115.0)
    bracket.exchange_stop_quantity = 65
    assert profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115.0)
    evidence = bracket.trade_provenance["adaptive_profit_lock"]
    assert evidence["broker_recorded_stop"] == 94.0
    assert evidence["broker_orderbook_confirmed_stop"] is None
    assert evidence["estimated_net_at_virtual_trigger_points"] > 0
    assert evidence["estimated_net_at_recorded_trigger_points"] < 0
    assert evidence["estimated_net_at_confirmed_trigger_points"] is None


def test_completed_futures_volume_cannot_be_replaced_by_provisional_spike():
    manager = FakeManager(strong=True)
    history = manager._indicator_engine.get_history(FUTURE, count=22, field="bars")
    # A huge provisional tick is not a completed-volume confirmation.
    history[-1]["volume"] = 9_000_000
    history[-1]["is_complete"] = False
    history[-1]["is_provisional"] = True
    manager._indicator_engine.get_history = lambda *_args, **_kwargs: history
    ratio, bar_age = profit_extension._verified_futures_volume_ratio(
        manager, FUTURE, manager._market_data.quotes[FUTURE]
    )
    assert bar_age is not None
    assert ratio == pytest.approx(1.0)


@pytest.mark.parametrize(
    "bad_clock",
    ["missing", "unverified", "old_exchange", "future_exchange", "old_receive"],
)
def test_futures_activity_requires_fresh_verified_exchange_and_receive_time(
    bad_clock,
):
    manager = FakeManager(strong=True)
    quote = manager._market_data.quotes[FUTURE]
    if bad_clock == "missing":
        quote.pop("timestamp", None)
        quote.pop("timestamp_source", None)
        quote.pop("source_timestamp_valid", None)
    elif bad_clock == "unverified":
        quote["source_timestamp_valid"] = False
    elif bad_clock in {"old_exchange", "future_exchange"}:
        delta = -30 if bad_clock == "old_exchange" else 30
        quote["timestamp"] = (
            datetime.now(timezone.utc) + timedelta(seconds=delta)
        ).isoformat()
    else:
        quote["received_at"] = time() - 30

    ratio, bar_age = profit_extension._verified_futures_volume_ratio(
        manager, FUTURE, quote
    )
    assert ratio is None
    assert bar_age is None
    decision = assess_continuation(manager, _bracket(), 120.0)
    assert decision.snapshot["futures_volume_verified"] is False
    assert "futures_volume_confirmation" not in decision.positive


def test_old_completed_futures_bar_does_not_authorize_strong_continuation():
    manager = FakeManager(strong=True)
    history = manager._indicator_engine.get_history(FUTURE, count=22, field="bars")
    for bar in history:
        bar["timestamp"] -= timedelta(minutes=10)
    manager._indicator_engine.get_history = lambda *_args, **_kwargs: history
    ratio, age = profit_extension._verified_futures_volume_ratio(
        manager, FUTURE, manager._market_data.quotes[FUTURE]
    )
    assert ratio is None
    assert age is not None and age > 150
    assessment = assess_continuation(manager, _bracket(), 120.0)
    assert assessment.snapshot["futures_volume_verified"] is False
    assert "futures_volume_confirmation" not in assessment.positive


def test_vwappro_continuation_is_not_misclassified_as_mean_reversion():
    bracket = _bracket()
    bracket.trade_provenance["strategy_name"] = "VWAPPro"
    bracket.trade_provenance["setup_name"] = "vwap_continuation"
    assert profit_extension._exit_strategy_family(bracket) == "TREND_CONTINUATION"
    positive = (
        "premium_momentum",
        "underlying_vwap_alignment",
        "futures_volume_confirmation",
    )
    decision = ContinuationDecision(
        extend=True,
        evidence_count=5,
        positive=positive,
        negative=(),
        critical_block=False,
        snapshot={"regime": "TREND_UP", "futures_volume_verified": True},
    )
    assert profit_extension._adaptive_continuation_state(decision, bracket) == "STRONG"
    manager = FakeManager(strong=True)
    extension = extend_final_target_if_supported(
        manager, bracket, 120.0, _final_tp_action()
    )
    assert extension is None
    assert bracket.tp_trigger_price > 118.0


def test_simple_vwap_reclaim_keeps_reversion_target_without_trend_proof():
    bracket = _bracket()
    bracket.trade_provenance["strategy"] = "VWAPPro"
    bracket.trade_provenance["setup_name"] = "vwap_reclaim"
    assert profit_extension._exit_strategy_family(bracket) == "VWAP_RECLAIM"
    manager = FakeManager(strong=True)
    original_target = bracket.tp_trigger_price
    action = extend_final_target_if_supported(
        manager, bracket, 120.0, _final_tp_action()
    )
    assert action is not None and action["type"] == "FINAL_TP"
    assert bracket.tp_trigger_price == original_target


def test_futures_volume_cannot_use_previous_sessions_as_baseline():
    manager = FakeManager(strong=True)
    bars = manager._indicator_engine.get_history(FUTURE, count=22, field="bars")
    # Only the final candle belongs to the current market session.
    for bar in bars[:-1]:
        bar["timestamp"] -= timedelta(days=1)
    manager._indicator_engine.get_history = lambda *_args, **_kwargs: bars
    ratio, bar_age = profit_extension._verified_futures_volume_ratio(
        manager, FUTURE, manager._market_data.quotes[FUTURE]
    )
    assert ratio is None
    assert bar_age is not None and bar_age <= 150


def test_unknown_entry_setup_cannot_claim_strong_trend_permission():
    bracket = _bracket()
    decision = ContinuationDecision(
        extend=True,
        evidence_count=7,
        positive=(
            "premium_momentum",
            "underlying_vwap_alignment",
            "futures_volume_confirmation",
        ),
        negative=(),
        critical_block=False,
        snapshot={"regime": "TREND_UP", "futures_volume_verified": True},
    )
    assert profit_extension._exit_strategy_family(bracket) == "UNCLASSIFIED"
    assert profit_extension._adaptive_continuation_state(decision, bracket) == "NORMAL"


def test_adaptive_skip_trace_names_undersized_depth_without_relaxing_stop(
    monkeypatch,
):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=True)
    manager._exit_quotes = {SYMBOL: (115.0, 115.2, time())}
    bracket = _bracket(protected=False)
    _adaptive_market(manager, bid=115.0, quantity=20)

    lines = []

    def capture_warning(format_string, *args, **_kwargs):
        if format_string.startswith("ADAPTIVE_PROFIT_LOCK_SKIP"):
            lines.append(format_string % args)

    monkeypatch.setattr(profit_extension.LOGGER, "warning", capture_warning)
    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115.0)
    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115.0)

    assert len(lines) == 1
    assert "reason=full_size_quote_unqualified" in lines[0]
    assert "top_bid_qty=20.0 required_qty=65" in lines[0]
    assert "top_bid_quantity_sufficient=False" in lines[0]
    assert bracket.trailing_config["_adaptive_skip_reasons"] == {
        "full_size_quote_unqualified:undersized_top_bid": 1
    }
    assert bracket.trailing_config["_adaptive_last_skip_bid"] == 115.0
    assert bracket.sl_trigger_price == 94.0


def test_adaptive_skip_trace_distinguishes_exchange_from_receive_age(
    monkeypatch,
):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=True)
    manager._exit_quotes = {SYMBOL: (115.0, 115.2, time())}
    bracket = _bracket(protected=False)
    quote = _adaptive_market(manager, bid=115.0, quantity=65)
    quote["exchange_timestamp"] = time() - 120.0
    lines = []

    def capture_warning(format_string, *args, **_kwargs):
        if format_string.startswith("ADAPTIVE_PROFIT_LOCK_SKIP"):
            lines.append(format_string % args)

    monkeypatch.setattr(profit_extension.LOGGER, "warning", capture_warning)
    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115.0)

    assert len(lines) == 1
    assert "reason=full_size_quote_unqualified" in lines[0]
    # The sufficient TOP quantity cannot prove fresh whole-lot execution.
    assert "top_bid_quantity_sufficient=True" in lines[0]
    assert "full_size_bid_proven" not in lines[0]
    assert "received_age_s=" in lines[0]
    assert bracket.sl_trigger_price == 94.0


@pytest.mark.parametrize("evidence", ["unmatched_bid", "ltp_only"])
def test_adaptive_skip_records_missing_protected_tick_bid_without_trading(
    monkeypatch,
    evidence,
):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=True)
    manager._is_live_execution = lambda: True
    bracket = _bracket(protected=False)
    bracket.exchange_stop_order_id = "stop-1"
    bracket.exchange_stop_trigger_price = 94.0
    bracket.exchange_stop_quantity = 65
    quote = _adaptive_market(manager, bid=115.0)
    manager._exit_quotes = {}
    if evidence == "ltp_only":
        quote.pop("bid")

    messages = []

    def capture_warning(fmt, *args, **_kwargs):
        if fmt.startswith("ADAPTIVE_PROFIT_LOCK_SKIP"):
            messages.append(fmt % args)

    monkeypatch.setattr(profit_extension.LOGGER, "warning", capture_warning)

    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115.0)
    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115.0)
    assert len(messages) == 1
    assert "protected_tick_bid_missing" in messages[0]
    assert bracket.sl_trigger_price == 94.0
    assert bracket.trailing_config["_adaptive_last_skip_evidence_source"] == (
        "unmatched_book_bid"
        if evidence == "unmatched_bid"
        else "ltp_only_not_executable"
    )
    if evidence == "ltp_only":
        assert bracket.trailing_config["_adaptive_last_skip_bid"] is None
        assert "observed_bid=None" in messages[0]
    else:
        assert bracket.trailing_config["_adaptive_last_skip_bid"] == 115.0


def _ready_verified_tier_fallback(*, bid=107.0, depth_qty=65):
    """Live broker-free bracket with genuine current full-size book evidence."""
    manager = FakeManager(strong=True)
    manager._is_live_execution = lambda: True
    manager._trail_activation_r = lambda _bracket: 0.60
    manager._calculate_tiered_trailing_sl = (
        lambda **kwargs: kwargs["bracket"].entry_price + 0.8
    )
    manager._is_trail_candidate_allowed = (
        lambda bracket, candidate, price: bracket.sl_trigger_price < candidate < price
    )
    syncs = []
    manager._sync_exchange_protective_stop = (
        lambda bracket: syncs.append(bracket.sl_trigger_price) or True
    )
    bracket = _bracket(protected=False)
    bracket.active = True
    bracket.entry_confirmed = True
    bracket.entry_status = "ACTIVE"
    bracket.trailing_enabled = True
    bracket.trail_revision = 0
    bracket.exchange_stop_order_id = "broker-stop"
    bracket.exchange_stop_trigger_price = 94.0
    bracket.exchange_stop_quantity = 65
    bracket.exchange_stop_degraded_reason = None
    quote = _adaptive_market(manager, bid=bid, quantity=depth_qty)
    manager._exit_quotes = {SYMBOL: (bid, bid + 0.2, time())}
    return manager, bracket, quote, syncs


def test_verified_tier_fallback_ratchets_only_on_full_lot_bid(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "false")
    monkeypatch.setenv("VERIFIED_TIER_FALLBACK_ENABLED", "true")
    manager, bracket, _quote, syncs = _ready_verified_tier_fallback()
    assert profit_extension.tighten_verified_tier_fallback(manager, bracket, 107)
    assert bracket.sl_trigger_price >= 102.0
    assert bracket.sl_trigger_price < 107
    assert bracket.trail_revision == 1
    assert syncs == [bracket.sl_trigger_price]


@pytest.mark.parametrize(
    "failure",
    [
        "depth_small",
        "depth_missing",
        "old_exchange",
        "wide_spread",
        "unmatched_tick",
        "no_cached_tick",
        "broker_stop_missing",
        "broker_stop_undersized",
        "broker_stop_degraded",
        "missing_cost",
    ],
)
def test_live_verified_tiers_refuse_unverified_profit_protection(monkeypatch, failure):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "false")
    monkeypatch.setenv("VERIFIED_TIER_FALLBACK_ENABLED", "true")
    manager, bracket, quote, syncs = _ready_verified_tier_fallback()
    if failure == "depth_small":
        quote["depth"]["buy"][0]["quantity"] = 10
    elif failure == "depth_missing":
        quote.pop("depth")
    elif failure == "old_exchange":
        quote["exchange_timestamp"] = time() - 30
        quote["timestamp"] = (
            datetime.now(timezone.utc) - timedelta(seconds=30)
        ).isoformat()
    elif failure == "wide_spread":
        quote["ask"] = quote["bid"] + 5.0
    elif failure == "unmatched_tick":
        manager._exit_quotes[SYMBOL] = (106.0, 107.2, time())
    elif failure == "no_cached_tick":
        manager._exit_quotes.clear()
    elif failure == "broker_stop_missing":
        bracket.exchange_stop_order_id = None
    elif failure == "broker_stop_undersized":
        bracket.exchange_stop_quantity = 20
    elif failure == "broker_stop_degraded":
        bracket.exchange_stop_degraded_reason = "broker_stop_unverified"
    elif failure == "missing_cost":
        manager._breakeven_cost_per_unit = lambda _bracket: 0.0

    assert not profit_extension.tighten_verified_tier_fallback(manager, bracket, 120.0)
    assert bracket.sl_trigger_price == 94.0
    assert bracket.trail_revision == 0
    assert not syncs


def test_live_verified_tiers_reject_ltp_only_peak_even_if_tier_threshold_crossed(
    monkeypatch,
):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "false")
    monkeypatch.setenv("VERIFIED_TIER_FALLBACK_ENABLED", "true")
    manager, bracket, quote, syncs = _ready_verified_tier_fallback(bid=105.0)
    bracket.last_ltp = 125.0
    bracket.highest_ltp = 125.0
    quote["ltp"] = 125.0
    assert not profit_extension.tighten_verified_tier_fallback(manager, bracket, 125.0)
    assert bracket.sl_trigger_price == 94.0
    assert not syncs


def test_raised_stop_candidate_validator_must_fail_closed():
    manager, bracket, _quote, syncs = _ready_verified_tier_fallback()

    def broken_validator(*_args):
        raise RuntimeError("validation unavailable")

    manager._is_trail_candidate_allowed = broken_validator
    assert not profit_extension._ratchet_stop(
        manager, bracket, 102.5, 107.0, reason="validator_test"
    )
    assert bracket.sl_trigger_price == 94.0
    assert not syncs


def test_live_adaptive_noop_keeps_exclusive_policy_without_fallback(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    monkeypatch.setenv("VERIFIED_TIER_FALLBACK_ENABLED", "true")
    manager, bracket, _quote, _syncs = _ready_verified_tier_fallback()
    # Keep owner dispatch independent of real broker and background workers.
    # FakeManager is sufficient for exercising BoundBracketManager's override.
    calls = []
    monkeypatch.setattr(
        profit_extension,
        "tighten_adaptive_profit_lock",
        lambda *_args: calls.append("adaptive") or False,
    )
    monkeypatch.setattr(
        profit_extension,
        "tighten_verified_tier_fallback",
        lambda *_args: calls.append("verified_tiers") or True,
    )
    owner = object.__new__(BoundBracketManager)
    owner._trail_sync_context = threading.local()
    owner._is_live_execution = lambda: True
    owner._trail_activation_r = lambda _: 0.6
    owner._sync_exchange_protective_stop = lambda _: calls.append("sync")
    bracket.last_ltp = 107.0
    assert not owner._apply_trailing_math(bracket)
    assert calls == ["adaptive"]
    assert bracket.trailing_config["_optional_trail_owner"] == "adaptive_only"
    assert bracket.trailing_config["_optional_trail_eval_count"] == 1


def test_20261120_archived_286_bid_samples_are_not_full_lot_exit_proof(
    monkeypatch,
):
    """Replay all actual saved bids; absent depth must never ratchet LIVE."""
    import json
    from pathlib import Path

    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "false")
    monkeypatch.setenv("VERIFIED_TIER_FALLBACK_ENABLED", "true")
    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "nifty_20261120_smc_option_quote_replay.json"
    )
    data = json.loads(fixture.read_text(encoding="utf-8"))
    samples = data["samples"]
    assert len(samples) == 286
    entry = data["entry_price"]
    risk = entry - data["initial_sl"]
    threshold = entry + 0.60 * risk
    assert sum(row[1] >= threshold for row in samples) >= 12
    assert max(row[1] for row in samples) == pytest.approx(150.30)

    manager, bracket, quote, syncs = _ready_verified_tier_fallback()
    bracket.entry_price = entry
    bracket.initial_sl_trigger_price = data["initial_sl"]
    bracket.sl_trigger_price = data["initial_sl"]
    bracket.exchange_stop_trigger_price = data["initial_sl"]
    # The actual archival recorder captured best bid/ask, not full-lot
    # depth. Do not invent queue quantity, market-time identity or fills.
    for _epoch, bid, ask, _source, _local_stop, _broker_stop in samples:
        quote.update({"bid": bid, "ask": ask, "ltp": bid})
        quote.pop("depth", None)
        quote["received_at"] = time()
        manager._exit_quotes[SYMBOL] = (bid, ask, time())
        assert not profit_extension.tighten_verified_tier_fallback(
            manager, bracket, bid
        )
    assert bracket.sl_trigger_price == data["initial_sl"]
    assert bracket.trail_revision == 0
    assert not syncs


def test_canonical_exchange_timestamp_prevents_raw_naive_utc_misread():
    """The same valid quote must not be rejected as 5.5 hours future."""
    manager, bracket, quote, _syncs = _ready_verified_tier_fallback()
    quote["exchange_timestamp"] = datetime.now().replace(tzinfo=None)
    quote["timestamp"] = datetime.now(timezone.utc).isoformat()
    quote["timestamp_source"] = "exchange_timestamp"
    quote["source_timestamp_valid"] = True

    age = profit_extension._quote_age_seconds(quote)
    assert age is not None and age <= 3.0
    assert profit_extension._adaptive_executable_bid(manager, bracket) is not None


@pytest.mark.parametrize("delta", [-120, 120])
def test_authoritative_exchange_timestamp_rejects_old_or_future_quote(delta):
    """A fresh receive timestamp must never mask stale exchange evidence."""
    manager, bracket, quote, _syncs = _ready_verified_tier_fallback()
    quote["exchange_timestamp"] = datetime.now().replace(tzinfo=None)
    quote["timestamp"] = (
        datetime.now(timezone.utc) + timedelta(seconds=delta)
    ).isoformat()
    quote["timestamp_source"] = "exchange_timestamp"
    quote["source_timestamp_valid"] = True
    quote["received_at"] = time()

    assert profit_extension._adaptive_executable_bid(manager, bracket) is None


@pytest.mark.parametrize("proof", ["ratcheted", "strong", "provenance"])
def test_verified_tiers_never_override_adaptive_continuation_owner(monkeypatch, proof):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    monkeypatch.setenv("VERIFIED_TIER_FALLBACK_ENABLED", "true")
    manager, bracket, _quote, syncs = _ready_verified_tier_fallback()
    if proof == "ratcheted":
        bracket.trailing_config["_adaptive_profit_has_ratcheted"] = True
        bracket.trailing_config["_adaptive_profit_confirmed_order_id"] = "broker-stop"
    elif proof == "strong":
        bracket.trailing_config["_adaptive_profit_state"] = "STRONG"
    else:
        bracket.trade_provenance["adaptive_profit_lock"] = {
            "state": "NORMAL",
            "broker_orderbook_confirmed_stop": 94.0,
        }

    assert not profit_extension.tighten_verified_tier_fallback(manager, bracket, 107.0)
    assert bracket.sl_trigger_price == 94.0
    assert not syncs


def test_explicit_adaptive_disable_preserves_verified_live_tier_fallback(
    monkeypatch,
):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "false")
    monkeypatch.setenv("VERIFIED_TIER_FALLBACK_ENABLED", "true")
    manager, bracket, _quote, syncs = _ready_verified_tier_fallback()
    bracket.trailing_config["_adaptive_profit_has_ratcheted"] = True
    assert profit_extension.tighten_verified_tier_fallback(manager, bracket, 107.0)
    assert bracket.sl_trigger_price > 94.0
    assert len(syncs) == 1


@pytest.mark.parametrize("cache_issue", ["missing", "wrong_bid", "wrong_ask", "stale"])
def test_live_adaptive_cannot_ratchet_from_quote_ahead_of_protection_tick(
    monkeypatch, cache_issue: str
) -> None:
    """A fast MDM cache may advance before the ordered bracket callback."""
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=True)
    manager._is_live_execution = lambda: True
    bracket = _bracket(protected=False)
    bracket.exchange_stop_order_id = "stop-1"
    bracket.exchange_stop_trigger_price = 94.0
    bracket.exchange_stop_quantity = 65
    _adaptive_market(manager, bid=115.0)
    cached = {
        "missing": {},
        "wrong_bid": {SYMBOL: (108.0, 115.2, time())},
        "wrong_ask": {SYMBOL: (115.0, 118.0, time())},
        "stale": {SYMBOL: (115.0, 115.2, time() - 10.0)},
    }
    manager._exit_quotes = cached[cache_issue]

    assert not profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115.0)
    assert bracket.sl_trigger_price == 94.0


def test_adaptive_does_not_discard_changed_book_with_same_second_timestamp(
    monkeypatch,
) -> None:
    """Kite seconds do not uniquely identify two distinct option quote updates."""
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    manager = FakeManager(strong=False)
    bracket = _bracket(protected=False)
    quote = _adaptive_market(manager, bid=115.0)
    timestamp = time()
    quote.pop("received_at", None)
    quote["exchange_timestamp"] = timestamp
    assert profit_extension.tighten_adaptive_profit_lock(manager, bracket, 115.0)
    first = bracket.trailing_config["_adaptive_profit_last_sample"]

    _adaptive_market(manager, bid=116.0)
    quote.pop("received_at", None)
    quote["exchange_timestamp"] = timestamp
    profit_extension.tighten_adaptive_profit_lock(manager, bracket, 116.0)
    assert bracket.trailing_config["_adaptive_profit_last_sample"] != first


def test_unconfirmed_adaptive_virtual_stop_never_invokes_competing_tiers(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    monkeypatch.setenv("VERIFIED_TIER_FALLBACK_ENABLED", "true")
    manager, bracket, _quote, syncs = _ready_verified_tier_fallback()
    bracket.trade_provenance["adaptive_profit_lock"] = {
        "state": "NORMAL",
        "virtual_stop": 95.0,
        "broker_orderbook_confirmed_stop": None,
    }
    bracket.trailing_config["_adaptive_profit_has_ratcheted"] = True

    assert not profit_extension.tighten_verified_tier_fallback(manager, bracket, 107.0)
    assert not syncs
    assert bracket.sl_trigger_price == 94.0


@pytest.mark.parametrize("broken", ["missing", "unverified", "stale", "future"])
def test_live_adaptive_requires_verified_exchange_time_not_fresh_receive(
    broken: str,
):
    manager, bracket, quote, _syncs = _ready_verified_tier_fallback()
    quote["received_at"] = time()
    if broken == "missing":
        quote.pop("timestamp_source", None)
        quote.pop("source_timestamp_valid", None)
        quote.pop("timestamp", None)
        quote["exchange_timestamp"] = None
    elif broken == "unverified":
        quote["source_timestamp_valid"] = False
    elif broken == "stale":
        quote["timestamp"] = (
            datetime.now(timezone.utc) - timedelta(seconds=45)
        ).isoformat()
    else:
        quote["timestamp"] = (
            datetime.now(timezone.utc) + timedelta(seconds=120)
        ).isoformat()

    assert profit_extension._adaptive_executable_bid(manager, bracket) is None
