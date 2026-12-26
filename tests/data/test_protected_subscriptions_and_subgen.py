from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from nifty_scalper_bot.data.market_data_manager import MarketDataManager


class _FakeWebSocket:
    def __init__(self) -> None:
        self.tokens: list[int] = []

    def set_tokens(self, tokens: list[int]) -> bool:
        self.tokens = list(tokens)
        return True

    def tokens_snapshot(self) -> list[int]:
        return list(self.tokens)

    def is_connected(self) -> bool:
        return True


class _FakePositionManager:
    def __init__(
        self,
        *,
        open_symbols: list[str] | None = None,
        pending_symbols: list[str] | None = None,
        quarantined_symbols: list[str] | None = None,
        lock_check_mdm: MarketDataManager | None = None,
    ) -> None:
        self._open = list(open_symbols or [])
        self._pending = list(pending_symbols or [])
        self._quarantined = list(quarantined_symbols or [])
        self._lock_check_mdm = lock_check_mdm
        self.lock_held_during_call: list[str] = []

    def _check_unlocked(self, name: str) -> None:
        mdm = self._lock_check_mdm
        if mdm is None:
            return
        acquired = False

        def probe() -> None:
            nonlocal acquired
            if mdm._lock.acquire(blocking=False):
                acquired = True
                mdm._lock.release()

        t = threading.Thread(target=probe)
        t.start()
        t.join(1.0)
        if not acquired:
            self.lock_held_during_call.append(name)

    def get_open_positions(self) -> list[Any]:
        self._check_unlocked("get_open_positions")
        return [SimpleNamespace(symbol=s, quantity=65) for s in self._open]

    def get_pending_orders(self) -> list[Any]:
        self._check_unlocked("get_pending_orders")
        return [SimpleNamespace(symbol=s, status="OPEN") for s in self._pending]

    def get_quarantined_broker_exposures(self) -> dict[str, dict[str, Any]]:
        self._check_unlocked("get_quarantined_broker_exposures")
        return {s: {"symbol": s, "blocker": "unknown_order"} for s in self._quarantined}


def _basket(ce: str, ce_tok: int, pe: str, pe_tok: int) -> dict[str, object]:
    fut = "NFO:NIFTY26DECFUT"
    fut_tok = 90001
    spot = "NSE:NIFTY"
    spot_tok = 256265
    return {
        "spot_symbol": spot,
        "spot_token": spot_tok,
        "futures_symbol": fut,
        "futures_token": fut_tok,
        "selected_ce": ce,
        "selected_pe": pe,
        "selected_ce_token": ce_tok,
        "selected_pe_token": pe_tok,
        "option_symbols": [ce, pe],
        "option_tokens": [ce_tok, pe_tok],
        "all_symbols": [spot, fut, ce, pe],
        "all_tokens": [spot_tok, fut_tok, ce_tok, pe_tok],
        "token_by_symbol": {
            spot: spot_tok,
            fut: fut_tok,
            ce: ce_tok,
            pe: pe_tok,
        },
        "symbol_by_token": {
            spot_tok: spot,
            fut_tok: fut,
            ce_tok: ce,
            pe_tok: pe,
        },
        "atm_strike": 24500,
    }


def _seed_protected_universe(
    mdm: MarketDataManager,
) -> tuple[dict[str, int], _FakePositionManager]:
    protected = {
        "NFO:NIFTY26DEC24200CE": 1001,  # MDM _open_position_symbols
        "NFO:NIFTY26DEC24250CE": 1002,  # MDM _active_bracket_symbols
        "NFO:NIFTY26DEC24300PE": 1003,  # PM get_pending_orders()
        "NFO:NIFTY26DEC24350PE": 1004,  # PM get_quarantined_broker_exposures()
        "NFO:NIFTY26DEC24400CE": 1005,  # PM get_open_positions()
    }
    for sym, tok in protected.items():
        mdm.register_symbol(sym, tok)
        mdm._desired_tokens.add(tok)
    mdm.set_open_position_symbols(["NFO:NIFTY26DEC24200CE"])
    mdm.set_active_bracket_symbols(["NFO:NIFTY26DEC24250CE"])
    pm = _FakePositionManager(
        open_symbols=["NFO:NIFTY26DEC24400CE"],
        pending_symbols=["NFO:NIFTY26DEC24300PE"],
        quarantined_symbols=["NFO:NIFTY26DEC24350PE"],
        lock_check_mdm=mdm,
    )
    mdm.set_position_manager(pm)
    return protected, pm


def _ws_tick(
    mdm: MarketDataManager, symbol: str, token: int, ltp: float = 100.0
) -> None:
    mdm._emit_tick(
        symbol,
        {
            "symbol": symbol,
            "instrument_token": token,
            "ltp": ltp,
            "bid": ltp - 0.5,
            "ask": ltp + 0.5,
            "depth_available": True,
            "timestamp": time.time(),
        },
        source="ws",
    )


def test_basket_rotation_preserves_full_protected_universe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_ACTIVE_OPTION_SYMBOLS", "2")
    ws = _FakeWebSocket()
    mdm = MarketDataManager(kite=None, websocket=ws)
    protected, pm = _seed_protected_universe(mdm)

    new_basket = _basket("NFO:NIFTY26DEC24500CE", 2001, "NFO:NIFTY26DEC24500PE", 2002)
    mdm.set_active_contract_basket(new_basket)

    desired = set(mdm.desired_tokens_snapshot())
    for sym, tok in protected.items():
        assert tok in desired, f"protected token dropped for {sym}"
        assert tok in ws.tokens, f"protected token removed from WS for {sym}"
        assert mdm.current_live_token(sym) == tok, f"forward map wiped for {sym}"
        assert mdm._symbol_by_token.get(tok) == sym, f"reverse map wiped for {sym}"
        assert mdm._token_to_symbol.get(tok) == sym, f"reverse map wiped for {sym}"
    assert {2001, 2002}.issubset(desired)
    assert pm.lock_held_during_call == []


def test_reconcile_active_subscriptions_preserves_full_protected_universe() -> None:
    ws = _FakeWebSocket()
    mdm = MarketDataManager(kite=None, websocket=ws)
    protected, pm = _seed_protected_universe(mdm)
    ws.set_tokens(sorted(protected.values()))

    result = mdm.reconcile_active_subscriptions({256265, 90001, 2001})

    desired = set(mdm.desired_tokens_snapshot())
    for sym, tok in protected.items():
        assert tok in desired, f"reconcile dropped {sym}"
        assert tok in ws.tokens, f"reconcile dropped WS token for {sym}"
        assert mdm.current_live_token(sym) == tok
    assert result["protected_tokens_retained"] == len(protected)
    assert pm.lock_held_during_call == []


def test_remove_symbol_token_mapping_preserves_protected_canonical_mapping() -> None:
    mdm = MarketDataManager(kite=None, websocket=_FakeWebSocket())
    protected, _ = _seed_protected_universe(mdm)

    for sym, tok in protected.items():
        mdm._remove_symbol_token_mapping(token=tok, reason="basket_rotation")
        assert mdm.current_live_token(sym) == tok
        assert mdm._symbol_by_token.get(tok) == sym
        assert mdm._token_to_symbol.get(tok) == sym


def test_basket_commit_and_reconcile_initialize_verified_subgen() -> None:
    ws = _FakeWebSocket()
    mdm = MarketDataManager(kite=None, websocket=ws)
    ce, ce_tok = "NFO:NIFTY26DEC24500CE", 2001
    pe, pe_tok = "NFO:NIFTY26DEC24500PE", 2002

    mdm.set_active_contract_basket(_basket(ce, ce_tok, pe, pe_tok))

    for sym, tok in ((ce, ce_tok), (pe, pe_tok)):
        gen = mdm._symbol_subscription_generation.get(sym)
        assert gen is not None and gen > 0, f"missing sub_gen for {sym}"
        assert mdm._symbol_token_generation.get(sym) == (tok, gen)

    # Corrupt token-generation binding -> reconcile must advance/repair it.
    old_gen = mdm._symbol_subscription_generation[ce]
    mdm._symbol_token_generation[ce] = (99999, old_gen)
    mdm.reconcile_active_subscriptions({256265, 90001, ce_tok, pe_tok})
    repaired_gen = mdm._symbol_subscription_generation[ce]
    assert repaired_gen > old_gen
    assert mdm._symbol_token_generation[ce] == (ce_tok, repaired_gen)

    # Conflicting reverse-only mapping must NOT fabricate sub_gen.
    bogus_sym = "NFO:NIFTY26DEC24999CE"
    mdm._symbol_to_token[bogus_sym] = 3001
    mdm._token_by_symbol[bogus_sym] = 3001
    mdm._symbol_by_token[3002] = bogus_sym
    mdm._token_to_symbol[3002] = bogus_sym
    mdm.reconcile_active_subscriptions({256265, 90001, ce_tok, pe_tok, 3002})
    assert bogus_sym not in mdm._symbol_subscription_generation


def test_identical_basket_and_reconcile_keep_healthy_subgen_and_readiness() -> None:
    ws = _FakeWebSocket()
    mdm = MarketDataManager(kite=None, websocket=ws)
    ce, ce_tok = "NFO:NIFTY26DEC24500CE", 2001
    pe, pe_tok = "NFO:NIFTY26DEC24500PE", 2002
    basket = _basket(ce, ce_tok, pe, pe_tok)

    mdm.set_active_contract_basket(basket)
    mdm._dispatched_subscriptions.add(ce_tok)
    mdm._confirmed_subscriptions.add(ce_tok)
    _ws_tick(mdm, ce, ce_tok, 120.0)
    gen = mdm._symbol_subscription_generation[ce]
    first_tick_gen = mdm._symbol_first_tick_generation[ce]
    assert mdm.classify_live_tick_readiness(ce, ce_tok, max_age_s=60.0)["ready"] is True

    mdm.set_active_contract_basket(basket)
    mdm.reconcile_active_subscriptions({256265, 90001, ce_tok, pe_tok})

    assert mdm._symbol_subscription_generation[ce] == gen
    assert mdm._symbol_first_tick_generation[ce] == first_tick_gen
    assert mdm.classify_live_tick_readiness(ce, ce_tok, max_age_s=60.0)["ready"] is True


def test_token_rotation_in_basket_commit_advances_subgen() -> None:
    ws = _FakeWebSocket()
    mdm = MarketDataManager(kite=None, websocket=ws)
    ce, old_tok, new_tok = "NFO:NIFTY26DEC24500CE", 2001, 2099
    pe, pe_tok = "NFO:NIFTY26DEC24500PE", 2002

    mdm.set_active_contract_basket(_basket(ce, old_tok, pe, pe_tok))
    mdm._dispatched_subscriptions.add(old_tok)
    mdm._confirmed_subscriptions.add(old_tok)
    _ws_tick(mdm, ce, old_tok, 120.0)
    old_gen = mdm._symbol_subscription_generation[ce]
    assert mdm.classify_live_tick_readiness(ce, old_tok, max_age_s=60.0)["ready"]

    mdm.set_active_contract_basket(_basket(ce, new_tok, pe, pe_tok))

    new_gen = mdm._symbol_subscription_generation[ce]
    assert new_gen > old_gen
    assert mdm._symbol_token_generation[ce] == (new_tok, new_gen)
    assert (
        mdm.classify_live_tick_readiness(ce, new_tok, max_age_s=60.0)["ready"] is False
    )
    assert (
        mdm.classify_live_tick_readiness(ce, new_tok, max_age_s=60.0)["reason"]
        == "current_generation_tick_pending"
    )


@pytest.mark.parametrize("operation", ["rotation", "reconcile", "mapping_removal"])
@pytest.mark.parametrize("failure", ["exception", "none", "malformed"])
def test_unavailable_position_snapshot_never_drops_existing_protection(
    monkeypatch: pytest.MonkeyPatch, operation: str, failure: str
) -> None:
    ws = _FakeWebSocket()
    mdm = MarketDataManager(kite=None, websocket=ws)
    held, pm = _seed_protected_universe(mdm)
    ws.set_tokens(sorted(held.values()))
    pending_symbol = "NFO:NIFTY26DEC24300PE"
    pending_token = held[pending_symbol]
    old_getter = pm.get_pending_orders

    def unavailable() -> Any:
        if failure == "none":
            return None
        if failure == "malformed":
            return [{}]
        raise RuntimeError("position snapshot unavailable")

    monkeypatch.setattr(pm, "get_pending_orders", unavailable)
    ce, pe = "NFO:NIFTY26DEC24500CE", "NFO:NIFTY26DEC24500PE"
    if operation == "rotation":
        mdm.set_active_contract_basket(_basket(ce, 2001, pe, 2002))
    elif operation == "reconcile":
        mdm.reconcile_active_subscriptions({256265, 90001, 2001, 2002})
    else:
        mdm._remove_symbol_token_mapping(token=pending_token, reason="rotation")
    assert pending_token in mdm.desired_tokens_snapshot()
    assert pending_token in ws.tokens
    assert mdm.current_live_token(pending_symbol) == pending_token

    # A successful authoritative empty pending snapshot permits later pruning.
    monkeypatch.setattr(pm, "get_pending_orders", old_getter)
    pm._pending.clear()
    mdm.reconcile_active_subscriptions({256265, 90001, 2001, 2002})
    assert pending_token not in mdm.desired_tokens_snapshot()
    assert pending_token not in ws.tokens
