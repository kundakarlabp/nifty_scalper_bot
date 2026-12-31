from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

from nifty_scalper_bot.core.strategy_manager import (
    Signal,
    StrategyEvidence,
    StrategyManager,
    _enrich_smc_pre_strategy,
    resolve_canonical_vwap,
    signal_to_evidence,
)


def test_extract_regime_scale_honours_default() -> None:
    manager = StrategyManager([], None, None)
    assert manager._extract_regime_scale({}) == 1.0


def test_record_trade_result_populates_passive_adaptive_statistics() -> None:
    manager = StrategyManager([], None, None)
    manager.record_trade_result("VWAPPro", 125.0, metadata={"regime": "trend"})
    stats = manager._adaptive_store.get_stats("VWAPPro")
    assert stats.win_rate == 1.0
    assert stats.avg_win == 125.0


def _signal(symbol: str, *, metadata: dict) -> Signal:
    return Signal(
        symbol=symbol,
        action="BUY",
        confidence=1.0,
        reason="test",
        quantity=65,
        stop_loss=90.0,
        take_profit=120.0,
        metadata=metadata,
    )


def test_evidence_boundary_stamps_canonical_strategy_identity() -> None:
    evidence = signal_to_evidence(
        _signal(
            "NFO:NIFTY24500CE",
            metadata={
                "setup_pass": True,
                "strategy_key": "wrong",
                "strategy_role": "wrong",
                "signal_family": "wrong",
            },
        ),
        "VWAPPro",
    )
    assert evidence.strategy == "VWAPPro"
    assert evidence.metadata["strategy_key"] == "vwap_pro"
    assert evidence.metadata["strategy_role"] == "trigger"
    assert evidence.metadata["signal_family"] == "reclaim_structure"
    assert evidence.metadata["setup_name"] == "test"


def test_evidence_boundary_prefers_explicit_setup_name() -> None:
    evidence = signal_to_evidence(
        _signal(
            "NFO:NIFTY24500CE",
            metadata={"setup_pass": True, "setup_name": "canonical_setup"},
        ),
        "VWAPPro",
    )
    assert evidence.metadata["setup_name"] == "canonical_setup"


def test_evidence_boundary_uses_taxonomy_for_context_aliases() -> None:
    evidence = signal_to_evidence(
        _signal("NFO:NIFTY24500CE", metadata={"role": "context"}),
        "OrderFlow",
    )
    assert evidence.metadata["strategy_key"] == "order_flow"
    assert evidence.metadata["strategy_role"] == "context"
    assert evidence.metadata["signal_family"] == "directional_context"


def test_contract_side_conflict_is_flagged_for_rejection() -> None:
    evidence = signal_to_evidence(
        _signal(
            "NFO:NIFTY24500CE",
            metadata={"setup_pass": True, "trade_side": "PE"},
        ),
        "ConflictedStrategy",
    )
    assert evidence.metadata["side_conflict"] is True
    assert evidence.metadata["side_from_metadata"] == "PE"
    assert evidence.metadata["no_vote_reason"] == "strategy_contract_side_conflict"


def test_undated_or_stale_context_cannot_confirm_entry() -> None:
    manager = StrategyManager([], None, None)
    current = StrategyEvidence(
        strategy="OrderFlow",
        side="CE",
        reasons=[],
        metadata={"role": "context", "vote_timestamp": time.time()},
    )
    undated = StrategyEvidence(
        strategy="OrderFlow",
        side="CE",
        reasons=[],
        metadata={"role": "context"},
    )
    stale = StrategyEvidence(
        strategy="OrderFlow",
        side="CE",
        reasons=[],
        metadata={"role": "context", "vote_timestamp": time.time() - 600.0},
    )
    assert manager._context_vote_is_timestamped(current) is True
    assert manager._context_vote_is_timestamped(undated) is False
    assert manager._context_vote_is_timestamped(stale) is False


def test_canonical_vwap_prefers_session_over_rolling_and_never_invents_one() -> None:
    assert (
        resolve_canonical_vwap(
            {"vwap": 102.94, "session_vwap": 103.31, "exchange_vwap": 103.45}
        )
        == 103.45
    )
    assert resolve_canonical_vwap({"vwap": 102.94, "session_vwap": 103.31}) == 103.31
    assert resolve_canonical_vwap({"vwap": 102.94}) == 102.94
    assert resolve_canonical_vwap({"current_price": 103.0, "ltp": 103.0}) is None
    assert resolve_canonical_vwap({}) is None


def test_canonical_vwap_rejects_nonfinite_values_before_fallback() -> None:
    assert (
        resolve_canonical_vwap(
            {"exchange_vwap": float("inf"), "session_vwap": 103.31, "vwap": 102.94}
        )
        == 103.31
    )
    assert (
        resolve_canonical_vwap(
            {"exchange_vwap": float("nan"), "session_vwap": -1.0, "vwap": 102.94}
        )
        == 102.94
    )
    assert (
        resolve_canonical_vwap(
            {"exchange_vwap": float("inf"), "session_vwap": float("nan"), "vwap": 0}
        )
        is None
    )


def test_smc_enrichment_rejects_unfinished_and_invalid_option_bars() -> None:
    clean = [
        {
            "open": 100.0,
            "high": 102.0,
            "low": 98.0,
            "close": 100.0,
            "volume": 100.0,
            "is_complete": True,
        }
        for _ in range(25)
    ]
    partial = {
        "open": 100.0,
        "high": 150.0,
        "low": 99.0,
        "close": 149.0,
        "volume": 3000.0,
        "is_complete": False,
    }
    invalid = {
        "open": 100.0,
        "high": float("nan"),
        "low": 99.0,
        "close": 140.0,
        "volume": 100.0,
    }
    enriched = _enrich_smc_pre_strategy(
        "NFO:NIFTY26O1922700CE", {}, [*clean, partial, invalid]
    )
    assert enriched["smc_enrichment_bars"] == 25
    assert enriched["premium_current"] == 100.0
    assert enriched["bos_confirmed"] is False
    assert enriched["smc_enrichment_lookahead_safe"] is True


def test_smc_enrichment_drops_provisional_bar_without_complete_flag() -> None:
    history = [
        {"open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0, "volume": 100}
        for _ in range(25)
    ]
    history.append(
        {
            "open": 100.0,
            "high": 160.0,
            "low": 99.0,
            "close": 159.0,
            "volume": 1000,
            "is_provisional": True,
        }
    )
    enriched = _enrich_smc_pre_strategy("NFO:NIFTY26O1922700CE", {}, history)
    assert enriched["smc_enrichment_bars"] == 25
    assert enriched["premium_current"] == 100.0


def test_smc_option_enrichment_retains_completed_event_timestamps() -> None:
    start = datetime(2026, 10, 14, 5, 0, tzinfo=timezone.utc)
    history = [
        {
            "timestamp": start + timedelta(minutes=index),
            "open": 100.0,
            "high": 102.0,
            "low": 98.0,
            "close": 100.0,
            "volume": 100.0,
            "is_complete": True,
        }
        for index in range(25)
    ]
    history[-2]["close"] = 90.0
    history[-1].update(
        {
            "timestamp": (start + timedelta(minutes=24)).isoformat(),
            "open": 90.0,
            "high": 112.0,
            "low": 89.0,
            "close": 110.0,
        }
    )
    enriched = _enrich_smc_pre_strategy(
        "NFO:NIFTY26O1922700CE",
        {"session_vwap": 100.0, "direction_bias": "CE"},
        history,
    )
    expected = (start + timedelta(minutes=24)).timestamp()

    assert enriched["premium_reclaim"] is True
    assert enriched["premium_reclaim_ts_epoch"] == expected
    assert enriched["bos_confirmed"] is True
    assert enriched["bos_ts_epoch"] == expected


def test_smc_missing_bar_timestamps_never_invent_event_provenance() -> None:
    history = [
        {"open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0, "volume": 100}
        for _ in range(25)
    ]
    history[-2]["close"] = 90.0
    history[-1].update({"open": 90.0, "high": 112.0, "close": 110.0})
    enriched = _enrich_smc_pre_strategy(
        "NFO:NIFTY26O1922700CE", {"session_vwap": 100.0}, history
    )
    assert enriched["premium_reclaim"] is True
    assert enriched["premium_reclaim_ts_epoch"] is None
    assert enriched["bos_ts_epoch"] is None


def test_smc_option_vwap_proxy_excludes_previous_session_bars() -> None:
    today = datetime(2026, 10, 14, 5, 0, tzinfo=timezone.utc)
    previous_day = today - timedelta(days=1)
    history = [
        {
            "timestamp": previous_day + timedelta(minutes=index),
            "open": 180.0,
            "high": 200.0,
            "low": 170.0,
            "close": 190.0,
            "volume": 100.0,
        }
        for index in range(23)
    ]
    history.extend(
        [
            {
                "timestamp": today,
                "open": 90.0,
                "high": 98.0,
                "low": 87.0,
                "close": 90.0,
                "volume": 100.0,
            },
            {
                "timestamp": today + timedelta(minutes=1),
                "open": 90.0,
                "high": 112.0,
                "low": 89.0,
                "close": 110.0,
                "volume": 100.0,
            },
        ]
    )
    enriched = _enrich_smc_pre_strategy("NFO:NIFTY26O1922700CE", {}, history)
    assert enriched["premium_vwap"] is not None
    assert 90 < enriched["premium_vwap"] < 110


def test_smc_no_timestamp_does_not_invent_proxy_vwap() -> None:
    history = [
        {"open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0, "volume": 100}
        for _ in range(25)
    ]
    enriched = _enrich_smc_pre_strategy("NFO:NIFTY26O1922700CE", {}, history)
    assert enriched["premium_vwap"] is None
    assert enriched["premium_reclaim"] is False


def test_smc_does_not_invent_event_timestamp_for_external_structure_flag() -> None:
    start = datetime(2026, 10, 14, 5, 0, tzinfo=timezone.utc)
    history = [
        {
            "timestamp": start + timedelta(minutes=index),
            "open": 100.0,
            "high": 102.0,
            "low": 98.0,
            "close": 100.0,
            "volume": 100.0,
        }
        for index in range(25)
    ]
    history[-1].update({"open": 101.0, "high": 110.0, "close": 109.0})
    enriched = _enrich_smc_pre_strategy(
        "NFO:NIFTY26O1922700CE", {"bos_confirmed": True}, history
    )
    assert enriched["bos_confirmed"] is True
    assert enriched.get("bos_ts_epoch") is None


class _EmptyIndicatorEngine:
    def history_count(self, _symbol):
        return 0

    def get_history(self, _symbol):
        return []

    def get_indicators(self, _symbol, _names=None):
        return {}


class _DeniedRegime:
    def can_trade(self, **_kwargs):
        return False

    def get_filter_reasons(self):
        return ("regime_unknown",)

    def get_latest_snapshot(self):
        return None


def test_adaptive_regime_mode_cannot_override_explicit_canonical_veto() -> None:
    manager = StrategyManager(
        [], _EmptyIndicatorEngine(), None, market_regime_manager=_DeniedRegime()
    )
    manager._use_regime_adaptive = True

    symbol = "NFO:NIFTY26NOV25700CE"
    assert manager.generate_signal(symbol, 100.0, trace_id="regime-denial") is None
    assert manager._observability_counters["signals_blocked_by_regime"] == 1
    assert manager._observability_counters["regime_gate_denials_observed"] == 1
    decision = manager.get_last_no_signal_decision(symbol)
    assert decision is not None
    assert decision.category == "strategy_regime_blocked"
    assert decision.reason == "regime_unknown"
    assert decision.final_block_reason == "regime_gate_block"
    assert decision.trace_id == "regime-denial"

    from nifty_scalper_bot.strategies.runner import StrategyRunner

    runner = StrategyRunner.__new__(StrategyRunner)
    runner._strategy_manager = manager
    assert runner._classify_no_trade_decision(
        symbol=symbol,
        signal=None,
        indicators_ctx={},
        option_count=100,
        option_required=20,
        trace_id="regime-denial",
    ) == ("strategy_regime_blocked", "regime_unknown")


def test_regime_provider_failure_never_generates_option_signal() -> None:
    class FailingRegime(_DeniedRegime):
        def can_trade(self, **_kwargs):
            raise RuntimeError("unavailable")

    manager = StrategyManager(
        [], _EmptyIndicatorEngine(), None, market_regime_manager=FailingRegime()
    )
    manager._use_regime_adaptive = True

    symbol = "NFO:NIFTY26NOV25700CE"
    assert manager.generate_signal(symbol, 100.0, trace_id="regime-error") is None
    assert manager._observability_counters["signals_blocked_by_regime"] == 1
    decision = manager.get_last_no_signal_decision(symbol)
    assert decision is not None
    assert decision.category == "strategy_error"
    assert decision.reason == "regime_gate_error"
    assert decision.trace_id == "regime-error"


def test_canonical_regime_denial_still_observes_selected_contract() -> None:
    from types import SimpleNamespace

    symbol = "NFO:NIFTY26NOV25700CE"
    observed = []
    manager = StrategyManager(
        [], _EmptyIndicatorEngine(), None, market_regime_manager=_DeniedRegime()
    )
    manager._data_hub = SimpleNamespace(
        get_active_contract_basket=lambda: {
            "selected_ce": symbol,
            "selected_pe": "NFO:NIFTY26NOV25700PE",
            "futures_symbol": "NFO:NIFTY26NOVFUT",
        },
        get_option_contract_metadata=lambda _symbol: {
            "name": "NIFTY",
            "instrument_type": "CE",
            "lot_size": 65,
        },
        indicators_ready=False,
    )
    manager._strategies = [
        SimpleNamespace(
            name="RangeVWAPReclaim",
            observe_research_excursion=lambda sym, ctx, **kw: observed.append(
                (sym, ctx, kw)
            ),
        )
    ]
    assert manager.generate_signal(symbol, 100.0) is None
    assert len(observed) == 1
    sym, context, kwargs = observed[0]
    assert sym == symbol
    assert context["regime_gate_allowed"] is False
    assert context["active_futures_symbol"] == "NFO:NIFTY26NOVFUT"
    assert context["decision_at"].tzinfo is not None
    assert kwargs["blocked_reason"] == "canonical_regime_gate_block"
    assert "bid" not in context
    assert context["lot_size"] == 65
    assert context["regime_research_proof"] is None
    from nifty_scalper_bot.core.market_regime import RegimeSnapshot
    from nifty_scalper_bot.core.market_regime_manager import RegimeDecision

    raw = RegimeSnapshot(
        "NSE:NIFTY",
        "trend",
        0.8,
        "futures_adx_momentum_alignment",
        120.0,
        {"completed_bar_timestamp": 60.0, "volatility_risk_confidence": 0.0},
    )
    stable = RegimeSnapshot("NSE:NIFTY", "range", 0.9, "range", 60.0)
    gate = RegimeDecision(
        False,
        ("regime_transition_pending",),
        False,
        121.0,
        stable_snapshot=stable,
        raw_snapshot=raw,
    )
    manager._observe_denied_range_research(
        symbol, manager._regime_manager, gate_decision=gate
    )
    _, sample, _ = observed.pop()
    assert sample["regime_transition_pending"] is True
    assert sample["regime_research_proof"]["volatility_risk_confidence"] == 0.0
    assert sample["regime_research_proof"]["raw_completed_bar_timestamp"] == 60.0
    assert sample["regime_research_proof"]["futures_structure_side"] is None
    book = {
        "bid": 99.0,
        "ask": 100.0,
        "bid_qty": 65,
        "ask_qty": 130,
        "data_age_seconds": 0.1,
        "tradable_quote": True,
        "quote_depth_valid": True,
    }
    for change in (
        {},
        {"quote_depth_valid": False},
        {"quote_depth_valid": None},
        {"data_age_seconds": 2.0},
        {"tradable_quote": False},
    ):
        manager._observe_denied_range_research(
            symbol, manager._regime_manager, runner_quote={**book, **change}
        )
        _, sample, _ = observed.pop()
        assert sample["regime_gate_allowed"] is False
        assert ("bid" in sample) == (not change)
        if not change:
            assert sample["ask_qty"] == 130
    manager._observe_denied_range_research(
        "NFO:NIFTY26NOV25800CE", manager._regime_manager
    )
    assert len(observed) == 1
    trend = SimpleNamespace(regime="trend")
    regime = SimpleNamespace(
        get_latest_snapshot=lambda: trend, get_raw_snapshot=lambda: trend
    )
    manager._observe_denied_range_research(
        symbol,
        regime,
        blocked_reason="strategy_regime_ineligible",
        regime_gate_allowed=True,
    )
    assert len(observed) == 2
    _, context, kwargs = observed[1]
    assert context["regime"] == "trend"
    assert context["regime_gate_allowed"] is True
    assert context["lot_size"] == 65
    assert kwargs["blocked_reason"] == "strategy_regime_ineligible"


def test_research_observation_requires_atomic_gate_snapshot() -> None:
    from nifty_scalper_bot.core.market_regime import RegimeSnapshot
    from nifty_scalper_bot.core.market_regime_manager import RegimeDecision

    raw = RegimeSnapshot(
        "NSE:NIFTY",
        "trend",
        0.8,
        "futures_adx_momentum_alignment",
        120.0,
        {
            "completed_bar_timestamp": 60.0,
            "volatility_risk_confidence": 0.0,
            "futures_structure_side": "CE",
            "futures_context_data_ready": True,
            "futures_context_hazard": False,
        },
    )
    stable = RegimeSnapshot("NSE:NIFTY", "range", 0.9, "range", 60.0)
    gate = RegimeDecision(
        False,
        ("regime_transition_pending",),
        False,
        121.0,
        raw_snapshot=raw,
        stable_snapshot=stable,
    )
    proof = StrategyManager._regime_shadow_context(raw, gate)["regime_research_proof"]
    assert proof == {
        "source": "atomic_gate_decision",
        "raw_regime": "trend",
        "raw_reason": "futures_adx_momentum_alignment",
        "raw_symbol": "NSE:NIFTY",
        "raw_updated_at": 120.0,
        "raw_completed_bar_timestamp": 60.0,
        "volatility_risk_confidence": 0.0,
        "futures_structure_side": "CE",
        "stable_regime": "range",
        "stable_updated_at": 60.0,
        "gate_decided_at": 121.0,
        "raw_context_bar_age_seconds": 61.0,
        "futures_context_data_ready": True,
        "futures_context_hazard": False,
        "context_only_denial": False,
        "intrabar_safety_status": "not_evaluated",
        "context_only_live": False,
    }
    assert StrategyManager._regime_shadow_context(raw)["regime_research_proof"] is None
    assert (
        StrategyManager._regime_shadow_context(stable, gate)["regime_research_proof"]
        is None
    )
    for bad in (None, True, "0", float("nan"), float("inf"), -1.0, 2.0):
        raw.adjustments["volatility_risk_confidence"] = bad
        raw.adjustments["futures_structure_side"] = "unknown"
        proof = StrategyManager._regime_shadow_context(raw, gate)[
            "regime_research_proof"
        ]
        assert proof["volatility_risk_confidence"] is None
        assert proof["futures_structure_side"] is None
    raw.adjustments["futures_context_data_ready"] = 1
    raw.adjustments.pop("futures_context_hazard")
    proof = StrategyManager._regime_shadow_context(raw, gate)["regime_research_proof"]
    assert proof["futures_context_data_ready"] is None
    assert proof["futures_context_hazard"] is None


def test_denied_range_observation_uses_authoritative_basket_lot() -> None:
    from types import SimpleNamespace

    symbol = "NFO:NIFTY26D0125650CE"
    observed = []
    manager = StrategyManager(
        [], _EmptyIndicatorEngine(), None, market_regime_manager=_DeniedRegime()
    )
    basket = {
        "selected_ce": symbol,
        "selected_pe": "NFO:NIFTY26D0125650PE",
        "futures_symbol": "NFO:NIFTY26DECFUT",
        "metadata": {
            "source": "instrument_manager",
            "option_lot_size_by_symbol": {symbol: 75},
        },
    }
    manager._data_hub = SimpleNamespace(
        get_active_contract_basket=lambda: basket,
        get_option_contract_metadata=lambda _: None,
    )
    manager._strategies = [
        SimpleNamespace(
            name="RangeVWAPReclaim",
            observe_research_excursion=lambda sym, ctx, **kw: observed.append(ctx),
        )
    ]
    manager._observe_denied_range_research(symbol, manager._regime_manager)
    assert observed[-1]["lot_size"] == 75
    basket["metadata"]["option_lot_size_by_symbol"] = {"NFO:NIFTY26D0125650PE": 65}
    manager._observe_denied_range_research(symbol, manager._regime_manager)
    assert "lot_size" not in observed[-1]


def test_manager_releases_only_range_votes_it_did_not_forward(monkeypatch) -> None:
    from types import SimpleNamespace

    symbol = "NFO:NIFTY26NOV25700CE"
    setup_id = "range_session_vwap:fixture"
    calls = []

    class ReadyIndicators(_EmptyIndicatorEngine):
        def get_indicators(self, _symbol, _names=None):
            return {"vwap": 100.0, "volume": 1000, "avg_volume": 100, "regime": "RANGE"}

    strategy = SimpleNamespace(
        name="RangeVWAPReclaim",
        notify_entry_rejected=lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    candidate = _signal(
        symbol,
        metadata={
            "role": "trigger",
            "can_trigger": True,
            "side": "CE",
            "setup_id": setup_id,
        },
    )
    strategy.generate_signal = lambda *_: candidate
    manager = StrategyManager(
        [], ReadyIndicators(), SimpleNamespace(get_position=lambda _symbol: None)
    )
    manager._strategies = [strategy]
    combined_results = (
        (None, True),
        (_signal(symbol, metadata={"is_approved": False}), True),
        (
            _signal(
                symbol,
                metadata={
                    "is_approved": True,
                    "strategy": "ORBPro",
                    "setup_id": "other",
                },
            ),
            True,
        ),
        (
            _signal(
                symbol,
                metadata={
                    "is_approved": True,
                    "strategy": "RangeVWAPReclaim",
                    "setup_id": setup_id,
                },
            ),
            False,
        ),
        (
            _signal(
                symbol, metadata={"is_approved": True, "strategy": "RangeVWAPReclaim"}
            ),
            False,
        ),
    )
    for combined, should_release in combined_results:
        calls.clear()
        monkeypatch.setattr(manager, "_combine_strategy_votes", lambda **_: combined)
        assert manager.generate_signal(symbol, 100.0) is (
            combined if combined and combined.metadata["is_approved"] else None
        )
        assert calls == (
            [(("CE",), {"setup_id": setup_id, "reason": "strategy_vote_not_forwarded"})]
            if should_release
            else []
        )

    # Explicitly rejected side evidence never reaches the combiner.
    calls.clear()
    candidate.metadata["trade_side"] = "PE"
    monkeypatch.setattr(
        manager,
        "_combine_strategy_votes",
        lambda **_: (_ for _ in ()).throw(
            AssertionError("invalid vote reached combiner")
        ),
    )
    assert manager.generate_signal(symbol, 100.0) is None
    assert calls == [
        (("CE",), {"setup_id": setup_id, "reason": "strategy_vote_not_forwarded"})
    ]

    # A later duplicate evaluation returns no newly reserved candidate.
    calls.clear()
    strategy.generate_signal = lambda *_: None
    assert manager.generate_signal(symbol, 100.0) is None
    assert calls == []


def test_denied_transition_uses_independent_current_direction_for_watch(monkeypatch):
    from types import SimpleNamespace

    from nifty_scalper_bot.core import strategy_manager as module
    from nifty_scalper_bot.core.market_regime import RegimeSnapshot
    from nifty_scalper_bot.core.market_regime_manager import RegimeDecision

    symbol = "NFO:NIFTY26NOV25700CE"
    now = time.time()
    bar = int(now // 60) * 60 - 60
    manager = StrategyManager(
        [], _EmptyIndicatorEngine(), None, market_regime_manager=_DeniedRegime()
    )
    manager._data_hub = SimpleNamespace(
        get_active_contract_basket=lambda: {
            "selected_ce": symbol,
            "selected_pe": "NFO:NIFTY26NOV25700PE",
            "futures_symbol": "NFO:NIFTY26NOVFUT",
        },
        get_option_contract_metadata=lambda _: {
            "name": "NIFTY",
            "instrument_type": "CE",
            "lot_size": 65,
        },
    )
    manager._latest_context_snapshots = {
        role: {
            "symbol": identity,
            "last_tick_ts_ms": (now - 0.3) * 1000,
            "context_market_time_valid": True,
            "direction_bias": "CE",
            "underlying_direction_confidence": 0.85,
        }
        for role, identity in (
            ("spot_context", "NSE:NIFTY"),
            ("futures_context", "NFO:NIFTY26NOVFUT"),
        )
    }
    raw = RegimeSnapshot(
        "NSE:NIFTY",
        "trend",
        0.85,
        "futures_adx_momentum_alignment",
        now - 0.1,
        {"completed_bar_timestamp": bar, "volatility_risk_confidence": 0.0},
    )
    stable = RegimeSnapshot("NSE:NIFTY", "range", 0.9, "range", now - 60)
    gate = RegimeDecision(
        False,
        ("regime_transition_unconfirmed",),
        False,
        now,
        stable_snapshot=stable,
        raw_snapshot=raw,
    )
    samples = []
    range_samples = []
    monkeypatch.setattr(
        module,
        "record_early_trend_setup_watch",
        lambda _owner, **kwargs: samples.append(kwargs),
    )
    manager._strategies = [
        SimpleNamespace(
            name="RangeVWAPReclaim",
            observe_research_excursion=lambda sym, ctx, **kwargs: range_samples.append(
                ctx
            ),
        )
    ]
    book = {
        "bid": 99.0,
        "ask": 100.0,
        "bid_qty": 65,
        "ask_qty": 65,
        "data_age_seconds": 0.1,
        "tradable_quote": True,
        "quote_depth_valid": True,
    }
    manager._observe_denied_range_research(
        symbol, manager._regime_manager, runner_quote=book, gate_decision=gate
    )
    assert samples[0]["context"]["watch_direction_reason"] == "spot_futures_agree"
    assert samples[0]["context"]["watch_direction"] == "CE"
    assert samples[0]["context"]["regime_gate_allowed"] is False
    assert len(range_samples) == 1

    # Both local price/EMA structures align, but the futures session VWAP
    # remains overhead. Preserve this as research evidence only.
    spot = manager._latest_context_snapshots["spot_context"]
    futures = manager._latest_context_snapshots["futures_context"]
    spot.update(
        current_structure="CE",
        direction_context_reasons=["close_above_ema50", "current_structure_ce"],
    )
    futures.update(
        current_structure="CE",
        direction_bias=None,
        direction_context_reasons=[
            "close_above_ema50",
            "current_structure_ce",
            "close_below_vwap",
            "price_location_conflict",
        ],
    )
    manager._observe_denied_range_research(
        symbol, manager._regime_manager, runner_quote=book, gate_decision=gate
    )
    watch = samples[-1]["context"]
    assert watch["watch_direction_reason"] == "single_fresh_underlying_source"
    assert watch["watch_local_direction"] == "CE"
    assert 0 <= watch["watch_local_direction_age_seconds"] <= 2
    assert watch["regime_gate_allowed"] is False
    assert futures["direction_bias"] is None
    sources = watch["_research_direction_sources"]
    assert sources["spot_context"]["observation_bias"] == "CE"
    assert sources["futures_context"]["observation_bias"] is None
    assert sources["futures_context"]["snapshot"]["symbol"] == "NFO:NIFTY26NOVFUT"
    assert (
        "price_location_conflict"
        in sources["futures_context"]["snapshot"]["direction_context_reasons"]
    )
    assert sources["futures_context"]["fresh"] is True

    # An opposing local structure cannot be treated as a horizon conflict.
    futures["current_structure"] = "PE"
    manager._observe_denied_range_research(
        symbol, manager._regime_manager, runner_quote=book, gate_decision=gate
    )
    assert "watch_local_direction" not in samples[-1]["context"]
    futures["current_structure"] = "CE"
    # A stale/pre-rotation futures identity cannot attest an early watch.
    manager._latest_context_snapshots["futures_context"]["symbol"] = "NFO:NIFTY26DECFUT"
    manager._observe_denied_range_research(
        symbol, manager._regime_manager, runner_quote=book, gate_decision=gate
    )
    assert samples[-1]["context"]["watch_direction_reason"] != "spot_futures_agree"
    assert "watch_local_direction" not in samples[-1]["context"]
    assert len(range_samples) == 4

    # A classifier-owned first ambiguous bar is observed without scoped
    # permission, but missing confirmation evidence must not be fabricated.
    unknown = RegimeSnapshot(
        "NSE:NIFTY",
        "unknown",
        0.5,
        "futures_structure_unconfirmed",
        now - 0.1,
        {
            "completed_bar_timestamp": bar,
            "volatility_risk_confidence": 0.0,
            "shadow_continuation_status": "futures_efficiency_only",
            "shadow_continuation_confirmed": False,
            "shadow_continuation_side": "CE",
        },
    )
    denied = RegimeDecision(
        False,
        ("regime_unknown",),
        False,
        now,
        stable_snapshot=stable,
        raw_snapshot=unknown,
    )
    manager._observe_denied_range_research(
        symbol, manager._regime_manager, runner_quote=book, gate_decision=denied
    )
    assert len(samples) == 5
    assert samples[-1]["context"]["watch_unknown_confirmed"] is False
    assert samples[-1]["context"]["regime_gate_allowed"] is False
    del unknown.adjustments["shadow_continuation_confirmed"]
    manager._observe_denied_range_research(
        symbol, manager._regime_manager, runner_quote=book, gate_decision=denied
    )
    assert len(samples) == 5


def test_allowed_range_evaluation_freezes_exact_cached_book_and_broker_lot(monkeypatch):
    from types import SimpleNamespace

    from nifty_scalper_bot.core.market_regime import RegimeSnapshot

    symbol = "NFO:NIFTY26NOV25700CE"
    seen = []

    class ReadyIndicators(_EmptyIndicatorEngine):
        def get_indicators(self, _symbol, _names=None):
            # Deliberately conflicting old quantity and lot must not be reused.
            return {
                "vwap": 100.0,
                "volume": 1000,
                "avg_volume": 100,
                "regime": "RANGE",
                "bid_qty": 999,
                "lot_size": 999,
            }

    class AllowedRegime:
        def can_trade(self, **_kwargs):
            return True

        def get_filter_reasons(self):
            return ()

        def get_latest_snapshot(self):
            return RegimeSnapshot("NSE:NIFTY", "range", 0.85, "range", time.time())

        get_raw_snapshot = get_latest_snapshot

    strategy = SimpleNamespace(
        name="RangeVWAPReclaim",
        generate_signal=lambda sym, ctx, *_: seen.append(ctx.copy()),
    )
    manager = StrategyManager(
        [],
        ReadyIndicators(),
        SimpleNamespace(get_position=lambda _: None),
        market_regime_manager=AllowedRegime(),
    )
    manager._strategies = [strategy]
    quote = {
        "symbol": symbol,
        "source": "ws",
        "source_timestamp_valid": True,
        "instrument_token": 123,
        "quote_update_version": 6,
        "timestamp_ms": time.time() * 1000,
        "tradable_quote": True,
        "bid": 98.0,
        "ask": 100.0,
        "depth": {
            "buy": [{"price": 98.0, "quantity": 65}],
            "sell": [{"price": 100.0, "quantity": 65}],
        },
    }
    manager._data_hub = SimpleNamespace(
        get_quote=lambda *_args, **_kwargs: quote,
        get_option_contract_metadata=lambda _: {
            "name": "NIFTY",
            "instrument_type": "CE",
            "tradingsymbol": symbol.split(":")[-1],
            "instrument_token": 123,
            "lot_size": 65,
        },
    )
    assert manager.generate_signal(symbol, 100.0) is None
    assert seen
    captured = seen[-1]["_research_range_quote"]
    assert captured["buy"]["quantity"] == 65
    assert captured["lot_size"] == 65
    assert captured["lot_source"] == "instrument_manager"
    quote["depth"]["buy"][0]["quantity"] = 12345
    assert captured["buy"]["quantity"] == 65
    assert captured["quote_update_version"] == 6


def test_context_only_native_routes_do_not_share_vwap_guard(monkeypatch):
    from types import SimpleNamespace

    from nifty_scalper_bot.core.market_regime import (
        MarketRegimeDetector,
        RegimeSnapshot,
    )
    from nifty_scalper_bot.core.market_regime_manager import (
        MarketRegimeManager,
        RegimeDecision,
    )

    for key, val in {
        "EXECUTION_MODE": "LIVE",
        "ENABLE_LIVE": "true",
        "ALLOW_REAL_BROKER": "true",
        "PAPER__ENABLED": "false",
        "PAPER_MODE": "false",
        "SHADOW_MODE": "false",
        "BROKER_SIMULATION": "false",
        "REPLAY_ISOLATED_PROCESS": "false",
        "REGIME_CONTEXT_ONLY_LIVE": "true",
        "ENABLE_GUARDED_VWAP_LIVE": "true",
    }.items():
        monkeypatch.setenv(key, val)
    symbol = "NFO:NIFTY26NOV25700CE"
    seen = {}

    class ReadyIndicators(_EmptyIndicatorEngine):
        def get_indicators(self, _symbol, _names=None):
            return {"vwap": 100.0, "volume": 1000, "avg_volume": 100}

    regime = MarketRegimeManager(MarketRegimeDetector())
    raw = RegimeSnapshot(
        "NSE:NIFTY", "unknown", 0.0, "futures_structure_unconfirmed", time.time()
    )
    stable = RegimeSnapshot("NSE:NIFTY", "range", 0.8, "range", time.time())
    gate = RegimeDecision(
        True,
        ("regime_context_only_live",),
        False,
        time.time(),
        regime="unknown",
        execution_snapshot=raw,
        raw_snapshot=raw,
        stable_snapshot=stable,
        context_only_live=True,
        intrabar_safety_status="clear",
    )
    monkeypatch.setattr(MarketRegimeManager, "evaluate_trade", lambda *_a, **_k: gate)
    manager = StrategyManager(
        [],
        ReadyIndicators(),
        SimpleNamespace(get_position=lambda _: None),
        market_regime_manager=regime,
    )
    manager._strategies = [
        SimpleNamespace(
            name=name,
            generate_signal=lambda _s, ctx, *_a, n=name: seen.update({n: ctx.copy()}),
        )
        for name in ("SMC", "ORBPro", "RangeVWAPReclaim", "VWAPPro")
    ]
    # Isolate dispatch from separately tested live market-data readiness.
    assert (
        StrategyManager._strategy_live_safety_original_generate_signal(
            manager, symbol, 100.0
        )
        is None
    )
    assert set(seen) == {"SMC", "ORBPro", "RangeVWAPReclaim", "VWAPPro"}
    for name, ctx in seen.items():
        assert ctx["regime_context_only"] is True
        assert ctx["regime"] == "unknown"
        assert ctx["regime_guarded_vwap_retest_only"] is False
        assert ctx.get("regime_guarded_context_only_retest") is None
