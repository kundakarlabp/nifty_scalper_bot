import time

import pytest

from nifty_scalper_bot.core.market_regime import RegimeSnapshot
from nifty_scalper_bot.core.market_regime_manager import MarketRegimeManager
from nifty_scalper_bot.data.market_regime import MarketRegimeDetector


def _make_snapshot(regime: str, confidence: float) -> RegimeSnapshot:
    return RegimeSnapshot(
        symbol="NIFTY",
        regime=regime,
        confidence=confidence,
        reason="unit-test",
        updated_at=time.time(),
        adjustments={},
    )


def test_market_regime_detector_ingest_tick_produces_snapshot() -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector)

    tick = {
        "symbol": "NIFTY",
        "regime": "trend",
        "confidence": 0.71,
        "reason": "unit-test",
    }

    snapshot = detector.ingest_tick(tick)
    assert snapshot is not None

    latest = manager.get_latest_snapshot()
    assert latest is not None
    assert latest.regime == "trend"
    assert latest.confidence == snapshot.confidence


def test_market_regime_manager_tracks_snapshot() -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector)
    snapshot = _make_snapshot("trend", 0.75)
    manager.ingest_snapshot(snapshot)

    assert manager.get_current_regime() == "trend"
    assert manager.get_regime_confidence() == snapshot.confidence
    history = manager.get_history(limit=1)
    assert history and history[-1].regime == "trend"


def test_market_regime_manager_blocks_high_risk_regime() -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector)
    manager.ingest_snapshot(_make_snapshot("event", 0.82))

    allowed = manager.can_trade()
    assert not allowed
    reasons = manager.get_filter_reasons()
    assert any("regime_block_event" in reason for reason in reasons)
    stats = manager.get_regime_filter_stats()
    assert stats.get("block") == 1


def test_market_regime_manager_bypass_overrides_block() -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector)
    manager.ingest_snapshot(_make_snapshot("event", 0.9))
    manager.set_regime_filter_bypass(True)

    allowed = manager.can_trade()
    assert allowed
    assert manager.get_regime_filter_bypass() is True
    stats = manager.get_regime_filter_stats()
    assert stats.get("bypass") == 1


def test_market_regime_manager_builds_diagnostics() -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector)
    snapshot = _make_snapshot("trend", 0.65)
    manager.ingest_snapshot(snapshot)
    manager.can_trade()

    diagnostics = manager.build_diagnostics()
    assert diagnostics["current"]["regime"] == "trend"
    assert isinstance(diagnostics.get("stats"), dict)
    assert diagnostics.get("history")


def test_market_regime_manager_fail_closed_blocks_on_error() -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector, fail_closed=True)

    class ExplodingLock:
        def __init__(self) -> None:
            self.calls = 0

        def __enter__(self) -> None:  # noqa: D401 - test stub
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("boom")

        def __exit__(self, *args: object) -> bool:  # noqa: D401 - test stub
            return False

    manager._lock = ExplodingLock()  # type: ignore[assignment]

    allowed = manager.can_trade()
    assert allowed is False
    reasons = manager.get_filter_reasons()
    assert "regime_fail_closed_error" in reasons


def test_regime_transition_requires_consecutive_confirmations() -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector, transition_confirmations=2)
    manager.ingest_snapshot(_make_snapshot("trend", 0.75))

    manager.ingest_snapshot(_make_snapshot("range", 0.70))
    assert manager.get_current_regime() == "trend"
    assert manager.get_raw_snapshot() is not None
    assert manager.get_raw_snapshot().regime == "range"
    diagnostics = manager.build_diagnostics()
    assert diagnostics["transition"]["pending_regime"] == "RANGE"
    assert diagnostics["transition"]["pending_count"] == 1

    manager.ingest_snapshot(_make_snapshot("range", 0.72))
    assert manager.get_current_regime() == "range"
    diagnostics = manager.build_diagnostics()
    assert diagnostics["transition"]["pending_regime"] is None
    assert diagnostics["transition"]["pending_count"] == 0


def test_transient_regime_flip_does_not_replace_stable_state() -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector, transition_confirmations=2)
    manager.ingest_snapshot(_make_snapshot("trend", 0.80))

    manager.ingest_snapshot(_make_snapshot("range", 0.70))
    manager.ingest_snapshot(_make_snapshot("trend", 0.78))

    assert manager.get_current_regime() == "trend"
    diagnostics = manager.build_diagnostics()
    assert diagnostics["transition"]["pending_regime"] is None


def test_high_risk_regime_escalates_immediately() -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector, transition_confirmations=3)
    manager.ingest_snapshot(_make_snapshot("trend", 0.80))

    manager.ingest_snapshot(_make_snapshot("event", 0.82))

    assert manager.get_current_regime() == "event"
    assert manager.can_trade() is False
    assert "regime_block_event" in manager.get_filter_reasons()


def test_low_confidence_raw_observation_blocks_without_flipping_stable_state() -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector, transition_confirmations=2)
    manager.ingest_snapshot(_make_snapshot("trend", 0.80))

    manager.ingest_snapshot(_make_snapshot("range", 0.20))

    assert manager.get_current_regime() == "trend"
    assert manager.can_trade() is False
    assert "confidence_below_floor" in manager.get_filter_reasons()


def test_unknown_raw_regime_fails_closed_without_overwriting_stable_state() -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector, transition_confirmations=2)
    manager.ingest_snapshot(_make_snapshot("trend", 0.80))

    manager.ingest_snapshot(_make_snapshot("unmapped_state", 0.90))

    assert manager.get_current_regime() == "trend"
    assert manager.can_trade() is False
    assert "regime_unknown" in manager.get_filter_reasons()


def test_duplicate_snapshot_does_not_count_as_second_confirmation() -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector, transition_confirmations=2)
    manager.ingest_snapshot(_make_snapshot("trend", 0.80))
    candidate = _make_snapshot("range", 0.70)

    manager.ingest_snapshot(candidate)
    manager.ingest_snapshot(candidate)

    assert manager.get_current_regime() == "trend"
    diagnostics = manager.build_diagnostics()
    assert diagnostics["transition"]["pending_regime"] == "RANGE"
    assert diagnostics["transition"]["pending_count"] == 1


def test_regime_manager_defaults_match_production_safety_contract() -> None:
    manager = MarketRegimeManager(MarketRegimeDetector())

    assert manager.min_confidence == 0.40
    assert manager.stale_after_seconds == 300.0
    assert manager.fail_closed is True
    assert manager.transition_confirmations == 2


def test_price_only_tick_cannot_replace_confirmed_trend_with_range() -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector)
    manager.ingest_snapshot(_make_snapshot("trend", 0.8))

    assert detector.ingest_tick({"symbol": "NIFTY", "price": 22750.0}) is None
    assert detector.ingest_tick({"symbol": "NIFTY", "ltp": 22748.5}) is None
    assert manager.get_current_regime() == "trend"
    assert manager.get_raw_snapshot().regime == "trend"


def test_feature_bearing_tick_can_update_regime_normally() -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector)

    snapshot = detector.ingest_tick(
        {"symbol": "NIFTY", "adx": 32.0, "price": 22750.0, "atr": 14.0}
    )

    assert snapshot is not None
    assert snapshot.regime == "trend"
    assert manager.get_current_regime() == "trend"


def test_unknown_observation_does_not_validate_retained_trend() -> None:
    """Raw UNKNOWN is a rejected quality gate despite a retained stable TREND."""
    manager = MarketRegimeManager(MarketRegimeDetector())
    manager.ingest_snapshot(_make_snapshot("trend", 0.80))
    manager.ingest_snapshot(_make_snapshot("unknown", 0.0))
    assert manager.get_latest_snapshot().regime == "trend"
    assert manager.get_raw_snapshot().regime == "unknown"
    assert manager.can_trade() is False
    reasons = manager.get_filter_reasons()
    assert reasons[0] == "regime_unknown"
    assert "confidence_below_floor" in reasons
    diagnostic = manager.build_diagnostics()
    assert diagnostic["current"]["regime"] == "trend"
    assert diagnostic["raw"]["regime"] == "unknown"


def test_regime_log_throttle_keys_ignore_context_but_preserve_real_reasons(
    monkeypatch,
) -> None:
    from nifty_scalper_bot.core import market_regime_manager

    calls = []
    monkeypatch.setattr(
        market_regime_manager,
        "log_throttled",
        lambda logger, key, msg, *args, **kwargs: calls.append((key, args, kwargs)),
    )
    manager = MarketRegimeManager(MarketRegimeDetector())
    snapshot = _make_snapshot("unknown", 0.5)
    for allowed, reasons in (
        (False, ("regime_block_unknown", "ctx_a")),
        (True, ("ctx_b",)),
        (False, ("regime_block_unknown", "ctx_c")),
        (False, ("regime_block_intrabar_spot_shock",)),
    ):
        manager._emit_decision_log(
            allowed=allowed, bypassed=False, reasons=reasons, snapshot=snapshot
        )
    assert calls[0][0] == calls[2][0]
    assert calls[0][0] != calls[1][0]
    assert calls[0][0] != calls[3][0]
    assert calls[2][2]["extra"]["reasons"] == [
        "regime_block_unknown",
        "ctx_c",
    ]
    assert calls[2][2]["interval_sec"] == 60.0


def test_guarded_unknown_vwap_requires_isolated_adjacent_structural_evidence(
    monkeypatch,
) -> None:
    for key in ("REPLAY_ISOLATED_PROCESS", "BROKER_SIMULATION"):
        monkeypatch.setenv(key, "true")
    for key in (
        "ALLOW_REAL_BROKER",
        "ALLOW_NETWORK",
        "ENABLE_LIVE",
        "ENABLE_LIVE_TRADING",
        "ORDERS__ENABLE_LIVE",
        "PAPER__ENABLED",
        "PAPER_MODE",
        "SHADOW_MODE",
    ):
        monkeypatch.setenv(key, "false")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE_SIMULATION")
    now = 1_800_000_125.0
    monkeypatch.setattr(time, "time", lambda: now)
    manager = MarketRegimeManager(
        MarketRegimeDetector(),
        regime_settings={"require_completed_evidence": True},
        transition_confirmations=2,
    )
    context = {"symbol": "NFO:NIFTY2691523400CE", "vwap_retest_probe": True}

    def observation(stamp, *, reason="range_evidence_unverified", risk=0.0):
        return RegimeSnapshot(
            symbol="NIFTY",
            regime="unknown",
            confidence=0.0,
            reason=reason,
            updated_at=stamp + 60,
            adjustments={
                "completed_bar_timestamp": stamp,
                "shadow_continuation_status": "structural_continuation_candidate",
                "shadow_continuation_side": "CE",
                "volatility_risk_confidence": risk,
            },
        )

    manager.ingest_snapshot(observation(now - 125))
    assert not manager.evaluate_trade(context=context).allowed
    manager.ingest_snapshot(observation(now - 65))
    decision = manager.evaluate_trade(context=context)
    assert decision.allowed
    assert decision.regime == "unknown"
    assert "regime_guarded_vwap_retest_only" in decision.reasons
    assert not manager.can_trade()
    assert not manager.can_trade(context={**context, "symbol": "NFO:NIFTY2691523400PE"})
    assert manager.can_trade(
        context=context,
        expected_regime="UNKNOWN",
        expected_completed_bar_timestamp=now - 65,
    )
    assert not manager.can_trade(
        context=context,
        expected_regime="UNKNOWN",
        expected_completed_bar_timestamp=now - 125,
    )
    monkeypatch.setenv("ALLOW_REAL_BROKER", "true")
    assert not manager.can_trade(context=context)
    monkeypatch.setenv("ALLOW_REAL_BROKER", "false")
    manager.ingest_snapshot(
        observation(now - 65, reason="insufficient_regime_features")
    )
    assert not manager.can_trade(context=context)
    manager.ingest_snapshot(observation(now - 65, risk=1.0))
    assert not manager.can_trade(context=context)

    def check_futures(**updates):
        gate = MarketRegimeManager(
            MarketRegimeDetector(),
            regime_settings={"require_completed_evidence": True},
            transition_confirmations=2,
        )
        for age in (125, 65):
            sample = observation(now - age, reason="futures_range_evidence_unverified")
            sample.adjustments.update(
                structural_selection_policy="futures_led",
                futures_structure_status="structure_ambiguous",
                futures_trend_failures=("efficiency",),
                future_verified_completed_bars=95,
                future_local_30bar_displacement_atr=2.4,
                shadow_continuation_side=None,
                shadow_continuation_status="directional_structure_ambiguous",
            )
            sample.adjustments.update(updates)
            gate.ingest_snapshot(sample)
            if age == 125:
                assert not gate.can_trade(context=context)
        assert not gate.can_trade()
        return gate.can_trade(context=context)

    assert check_futures()
    assert not check_futures(future_local_30bar_displacement_atr=-2.4)
    assert not check_futures(future_verified_completed_bars=None)
    assert not check_futures(futures_structure_status="range_volume_below_floor")
    assert not check_futures(futures_trend_failures=("efficiency", "displacement"))
    assert not check_futures(futures_trend_failures=("efficiency", "ema_direction"))
    assert not check_futures(volatility_risk_confidence=0.1)
    monkeypatch.setenv("ALLOW_REAL_BROKER", "true")
    assert not check_futures()


def test_live_futures_continuation_diagnostic_does_not_admit_unknown(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ALLOW_REAL_BROKER", "true")
    now = 1_800_000_125.0
    monkeypatch.setattr(time, "time", lambda: now)
    context = {"symbol": "NFO:NIFTY2691523400CE", "vwap_retest_probe": True}
    for risk, expected, confirmed in (
        (0.0, "futures_efficiency_only", True),
        (0.70, "futures_efficiency_only_risk_reserved", False),
        (None, "directional_structure_ambiguous", False),
    ):
        manager = MarketRegimeManager(
            MarketRegimeDetector(),
            regime_settings={"require_completed_evidence": True},
            transition_confirmations=2,
        )
        for age in (125, 65):
            stamp = now - age
            sample = RegimeSnapshot(
                symbol="NIFTY",
                regime="unknown",
                confidence=0.0,
                reason=(
                    "futures_range_evidence_unverified"
                    if risk == 0.0
                    else "futures_structure_unconfirmed"
                ),
                updated_at=stamp + 60,
                adjustments={
                    "completed_bar_timestamp": stamp,
                    "structural_selection_policy": "futures_led",
                    "futures_structure_status": "structure_ambiguous",
                    "futures_trend_failures": ("efficiency",),
                    "future_verified_completed_bars": 63,
                    "future_local_30bar_displacement_atr": 2.835,
                    "shadow_continuation_status": "directional_structure_ambiguous",
                    "shadow_continuation_side": None,
                    "volatility_risk_confidence": risk,
                },
            )
            manager.ingest_snapshot(sample)
            assert not manager.can_trade(context=context)
        observed = manager.get_raw_snapshot()
        assert observed is not None
        assert observed.regime == "unknown"
        assert observed.adjustments["shadow_continuation_status"] == expected
        assert (
            bool(observed.adjustments.get("shadow_continuation_confirmed")) == confirmed
        )


@pytest.mark.parametrize("raw_kind", ["trend", "unknown"])
def test_live_guarded_retest_is_scoped_current_and_preserves_stable_state(
    monkeypatch, raw_kind
):
    from types import SimpleNamespace

    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("ENABLE_GUARDED_VWAP_LIVE", "true")
    monkeypatch.setenv("REGIME_CONTEXT_ONLY_LIVE", "false")
    monkeypatch.setenv("ALLOW_REAL_BROKER", "true")
    for flag in (
        "PAPER__ENABLED",
        "PAPER_MODE",
        "SHADOW_MODE",
        "BROKER_SIMULATION",
        "REPLAY_ISOLATED_PROCESS",
    ):
        monkeypatch.setenv(flag, "false")
    now = 1_800_000_125.0
    monkeypatch.setattr(time, "time", lambda: now)
    quote = {"symbol": "NSE:NIFTY", "ltp": 25000.0, "timestamp_ms": now * 1000}
    manager = MarketRegimeManager(
        MarketRegimeDetector(),
        datahub=SimpleNamespace(get_quote=lambda _s, **_kw: quote),
        regime_settings={"symbol": "NSE:NIFTY", "require_completed_evidence": True},
        transition_confirmations=2,
    )

    def observation(stamp, regime="range", **updates):
        is_unknown = regime == "unknown"
        return RegimeSnapshot(
            "NSE:NIFTY",
            regime,
            0.0 if is_unknown else 0.8,
            (
                "futures_range_evidence_unverified"
                if is_unknown
                else "futures_vwap_structure"
            ),
            stamp + 60,
            {
                "completed_bar_timestamp": stamp,
                "completed_reference_price": 25000.0,
                "intrabar_event_move_points": 35.0,
                "structural_selection_policy": "futures_led",
                "futures_structure_status": (
                    "structure_ambiguous" if is_unknown else regime
                ),
                "futures_trend_failures": ("efficiency",) if is_unknown else (),
                "future_verified_completed_bars": 95,
                "future_local_30bar_displacement_atr": 2.4,
                "shadow_continuation_status": "directional_structure_ambiguous",
                "shadow_continuation_side": None,
                "futures_structure_side": "CE" if regime == "trend" else None,
                "volatility_risk_confidence": 0.0,
                **updates,
            },
        )

    manager.ingest_snapshot(observation(now - 245))
    manager.ingest_snapshot(observation(now - 185))
    if raw_kind == "unknown":
        manager.ingest_snapshot(observation(now - 125, "unknown"))
    else:
        manager.ingest_snapshot(observation(now - 125))
    manager.ingest_snapshot(observation(now - 65, raw_kind))
    context = {"symbol": "NFO:NIFTY2691523400CE", "vwap_retest_probe": True}
    stable = manager.get_latest_snapshot()
    decision = manager.evaluate_trade(context=context)
    assert decision.allowed, decision.reasons
    assert decision.regime == raw_kind
    assert decision.confirmed_completed_bars == 0
    assert manager.get_latest_snapshot() is stable
    assert "regime_guarded_vwap_retest_only" in decision.reasons
    assert manager.get_directional_evaluation_generation() == (
        "regime_early_evaluation",
        int(now - 65),
        "pending_trend" if raw_kind == "trend" else "efficiency_only_CE",
    )
    assert not manager.can_trade()
    assert not manager.can_trade(context={**context, "symbol": "NFO:NIFTY2691523400PE"})
    assert manager.can_trade(
        context=context,
        expected_regime=raw_kind,
        expected_completed_bar_timestamp=now - 65,
    )
    assert not manager.can_trade(
        context=context,
        expected_regime=raw_kind,
        expected_completed_bar_timestamp=now - 125,
    )
    monkeypatch.delenv("ENABLE_GUARDED_VWAP_LIVE")
    assert manager.can_trade(context=context)
    for invalid in ("", "invalid"):
        monkeypatch.setenv("ENABLE_GUARDED_VWAP_LIVE", invalid)
        assert not manager.can_trade(context=context)
    monkeypatch.setenv("ENABLE_GUARDED_VWAP_LIVE", "false")
    assert not manager.can_trade(context=context)
    assert manager.get_directional_evaluation_generation() is None
    monkeypatch.setenv("ENABLE_GUARDED_VWAP_LIVE", "true")
    monkeypatch.setenv("ALLOW_REAL_BROKER", "true")
    quote["timestamp_ms"] = (now - 5) * 1000
    assert not manager.can_trade(context=context)
    quote.update(timestamp_ms=now * 1000, ltp=25040.0)
    assert not manager.can_trade(context=context)
    assert "regime_block_intrabar_spot_shock" in manager.get_filter_reasons()
    quote["ltp"] = 25000.0
    assert not manager.can_trade(context=context)
    monkeypatch.setattr(time, "time", lambda: now + 60)
    assert manager.get_directional_evaluation_generation() is None


def test_context_only_denial_checks_actual_intrabar_safety(monkeypatch):
    from types import SimpleNamespace

    now = 1_800_000_125.0
    monkeypatch.setattr(time, "time", lambda: now)
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_GUARDED_VWAP_LIVE", "false")
    quote = {"symbol": "NSE:NIFTY", "ltp": 25000.0, "timestamp_ms": now * 1000}
    context = {"component": "strategy_manager", "symbol": "NFO:NIFTY2691523400CE"}

    def gate(status, risk=0.0, reason="futures_structure_unconfirmed"):
        manager = MarketRegimeManager(
            MarketRegimeDetector(),
            datahub=SimpleNamespace(get_quote=lambda _s, **_kw: quote),
            regime_settings={"symbol": "NSE:NIFTY", "require_completed_evidence": True},
        )
        for age in (125, 65):
            stamp = now - age
            manager.ingest_snapshot(
                RegimeSnapshot(
                    "NSE:NIFTY",
                    "unknown",
                    0.0,
                    reason,
                    stamp + 60,
                    {
                        "completed_bar_timestamp": stamp,
                        "completed_reference_price": 25000.0,
                        "intrabar_event_move_points": 35.0,
                        "structural_selection_policy": "futures_led",
                        "futures_structure_status": status,
                        "futures_trend_failures": ("efficiency", "displacement"),
                        "futures_range_failures": ("center_crossings",),
                        "volatility_risk_confidence": risk,
                    },
                )
            )
        return manager

    manager = gate("structure_ambiguous")
    decision = manager.evaluate_trade(context=context)
    assert not decision.allowed
    assert decision.context_only_denial
    assert decision.intrabar_safety_status == "clear"
    assert decision.confirmed_completed_bars == 0

    quote["timestamp_ms"] = (now - 10) * 1000
    decision = manager.evaluate_trade(context=context)
    assert not decision.allowed and not decision.context_only_denial
    assert decision.intrabar_safety_status == "unavailable"

    quote.update(timestamp_ms=now * 1000, ltp=25040.0)
    decision = manager.evaluate_trade(context=context)
    assert not decision.allowed and not decision.context_only_denial
    assert decision.intrabar_safety_status == "shock"
    assert "regime_block_intrabar_spot_shock" in decision.reasons
    quote["ltp"] = 25000.0
    decision = manager.evaluate_trade(context=context)
    assert decision.intrabar_safety_status == "shock"
    assert not decision.context_only_denial

    for status, risk, reason in (
        ("paired_evidence_unavailable", 0.0, "futures_structure_unconfirmed"),
        ("structure_ambiguous", 0.2, "futures_structure_unconfirmed"),
        ("structure_ambiguous", 0.0, "insufficient_regime_features"),
    ):
        decision = gate(status, risk, reason).evaluate_trade(context=context)
        assert not decision.allowed and not decision.context_only_denial
        assert decision.intrabar_safety_status == "not_evaluated"


def test_live_structural_context_retest_requires_native_scope_and_current_safety(
    monkeypatch,
):
    from types import SimpleNamespace

    now = 1_800_000_125.0
    monkeypatch.setattr(time, "time", lambda: now)
    for key, value in {
        "EXECUTION_MODE": "LIVE",
        "ENABLE_LIVE": "true",
        "ENABLE_GUARDED_VWAP_LIVE": "true",
        "REGIME_CONTEXT_ONLY_LIVE": "false",
        "ALLOW_REAL_BROKER": "true",
        "PAPER__ENABLED": "false",
        "PAPER_MODE": "false",
        "SHADOW_MODE": "false",
        "BROKER_SIMULATION": "false",
        "REPLAY_ISOLATED_PROCESS": "false",
    }.items():
        monkeypatch.setenv(key, value)
    quote = {"symbol": "NSE:NIFTY", "ltp": 25000.0, "timestamp_ms": now * 1000}
    context = {"symbol": "NFO:NIFTY2691523400CE", "vwap_retest_probe": True}

    def gate(**updates):
        mgr = MarketRegimeManager(
            MarketRegimeDetector(),
            datahub=SimpleNamespace(get_quote=lambda _s, **_kw: quote),
            regime_settings={"symbol": "NSE:NIFTY", "require_completed_evidence": True},
        )
        for age in (125, 65):
            stamp = now - age
            mgr.ingest_snapshot(
                RegimeSnapshot(
                    "NSE:NIFTY",
                    "unknown",
                    0.0,
                    "futures_structure_unconfirmed",
                    stamp + 60,
                    {
                        "completed_bar_timestamp": stamp,
                        "completed_reference_price": 25000.0,
                        "intrabar_event_move_points": 35.0,
                        "structural_selection_policy": "futures_led",
                        "futures_structure_status": "structure_ambiguous",
                        "futures_trend_failures": ("efficiency", "displacement"),
                        "futures_range_failures": ("center_crossings",),
                        "volatility_risk_confidence": 0.0,
                        **updates,
                    },
                )
            )
        return mgr

    mgr = gate()
    stable = mgr.get_latest_snapshot()
    decision = mgr.evaluate_trade(context=context)
    assert decision.allowed, decision.reasons
    assert "regime_guarded_structural_context_retest" in decision.reasons
    assert decision.intrabar_safety_status == "clear"
    assert decision.confirmed_completed_bars == 0
    assert mgr.get_latest_snapshot() is stable
    assert mgr.get_directional_evaluation_generation() == (
        "regime_early_evaluation",
        int(now - 65),
        "structural_context_unknown",
    )
    assert not mgr.can_trade(context={"symbol": context["symbol"]})
    assert mgr.can_trade(
        context=context,
        expected_regime="UNKNOWN",
        expected_completed_bar_timestamp=now - 65,
    )
    assert not mgr.can_trade(
        context=context,
        expected_regime="UNKNOWN",
        expected_completed_bar_timestamp=now - 125,
    )
    for change in (
        {"futures_structure_status": "paired_evidence_unavailable"},
        {"volatility_risk_confidence": 0.2},
        {"futures_range_failures": ()},
    ):
        assert not gate(**change).can_trade(context=context)
    quote["timestamp_ms"] = (now - 10) * 1000
    assert not mgr.can_trade(context=context)
    quote.update(timestamp_ms=now * 1000, ltp=25040.0)
    assert not mgr.can_trade(context=context)
    assert "regime_block_intrabar_spot_shock" in mgr.get_filter_reasons()
    quote["ltp"] = 25000.0
    assert not mgr.can_trade(context=context)


@pytest.mark.parametrize("regime", ["unknown", "low_activity", "range", "trend"])
def test_context_only_live_decision_uses_safety_not_label(monkeypatch, regime):
    from types import SimpleNamespace

    now = 1_800_000_125.0
    monkeypatch.setattr(time, "time", lambda: now)
    for key, value in {
        "EXECUTION_MODE": "LIVE",
        "ENABLE_LIVE": "true",
        "REGIME_CONTEXT_ONLY_LIVE": "true",
        "ALLOW_REAL_BROKER": "true",
        "PAPER__ENABLED": "false",
        "PAPER_MODE": "false",
        "SHADOW_MODE": "false",
        "BROKER_SIMULATION": "false",
        "REPLAY_ISOLATED_PROCESS": "false",
        "ENABLE_GUARDED_VWAP_LIVE": "true",
    }.items():
        monkeypatch.setenv(key, value)
    quote = {"symbol": "NSE:NIFTY", "ltp": 25000.0, "timestamp_ms": now * 1000}
    context = {"symbol": "NFO:NIFTY2691523400CE", "context_only_live": True}

    def gate(**updates):
        mgr = MarketRegimeManager(
            MarketRegimeDetector(),
            datahub=SimpleNamespace(get_quote=lambda _s, **_kw: quote),
            regime_settings={"symbol": "NSE:NIFTY", "require_completed_evidence": True},
        )
        stamp = now - 65
        mgr.ingest_snapshot(
            RegimeSnapshot(
                "NSE:NIFTY",
                regime,
                0.0 if regime == "unknown" else 0.65,
                "futures_structure_unconfirmed" if regime == "unknown" else "context",
                stamp + 60,
                {
                    "completed_bar_timestamp": stamp,
                    "completed_reference_price": 25000.0,
                    "intrabar_event_move_points": 35.0,
                    "structural_selection_policy": "futures_led",
                    "futures_context_data_ready": True,
                    "futures_context_hazard": False,
                    "volatility_risk_confidence": 0.0,
                    **updates,
                },
            )
        )
        return mgr

    mgr = gate()
    decision = mgr.evaluate_trade(context=context)
    assert decision.allowed, decision.reasons
    assert decision.context_only_live
    assert decision.regime == regime
    assert decision.intrabar_safety_status == "clear"
    assert decision.confirmed_completed_bars == 0
    if regime in {"unknown", "low_activity"}:
        assert mgr.get_directional_evaluation_generation() == (
            "regime_early_evaluation",
            int(now - 65),
            "context_safety_ready",
        )
    final = {**context, "context_only_required": True}
    assert mgr.can_trade(
        context=final,
        expected_regime="TREND",
        expected_completed_bar_timestamp=now - 65,
    )
    assert not mgr.can_trade(
        context=final,
        expected_regime="TREND",
        expected_completed_bar_timestamp=now - 125,
    )
    for change in (
        {"futures_context_data_ready": False},
        {"futures_context_hazard": True},
        {"volatility_risk_confidence": 0.2},
    ):
        assert not gate(**change).can_trade(context=final)
    quote["timestamp_ms"] = (now - 10) * 1000
    assert not mgr.can_trade(context=final)
    quote.update(timestamp_ms=now * 1000, ltp=25040.0)
    assert not mgr.can_trade(context=final)
    assert "regime_block_intrabar_spot_shock" in mgr.get_filter_reasons()
    quote["ltp"] = 25000.0
    assert not mgr.can_trade(context=final)
    monkeypatch.setenv("REGIME_CONTEXT_ONLY_LIVE", "false")
    assert not gate().can_trade(context=final)


@pytest.mark.parametrize(
    "unsafe_evidence",
    [
        {"futures_context_data_ready": False},
        {"futures_context_hazard": True},
        {"volatility_risk_confidence": 0.2},
        {"volatility_risk_confidence": None},
    ],
)
def test_live_context_request_cannot_fall_back_to_legacy_label(
    monkeypatch, unsafe_evidence
) -> None:
    from types import SimpleNamespace

    now = 1_800_000_125.0
    monkeypatch.setattr(time, "time", lambda: now)
    for key, value in {
        "EXECUTION_MODE": "LIVE",
        "ENABLE_LIVE": "true",
        "REGIME_CONTEXT_ONLY_LIVE": "true",
        "ALLOW_REAL_BROKER": "true",
        "PAPER__ENABLED": "false",
        "PAPER_MODE": "false",
        "SHADOW_MODE": "false",
        "BROKER_SIMULATION": "false",
        "REPLAY_ISOLATED_PROCESS": "false",
    }.items():
        monkeypatch.setenv(key, value)
    quote = {"symbol": "NSE:NIFTY", "ltp": 25000.0, "timestamp_ms": now * 1000}
    manager = MarketRegimeManager(
        MarketRegimeDetector(),
        datahub=SimpleNamespace(get_quote=lambda _s, **_kw: quote),
        regime_settings={"symbol": "NSE:NIFTY", "require_completed_evidence": True},
        transition_confirmations=2,
    )
    for offset in (185, 125, 65):
        stamp = now - offset
        evidence = {
            "completed_bar_timestamp": stamp,
            "completed_reference_price": 25000.0,
            "intrabar_event_move_points": 35.0,
            "structural_selection_policy": "futures_led",
            "futures_context_data_ready": True,
            "futures_context_hazard": False,
            "volatility_risk_confidence": 0.0,
        }
        if offset == 65:
            evidence.update(unsafe_evidence)
        manager.ingest_snapshot(
            RegimeSnapshot("NSE:NIFTY", "trend", 0.8, "context", stamp + 60, evidence)
        )
    assert manager.get_latest_snapshot().regime == "trend"
    decision = manager.evaluate_trade(
        context={"symbol": "NFO:NIFTY2691523400CE", "context_only_live": True}
    )
    assert not decision.allowed, decision.reasons
    # The stable label must not mask a same-bar safety readiness change.
    assert manager.get_directional_evaluation_generation() is None
    recovered = {
        "completed_bar_timestamp": now - 65,
        "completed_reference_price": 25000.0,
        "intrabar_event_move_points": 35.0,
        "structural_selection_policy": "futures_led",
        "futures_context_data_ready": True,
        "futures_context_hazard": False,
        "volatility_risk_confidence": 0.0,
    }
    manager.ingest_snapshot(
        RegimeSnapshot("NSE:NIFTY", "trend", 0.8, "context", now - 4, recovered)
    )
    assert manager.get_directional_evaluation_generation() is not None
    assert manager.can_trade(
        context={"symbol": "NFO:NIFTY2691523400CE", "context_only_live": True}
    )


def test_required_context_proof_cannot_be_bypassed_by_legacy_mode(monkeypatch) -> None:
    monkeypatch.setenv("REGIME_CONTEXT_ONLY_LIVE", "false")
    manager = MarketRegimeManager(MarketRegimeDetector())
    manager.set_regime_filter_bypass(True)
    assert manager.can_trade()
    decision = manager.evaluate_trade(context={"context_only_required": True})
    assert not decision.allowed
    assert "regime_context_safety_revalidation_failed" in decision.reasons


def test_pending_retest_reports_context_safety_failure_as_primary(monkeypatch) -> None:
    from types import SimpleNamespace

    now = 1_800_000_125.0
    monkeypatch.setattr(time, "time", lambda: now)
    for key, value in {
        "EXECUTION_MODE": "LIVE",
        "ENABLE_LIVE": "true",
        "REGIME_CONTEXT_ONLY_LIVE": "true",
        "ENABLE_GUARDED_VWAP_LIVE": "true",
        "ALLOW_REAL_BROKER": "true",
        "PAPER__ENABLED": "false",
        "PAPER_MODE": "false",
        "SHADOW_MODE": "false",
        "BROKER_SIMULATION": "false",
        "REPLAY_ISOLATED_PROCESS": "false",
    }.items():
        monkeypatch.setenv(key, value)
    quote = {"symbol": "NSE:NIFTY", "ltp": 25000.0, "timestamp_ms": now * 1000}
    manager = MarketRegimeManager(
        MarketRegimeDetector(),
        datahub=SimpleNamespace(get_quote=lambda _s, **_kw: quote),
        regime_settings={"symbol": "NSE:NIFTY", "require_completed_evidence": True},
        transition_confirmations=2,
    )
    for offset, regime in ((185, "range"), (125, "range"), (65, "trend")):
        stamp = now - offset
        manager.ingest_snapshot(
            RegimeSnapshot(
                "NSE:NIFTY",
                regime,
                0.8,
                "futures_vwap_structure",
                stamp + 60,
                {
                    "completed_bar_timestamp": stamp,
                    "completed_reference_price": 25000.0,
                    "intrabar_event_move_points": 35.0,
                    "structural_selection_policy": "futures_led",
                    "futures_structure_side": "CE" if regime == "trend" else None,
                    "volatility_risk_confidence": 0.0,
                },
            )
        )
    decision = manager.evaluate_trade(
        context={
            "symbol": "NFO:NIFTY2691523400CE",
            "vwap_retest_probe": True,
            "context_only_live": True,
        }
    )
    assert not decision.allowed
    assert "regime_guarded_vwap_retest_only" in decision.reasons
    assert decision.reasons[0] == "regime_context_safety_revalidation_failed"
