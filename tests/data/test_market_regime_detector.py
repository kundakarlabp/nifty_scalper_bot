import pytest

from nifty_scalper_bot.data.market_regime import MarketRegimeDetector, RegimeParameters


def test_market_regime_detector_identifies_trend() -> None:
    detector = MarketRegimeDetector(RegimeParameters())
    snapshot = detector.evaluate(
        "NIFTY",
        {"trend_score": 0.75, "ema_fast": 102.0, "ema_slow": 100.0},
        {"atr": 12.0},
    )
    assert snapshot.regime == "trend"
    assert snapshot.adjustments["bias"] == "trend"
    assert snapshot.adjustments["display_regime"] == "trending"


def test_low_atr_alone_cannot_authorize_a_tradeable_range() -> None:
    detector = MarketRegimeDetector(RegimeParameters(atr_range_threshold=8.0))
    snapshot = detector.evaluate("NIFTY", {"atr": 4.0})
    assert snapshot.regime == "unknown"
    assert snapshot.reason == "range_evidence_unverified"
    assert snapshot.confidence == 0.0

    adx_only = detector.evaluate("NIFTY", {"atr": 4.0, "adx": 10.0})
    assert adx_only.regime == "unknown"


def test_low_adx_with_independent_flat_price_history_proves_range() -> None:
    detector = MarketRegimeDetector(RegimeParameters(atr_range_threshold=8.0))
    snapshot = detector.evaluate(
        "NIFTY",
        {"atr": 4.0, "adx": 10.0, "price_series": [100.0, 100.02, 100.01, 100.0]},
    )
    assert snapshot.regime == "range"
    assert snapshot.adjustments["bias"] == "neutral"
    assert snapshot.adjustments["display_regime"] == "ranging"


def test_low_adx_with_converged_emas_proves_range_without_history() -> None:
    detector = MarketRegimeDetector(RegimeParameters(atr_range_threshold=8.0))
    snapshot = detector.evaluate(
        "NIFTY", {"atr": 4.0, "adx": 10.0, "ema_fast": 100.01, "ema_slow": 100.0}
    )
    assert snapshot.regime == "range"


def test_market_regime_detector_broadcasts_events() -> None:
    detector = MarketRegimeDetector(RegimeParameters())
    captured: list[str] = []
    queue_ref = detector.register_queue()
    detector.subscribe(lambda snap: captured.append(snap.regime))
    detector.evaluate("NIFTY", {"atr": 45.0}, {"atr": 45.0})
    assert captured[-1] == "event"
    queue_snapshot = queue_ref.get()
    assert queue_snapshot.regime == "event"
    assert queue_snapshot.adjustments["display_regime"] == "event-driven"


def test_market_regime_detector_snapshot_fallback() -> None:
    detector = MarketRegimeDetector(RegimeParameters())
    snapshot = detector.evaluate(
        "NIFTY",
        {"volume_ratio": 1.3},
        {
            "ema_fast": 105.0,
            "ema_slow": 100.0,
            "trend_score": 0.72,
            "volume_ratio": 1.3,
        },
    )
    assert snapshot.regime == "trend"
    assert snapshot.confidence >= 0.6
    assert snapshot.adjustments["display_regime"] == "trending"


def test_market_regime_detector_uses_price_momentum() -> None:
    detector = MarketRegimeDetector(RegimeParameters(price_momentum_trend=0.002))
    snapshot = detector.evaluate(
        "NIFTY",
        {
            "price_series": [100.0, 100.5, 101.4],
            "volume_ratio": 1.1,
        },
        None,
    )
    assert snapshot.regime == "trend"
    assert snapshot.adjustments["display_regime"] == "trending"
    assert snapshot.reason in {
        "momentum_trending",
        "adx_momentum_alignment",
        "ema_divergence",
    }


def test_market_regime_detector_realized_volatility_flags_event() -> None:
    detector = MarketRegimeDetector(RegimeParameters(iv_realized_gap_event=10.0))
    snapshot = detector.evaluate(
        "NIFTY",
        {
            "iv_rank": 85.0,
            "realized_volatility": 0.3,
        },
        None,
    )
    assert snapshot.regime == "event"
    assert snapshot.reason == "iv_realized_gap"
    assert snapshot.adjustments["display_regime"] == "event-driven"


def test_market_regime_detector_realized_volatility_flags_volatile() -> None:
    detector = MarketRegimeDetector(
        RegimeParameters(realized_vol_volatile_threshold=28.0)
    )
    snapshot = detector.evaluate(
        "NIFTY",
        {
            "realized_volatility": 0.35,
            "volume_ratio": 1.0,
        },
        None,
    )
    assert snapshot.regime == "volatile"
    assert snapshot.adjustments["display_regime"] == "volatile"
    assert snapshot.reason in {
        "realized_vol_high",
        "atr_above_volatile",
        "momentum_spike",
    }


def test_missing_regime_features_are_unknown_not_range() -> None:
    detector = MarketRegimeDetector(RegimeParameters())

    snapshot = detector.evaluate("NIFTY", {"price": 22750.0})

    assert snapshot.regime == "unknown"
    assert snapshot.confidence == 0.0
    assert snapshot.reason == "insufficient_regime_features"


def test_quiet_tape_requires_low_volume_and_flat_trend_proof() -> None:
    detector = MarketRegimeDetector(RegimeParameters())
    quiet = detector.evaluate(
        "NIFTY",
        {"adx": 10.0, "volume_ratio": 0.4, "price_series": [100.0, 100.01]},
    )
    assert quiet.regime == "low_activity"
    assert quiet.reason == "low_volume_flat_trend_confirmed"
    assert quiet.adjustments["display_regime"] == "low activity"
    assert quiet.adjustments["sizing_multiplier"] <= 1.0

    # Low volume without independent trend/momentum evidence is not enough.
    insufficient = detector.evaluate("NIFTY", {"volume_ratio": 0.4})
    assert insufficient.regime != "low_activity"


def test_choppy_and_normal_labels_do_not_authorize_mean_reversion() -> None:
    from nifty_scalper_bot.config.regime_ontology import MarketRegime, normalize_regime

    assert normalize_regime("CHOPPY") is MarketRegime.UNKNOWN
    assert normalize_regime("NORMAL") is MarketRegime.UNKNOWN


def test_canonical_adx_units_and_volume_are_not_directional_proof() -> None:
    detector = MarketRegimeDetector()
    quiet = detector.evaluate(
        "NIFTY",
        {"adx": 0.75, "atr": 4.0, "price_series": [25000.0, 25000.5, 25000.0]},
    )
    assert quiet.regime == "range"
    assert detector.evaluate("NIFTY", {"volume_ratio": 1.2}).regime == "unknown"


def test_nonfinite_and_boolean_features_cannot_manufacture_regime() -> None:
    detector = MarketRegimeDetector()
    for features in (
        {"adx": float("inf"), "atr": float("nan")},
        {"adx": True, "atr": False},
        {"price_series": [25000.0, float("nan"), 25500.0]},
    ):
        assert detector.evaluate("NIFTY", features).regime == "unknown"


def test_independent_volatility_hazard_cannot_be_hidden_by_trend_score() -> None:
    from nifty_scalper_bot.core.market_regime_manager import MarketRegimeManager

    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector)
    snapshot = detector.evaluate(
        "NIFTY",
        {
            "adx": 60.0,
            "price_series": [25000.0, 25300.0],
            "realized_volatility": 100.0,
        },
    )
    assert snapshot.regime == "trend"
    assert snapshot.adjustments["volatility_risk_confidence"] >= 0.95
    assert not manager.can_trade()
    assert "regime_block_independent_volatile" in manager.get_filter_reasons()


def test_normalised_atr_cannot_weaken_original_volatility_protection() -> None:
    detector = MarketRegimeDetector()
    for price, expected in ((20000.0, 25.0), (30000.0, 20.0)):
        snapshot = detector.evaluate(
            "NIFTY",
            {
                "price": price,
                "atr": 20.0,
                "completed_bar_timestamp": 60.0,
                "verified_completed_bars": 28.0,
            },
        )
        assert snapshot.adjustments["effective_atr_reference_points"] == expected

    legacy = detector.evaluate(
        "NIFTY", {"price": 100.0, "atr": 14.0, "completed_bar_timestamp": 0.0}
    )
    assert legacy.adjustments["effective_atr_reference_points"] == 14.0


def test_intermediate_adx_structural_candidates_do_not_authorize_live_regime() -> None:
    detector = MarketRegimeDetector()
    inputs = {
        "adx": 20.0,
        "atr": 6.0,
        "price": 25000.0,
        "price_series": [24998.0, 25000.0],
        "ema_fast": 25005.0,
        "ema_slow": 25000.0,
        "completed_bar_timestamp": 60.0,
        "verified_completed_bars": 35.0,
        "local_30bar_directional_efficiency": 0.2,
        "local_30bar_displacement_atr": 0.5,
        "local_30bar_center_crossings": 4.0,
    }
    result = detector.evaluate("NIFTY", inputs)
    assert result.regime == "unknown"
    assert result.adjustments["shadow_transition_candidate"] == "RANGE"
    directional = dict(inputs)
    directional.update(
        local_30bar_directional_efficiency=0.7,
        local_30bar_displacement_atr=2.5,
    )
    result = detector.evaluate("NIFTY", directional)
    assert result.regime == "unknown"
    assert result.adjustments["shadow_transition_candidate"] == "TREND"
    directional["verified_completed_bars"] = 10
    result = detector.evaluate("NIFTY", directional)
    assert result.adjustments["shadow_transition_candidate"] is None


def test_multihorizon_adx_candidate_preserves_live_and_local_range() -> None:
    detector = MarketRegimeDetector()
    inputs = {
        "adx": 20.0,
        "atr": 6.0,
        "price": 25000.0,
        "price_series": [24998.0, 25000.0],
        "ema_fast": 25005.0,
        "ema_slow": 25000.0,
        "completed_bar_timestamp": 60.0,
        "verified_completed_bars": 60.0,
        "local_30bar_directional_efficiency": 0.45,
        "local_30bar_displacement_atr": 1.3,
        "local_30bar_center_crossings": 2.0,
        "broader_60bar_directional_efficiency": 0.5,
        "broader_60bar_displacement_atr": 3.0,
    }
    result = detector.evaluate("NIFTY", inputs)
    assert result.regime == "unknown"
    assert result.adjustments["shadow_transition_candidate"] is None
    assert result.adjustments["shadow_transition_candidate_v2"] == "TREND"
    assert result.adjustments["shadow_broader_trend_side"] == "CE"

    bear = dict(
        inputs,
        ema_fast=24995.0,
        local_30bar_displacement_atr=-1.3,
        broader_60bar_displacement_atr=-3.0,
    )
    result = detector.evaluate("NIFTY", bear)
    assert result.regime == "unknown"
    assert result.adjustments["shadow_transition_candidate_v2"] == "TREND"
    assert result.adjustments["shadow_broader_trend_side"] == "PE"

    for overrides in (
        {"verified_completed_bars": 59.0},
        {"completed_bar_timestamp": 0.0},
        {"broader_60bar_displacement_atr": -3.0},
        {"broader_60bar_directional_efficiency": 1.1},
    ):
        result = detector.evaluate("NIFTY", dict(inputs, **overrides))
        assert result.regime == "unknown"
        assert result.adjustments["shadow_transition_candidate_v2"] is None

    local_range = dict(
        inputs,
        local_30bar_directional_efficiency=0.2,
        local_30bar_displacement_atr=0.5,
        local_30bar_center_crossings=4.0,
    )
    result = detector.evaluate("NIFTY", local_range)
    assert result.regime == "unknown"
    assert result.adjustments["shadow_transition_candidate_v2"] == "RANGE"
    assert result.adjustments["shadow_broader_trend_side"] == "CE"

    shock = detector.evaluate("NIFTY", dict(inputs, atr=40.0))
    assert shock.regime == "event"
    assert shock.adjustments["shadow_transition_candidate_v2"] is None


def test_directional_volatile_candidate_preserves_canonical_hazard() -> None:
    detector = MarketRegimeDetector()
    inputs = {
        "adx": 20.0,
        "atr": 26.0,
        "price": 25000.0,
        "price_series": [24990.0, 25000.0],
        "ema_fast": 25005.0,
        "ema_slow": 25000.0,
        "completed_bar_timestamp": 60.0,
        "verified_completed_bars": 35.0,
        "local_30bar_directional_efficiency": 0.7,
        "local_30bar_displacement_atr": 2.5,
        "local_30bar_center_crossings": 2.0,
    }
    result = detector.evaluate("NIFTY", inputs)
    assert result.regime == "volatile"
    assert result.adjustments["volatility_risk_confidence"] > 0
    assert result.adjustments["shadow_transition_candidate"] is None
    assert result.adjustments["shadow_transition_candidate_v2"] == "TREND"

    bear = dict(inputs, ema_fast=24995.0, local_30bar_displacement_atr=-2.5)
    assert (
        detector.evaluate("NIFTY", bear).adjustments["shadow_transition_candidate_v2"]
        == "TREND"
    )
    for overrides in (
        {"verified_completed_bars": 29.0},
        {"completed_bar_timestamp": 0.0},
        {"adx": 10.0},
        {"local_30bar_directional_efficiency": 0.2},
        {"local_30bar_displacement_atr": -2.5},
        {"atr": 40.0},
    ):
        snapshot = detector.evaluate("NIFTY", dict(inputs, **overrides))
        assert snapshot.adjustments["shadow_transition_candidate_v2"] is None


@pytest.mark.parametrize("production", [False, True])
def test_structural_selection_uses_canonical_router_and_preserves_risk(
    monkeypatch, production
) -> None:
    import time

    from nifty_scalper_bot.config.strategy_taxonomy import strategy_regime_eligible
    from nifty_scalper_bot.core.market_regime_manager import MarketRegimeManager

    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    with pytest.raises(ValueError, match="requires_isolation"):
        MarketRegimeDetector(structural_research=True)
    for key, value in {
        "EXECUTION_MODE": "LIVE_SIMULATION",
        "REPLAY_ISOLATED_PROCESS": "true",
        "ALLOW_REAL_BROKER": "false",
        "ALLOW_NETWORK": "false",
    }.items():
        monkeypatch.setenv(key, value)
    if production:
        monkeypatch.setenv("EXECUTION_MODE", "LIVE")
        detector = MarketRegimeDetector(structural_selection=True)
    else:
        detector = MarketRegimeDetector(structural_research=True)
    manager = MarketRegimeManager(
        detector,
        transition_confirmations=2,
        regime_settings={"symbol": "NIFTY", "require_completed_evidence": True},
    )
    stamp = int(time.time() // 60) * 60 - 120
    inputs = {
        "adx": 20.0,
        "atr": 6.0,
        "price": 25000.0,
        "price_series": [24998.0, 25000.0],
        "ema_fast": 25005.0,
        "ema_slow": 25000.0,
        "completed_bar_timestamp": float(stamp),
        "verified_completed_bars": 35.0,
        "local_30bar_directional_efficiency": 0.7,
        "local_30bar_displacement_atr": 2.5,
        "local_30bar_center_crossings": 2.0,
    }
    baseline = MarketRegimeDetector().evaluate("NIFTY", inputs)
    assert baseline.regime == "unknown"
    first = detector.evaluate("NIFTY", inputs)
    assert first.regime == "trend"
    assert first.adjustments["structural_selection_policy"] == (
        "production_v2" if production else "structural_v2"
    )
    assert first.reason == (
        "structural_live_v2" if production else "structural_research_v2"
    )
    assert first.adjustments["research_baseline_regime"] == "unknown"
    assert manager.get_current_regime() != "trend"
    detector.evaluate("NIFTY", inputs)
    assert manager.get_current_regime() != "trend"
    inputs["completed_bar_timestamp"] = float(stamp + 60)
    second = detector.evaluate("NIFTY", inputs)
    assert manager.get_current_regime() == "trend"
    assert strategy_regime_eligible("VWAPPro", second.regime)
    assert not strategy_regime_eligible("RangeVWAPReclaim", second.regime)

    volatile_inputs = dict(inputs, atr=26.0)
    volatile = MarketRegimeDetector().evaluate("NIFTY", volatile_inputs)
    promoted = detector.evaluate("NIFTY", volatile_inputs)
    assert volatile.regime == "volatile"
    assert promoted.regime == "trend"
    assert promoted.adjustments["volatility_risk_confidence"] >= volatile.confidence
    assert (
        promoted.adjustments["sizing_multiplier"]
        <= volatile.adjustments["sizing_multiplier"]
    )
    manager.block_thresholds["volatile"] = 0.70
    assert not manager.can_trade()
    assert "regime_block_independent_volatile" in manager.get_filter_reasons()

    stale = detector.evaluate(
        "NIFTY", dict(inputs, completed_bar_timestamp=float(stamp - 180))
    )
    assert stale.regime == "unknown"
    assert detector.evaluate("NIFTY", dict(inputs, atr=40.0)).regime == "event"

    range_inputs = dict(
        inputs,
        local_30bar_directional_efficiency=0.2,
        local_30bar_displacement_atr=0.5,
        local_30bar_center_crossings=3.0,
    )
    selected_range = detector.evaluate("NIFTY", range_inputs)
    assert selected_range.regime == "range"
    assert strategy_regime_eligible("RangeVWAPReclaim", selected_range.regime)
    assert not strategy_regime_eligible("VWAPPro", selected_range.regime)
    assert MarketRegimeDetector().evaluate("NIFTY", range_inputs).regime == "unknown"


def test_local_range_displacement_ablation_is_isolated(monkeypatch) -> None:
    import time

    for key, value in {
        "EXECUTION_MODE": "LIVE_SIMULATION",
        "REPLAY_ISOLATED_PROCESS": "true",
        "ENABLE_RANGE_VWAP_REPLAY": "true",
        "RANGE_VWAP_LOCAL_REPLAY": "true",
        "BROKER_SIMULATION": "true",
        "ALLOW_REAL_BROKER": "false",
        "ALLOW_NETWORK": "false",
        "ENABLE_LIVE": "false",
        "ENABLE_LIVE_TRADING": "false",
        "ORDERS__ENABLE_LIVE": "false",
        "PAPER__ENABLED": "false",
        "PAPER_MODE": "false",
        "SHADOW_MODE": "false",
    }.items():
        monkeypatch.setenv(key, value)
    stamp = int(time.time() // 60) * 60 - 60
    inputs = {
        "adx": 20.0,
        "atr": 6.0,
        "price": 25000.0,
        "price_series": [24998.0, 25000.0],
        "ema_fast": 25005.0,
        "ema_slow": 25000.0,
        "completed_bar_timestamp": float(stamp),
        "verified_completed_bars": 35.0,
        "local_30bar_directional_efficiency": 0.2,
        "local_30bar_displacement_atr": 2.5,
        "local_30bar_center_crossings": 3.0,
    }
    detector = MarketRegimeDetector(structural_research=True)
    assert detector.evaluate("NIFTY", inputs).regime == "range"
    assert detector.evaluate("NIFTY", dict(inputs, atr=40.0)).regime == "event"
    assert (
        detector.evaluate(
            "NIFTY", dict(inputs, local_30bar_center_crossings=1.0)
        ).regime
        == "unknown"
    )
    monkeypatch.setenv("ALLOW_NETWORK", "true")
    assert detector.evaluate("NIFTY", inputs).regime == "unknown"
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    live = MarketRegimeDetector(structural_selection=True)
    assert live.evaluate("NIFTY", inputs).regime == "unknown"


def test_volume_spike_alone_cannot_establish_price_volatility() -> None:
    detector = MarketRegimeDetector()
    for volume in (2.0, 5.0, 100.0):
        missing = detector.evaluate("NIFTY", {"volume_ratio": volume})
        assert missing.regime == "unknown"
        assert missing.adjustments["volatility_risk_confidence"] == 0.0
        quiet = detector.evaluate(
            "NIFTY",
            {
                "adx": 10.0,
                "atr": 6.0,
                "price_series": [25000.0, 25001.0],
                "realized_volatility": 5.0,
                "volume_ratio": volume,
            },
        )
        assert quiet.regime == "range"
        assert quiet.adjustments["volatility_risk_confidence"] == 0.0


def test_volume_correction_preserves_independent_price_hazards() -> None:
    detector = MarketRegimeDetector()
    volatile = detector.evaluate(
        "NIFTY",
        {"atr": 30.0, "volume_ratio": 100.0, "adx": 10.0},
    )
    assert volatile.regime == "volatile"
    assert volatile.adjustments["volatility_risk_confidence"] >= 0.74

    event = detector.evaluate(
        "NIFTY",
        {
            "price_series": [25000.0, 25250.0],
            "realized_volatility": 50.0,
            "volume_ratio": 3.0,
        },
    )
    assert event.regime == "event"
    assert event.reason == "volume_price_spike"


@pytest.mark.parametrize("side", [1, -1])
def test_shadow_continuation_confirms_distinct_adjacent_same_side_only(side) -> None:
    import time

    from nifty_scalper_bot.core.market_regime_manager import MarketRegimeManager

    stamp = int(time.time() // 60) * 60 - 120
    detector = MarketRegimeDetector(structural_selection=True)
    manager = MarketRegimeManager(
        detector,
        transition_confirmations=2,
        regime_settings={"symbol": "NIFTY", "require_completed_evidence": True},
    )
    inputs = {
        "adx": 24.9,
        "atr": 6.0,
        "price": 25000.0,
        "price_series": [24998.0, 25000.0],
        "ema_fast": 25000.0 + side * 5,
        "ema_slow": 25000.0,
        "completed_bar_timestamp": float(stamp),
        "verified_completed_bars": 104.0,
        "local_30bar_directional_efficiency": 0.388,
        "local_30bar_displacement_atr": side * 6.16,
        "local_30bar_center_crossings": 1.0,
    }
    first = detector.evaluate("NIFTY", inputs)
    assert first.regime == "unknown"
    assert first.adjustments["shadow_continuation_side"] == (
        "CE" if side == 1 else "PE"
    )
    assert first.adjustments["shadow_continuation_confirmed"] is False
    assert (
        detector.evaluate("NIFTY", inputs).adjustments["shadow_continuation_confirmed"]
        is False
    )
    second_inputs = dict(
        inputs,
        completed_bar_timestamp=float(stamp + 60),
        local_30bar_directional_efficiency=0.419,
        local_30bar_displacement_atr=side * 6.68,
    )
    second = detector.evaluate("NIFTY", second_inputs)
    assert second.adjustments["shadow_continuation_confirmed"] is True
    assert second.regime == "unknown"
    assert not manager.can_trade()
    assert "regime_unknown" in manager.get_filter_reasons()

    opposite = dict(
        second_inputs,
        ema_fast=25000.0 - side * 5,
        local_30bar_displacement_atr=-side * 6.68,
    )
    assert (
        detector.evaluate("NIFTY", opposite).adjustments[
            "shadow_continuation_confirmed"
        ]
        is False
    )


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"ema_fast": None}, "insufficient_regime_features"),
        ({"verified_completed_bars": 29.0}, "structural_evidence_incomplete"),
        ({"completed_bar_timestamp": 60.0}, "structural_evidence_incomplete"),
        (
            {"local_30bar_directional_efficiency": 0.34},
            "directional_structure_ambiguous",
        ),
        ({"local_30bar_displacement_atr": 2.9}, "directional_structure_ambiguous"),
        ({"local_30bar_center_crossings": 3.0}, "directional_structure_ambiguous"),
        ({"ema_fast": 24995.0}, "structural_direction_conflict"),
    ],
)
def test_shadow_continuation_distinguishes_unknown_evidence(
    overrides, expected
) -> None:
    import time

    detector = MarketRegimeDetector(structural_selection=True)
    inputs = {
        "adx": 24.9,
        "atr": 6.0,
        "price": 25000.0,
        "price_series": [24998.0, 25000.0],
        "ema_fast": 25005.0,
        "ema_slow": 25000.0,
        "completed_bar_timestamp": float(int(time.time() // 60) * 60 - 60),
        "verified_completed_bars": 104.0,
        "local_30bar_directional_efficiency": 0.388,
        "local_30bar_displacement_atr": 6.16,
        "local_30bar_center_crossings": 1.0,
    }
    result = detector.evaluate("NIFTY", dict(inputs, **overrides))
    assert result.regime == "unknown"
    assert result.adjustments["shadow_continuation_status"] == expected
    assert result.adjustments["shadow_continuation_side"] is None
    shock = detector.evaluate("NIFTY", dict(inputs, atr=40.0))
    assert shock.regime == "event"
    assert "shadow_continuation_side" not in shock.adjustments


@pytest.mark.parametrize(
    ("slope", "expected_regime", "expected_status", "expected_failures"),
    [
        # 21 Dec 11:36 recorded a complete range path; rolling VWAP drift alone
        # must not collapse that evidence to UNKNOWN / range_evidence_unverified.
        (-0.35386673382786116, "range", "range", ()),
        (-0.30, "range", "range", ()),
        (0.30, "range", "range", ()),
        (-0.299, "range", "range", ()),
        (0.25, "range", "range", ()),
        (-0.2, "range", "range", ()),
        (-0.19, "range", "range", ()),
        (None, "unknown", "structure_evidence_unavailable", None),
    ],
)
def test_futures_structure_diagnostics_preserve_admission(
    monkeypatch, slope, expected_regime, expected_status, expected_failures
) -> None:
    from nifty_scalper_bot.core import market_regime as module

    # Recorded 21 Dec 11:36 structural features; the short price history
    # is a deterministic flat-history fixture, not a historical-fill replay.
    stamp = 1797833100.0
    monkeypatch.setattr(module.time, "time", lambda: stamp + 61)
    monkeypatch.setattr(module, "futures_regime_enabled", lambda: True)
    monkeypatch.setattr(module, "futures_structure_v3_enabled", lambda: True)
    detector = MarketRegimeDetector()
    features = {
        "futures_regime_requested": 1.0,
        "completed_bar_timestamp": stamp,
        "verified_completed_bars": 141.0,
        "price": 25600.0,
        "price_series": [25600.0, 25600.0],
        "atr": 11.0,
        "adx": 18.8395,
        "ema_fast": 25600.0,
        "ema_slow": 25601.0,
        "volume_ratio": 0.872865275142315,
        "future_completed_bar_timestamp": stamp,
        "future_verified_completed_bars": 141.0,
        "future_price": 25640.0,
        "future_price_series": [25640.0, 25640.0],
        "future_atr": 11.426348150455786,
        "future_adx": 16.881946995438515,
        "future_ema_fast": 25639.65732676101,
        "future_ema_slow": 25643.507594852093,
        "future_local_30bar_directional_efficiency": 0.1101055806938225,
        "future_local_30bar_displacement_atr": -1.916622853744211,
        "future_local_30bar_center_crossings": 7.0,
        "future_regime_vwap": 25641.57931464174,
        "future_regime_vwap_slope_atr": slope,
    }
    snapshot = detector.evaluate("NSE:NIFTY", features)
    assert snapshot.regime == expected_regime
    assert snapshot.adjustments["futures_structure_status"] == expected_status
    assert snapshot.adjustments.get("futures_range_failures") == expected_failures
    assert snapshot.adjustments["futures_context_data_ready"] is True
    assert snapshot.adjustments["futures_context_hazard"] is False
    if expected_regime == "unknown":
        assert snapshot.confidence == 0.0
        assert snapshot.reason == "futures_range_evidence_unverified"
    else:
        assert snapshot.reason == "futures_vwap_structure"
        assert snapshot.confidence == 0.63

    if slope == 0.25:
        for override in (
            {"future_local_30bar_displacement_atr": 3.1},
            {"future_local_30bar_displacement_atr": -3.1},
            {"future_local_30bar_center_crossings": 2.0},
            {"future_local_30bar_directional_efficiency": 0.26},
            {"volume_ratio": 0.5},
        ):
            blocked = detector.evaluate("NSE:NIFTY", {**features, **override})
            assert blocked.regime == "unknown"
        with monkeypatch.context() as legacy:
            legacy.setattr(module, "futures_structure_v3_enabled", lambda: False)
            # Slope is corroboration, not a second range veto, once the
            # completed path is inefficient, bounded and crossing.
            assert detector.evaluate("NSE:NIFTY", features).regime == "range"

    # Missing spot or mismatched futures evidence must never inherit RANGE.
    missing_spot = detector.evaluate("NSE:NIFTY", {**features, "atr": None})
    assert missing_spot.regime == "unknown"
    assert missing_spot.adjustments["futures_structure_status"] == (
        "spot_reference_missing"
    )
    misaligned = detector.evaluate(
        "NSE:NIFTY", {**features, "future_completed_bar_timestamp": stamp - 60}
    )
    assert misaligned.regime == "unknown"
    assert misaligned.adjustments["futures_structure_status"] == (
        "paired_evidence_unavailable"
    )


def test_complete_futures_range_is_not_unknown_from_vwap_drift(monkeypatch) -> None:
    from nifty_scalper_bot.config.strategy_taxonomy import strategy_regime_eligible
    from nifty_scalper_bot.core import market_regime as module

    stamp = 1797833100.0
    monkeypatch.setattr(module.time, "time", lambda: stamp + 61)
    monkeypatch.setattr(module, "futures_regime_enabled", lambda: True)
    monkeypatch.setattr(module, "futures_structure_v3_enabled", lambda: True)
    detector = MarketRegimeDetector()
    features = {
        "futures_regime_requested": 1.0,
        "completed_bar_timestamp": stamp,
        "verified_completed_bars": 141.0,
        "price": 25600.0,
        "price_series": [25600.0, 25600.0],
        "atr": 11.0,
        "adx": 18.8395,
        "ema_fast": 25600.0,
        "ema_slow": 25601.0,
        "volume_ratio": 0.872865275142315,
        "future_completed_bar_timestamp": stamp,
        "future_verified_completed_bars": 141.0,
        "future_price": 25640.0,
        "future_price_series": [25640.0, 25640.0],
        "future_atr": 11.426348150455786,
        "future_adx": 16.881946995438515,
        "future_ema_fast": 25639.65732676101,
        "future_ema_slow": 25643.507594852093,
        "future_local_30bar_directional_efficiency": 0.1101055806938225,
        "future_local_30bar_displacement_atr": -1.916622853744211,
        "future_local_30bar_center_crossings": 7.0,
        "future_regime_vwap": 25641.57931464174,
        "future_regime_vwap_slope_atr": -0.35386673382786116,
    }
    snapshot = detector.evaluate("NSE:NIFTY", features)
    assert snapshot.regime == "range"
    assert snapshot.reason == "futures_vwap_structure"
    assert snapshot.adjustments["spot_baseline_regime"] == "unknown"
    assert strategy_regime_eligible("RangeVWAPReclaim", snapshot.regime)
    assert not strategy_regime_eligible("VWAPPro", snapshot.regime)

    missing_slope = detector.evaluate(
        "NSE:NIFTY", {**features, "future_regime_vwap_slope_atr": None}
    )
    assert missing_slope.regime == "unknown"
    assert missing_slope.reason == "futures_range_evidence_unverified"

    incomplete_crossings = detector.evaluate(
        "NSE:NIFTY", {**features, "future_local_30bar_center_crossings": 2.0}
    )
    assert incomplete_crossings.regime == "unknown"


_DEC21_STAMP = 1797833100.0


def _dec21_futures_features(**overrides: object) -> dict[str, object]:
    features: dict[str, object] = {
        "futures_regime_requested": 1.0,
        "completed_bar_timestamp": _DEC21_STAMP,
        "verified_completed_bars": 141.0,
        "price": 25600.0,
        "price_series": [25600.0, 25600.0],
        "atr": 11.0,
        "adx": 18.8395,
        "ema_fast": 25600.0,
        "ema_slow": 25601.0,
        "volume_ratio": 0.872865275142315,
        "future_completed_bar_timestamp": _DEC21_STAMP,
        "future_verified_completed_bars": 141.0,
        "future_price": 25640.0,
        "future_price_series": [25640.0, 25640.0],
        "future_atr": 11.426348150455786,
        "future_adx": 16.881946995438515,
        "future_ema_fast": 25639.65732676101,
        "future_ema_slow": 25643.507594852093,
        "future_local_30bar_directional_efficiency": 0.1101055806938225,
        "future_local_30bar_displacement_atr": -1.916622853744211,
        "future_local_30bar_center_crossings": 7.0,
        "future_regime_vwap": 25641.57931464174,
        "future_regime_vwap_slope_atr": -0.35386673382786116,
    }
    features.update(overrides)
    return features


def _futures_detector(monkeypatch: pytest.MonkeyPatch) -> MarketRegimeDetector:
    from nifty_scalper_bot.core import market_regime as module

    monkeypatch.setattr(module.time, "time", lambda: _DEC21_STAMP + 61)
    monkeypatch.setattr(module, "futures_regime_enabled", lambda: True)
    monkeypatch.setattr(module, "futures_structure_v3_enabled", lambda: True)
    return MarketRegimeDetector()


def _strategy_regime_rejection(name: str, regime: object) -> str | None:
    from nifty_scalper_bot.config.strategy_taxonomy import strategy_regime_eligible

    if strategy_regime_eligible(name, regime):
        return None
    return "strategy_regime_ineligible"


@pytest.mark.parametrize(
    ("label", "overrides"),
    [
        ("dec21", {}),
        (
            "upward_drift",
            {
                "future_local_30bar_displacement_atr": 1.916622853744211,
                "future_regime_vwap_slope_atr": 0.35386673382786116,
                "future_ema_fast": 25643.507594852093,
                "future_ema_slow": 25639.65732676101,
            },
        ),
        (
            "horizontal",
            {
                "future_local_30bar_displacement_atr": 0.05,
                "future_local_30bar_center_crossings": 8.0,
                "future_regime_vwap_slope_atr": 0.01,
            },
        ),
    ],
)
def test_complete_futures_range_shapes_select_range_vwap(
    monkeypatch: pytest.MonkeyPatch, label: str, overrides: dict[str, object]
) -> None:
    del label
    detector = _futures_detector(monkeypatch)
    snapshot = detector.evaluate("NSE:NIFTY", _dec21_futures_features(**overrides))
    assert snapshot.regime == "range"
    assert snapshot.reason == "futures_vwap_structure"
    assert snapshot.adjustments["futures_structure_status"] == "range"
    assert snapshot.adjustments["futures_range_failures"] == ()
    assert _strategy_regime_rejection("RangeVWAPReclaim", snapshot.regime) is None
    assert (
        _strategy_regime_rejection("VWAPPro", snapshot.regime)
        == "strategy_regime_ineligible"
    )


def test_established_futures_trend_keeps_vwap_pro_eligibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = _futures_detector(monkeypatch)
    snapshot = detector.evaluate(
        "NSE:NIFTY",
        _dec21_futures_features(
            future_adx=28.0,
            future_ema_fast=25680.0,
            future_ema_slow=25620.0,
            future_price=25690.0,
            future_price_series=[25620.0, 25650.0, 25690.0],
            future_local_30bar_directional_efficiency=0.62,
            future_local_30bar_displacement_atr=2.8,
            future_local_30bar_center_crossings=1.0,
            future_regime_vwap=25650.0,
            future_regime_vwap_slope_atr=0.25,
        ),
    )
    assert snapshot.regime == "trend"
    assert snapshot.reason == "futures_vwap_structure"
    assert snapshot.adjustments["futures_structure_side"] == "CE"
    assert _strategy_regime_rejection("VWAPPro", snapshot.regime) is None
    assert (
        _strategy_regime_rejection("RangeVWAPReclaim", snapshot.regime)
        == "strategy_regime_ineligible"
    )


def test_range_breakout_and_volatility_cannot_keep_range_from_old_crossings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = _futures_detector(monkeypatch)
    breakout = detector.evaluate(
        "NSE:NIFTY",
        _dec21_futures_features(
            future_local_30bar_directional_efficiency=0.55,
            future_local_30bar_displacement_atr=2.6,
            future_local_30bar_center_crossings=4.0,
            future_ema_fast=25680.0,
            future_ema_slow=25630.0,
            future_price=25690.0,
            future_regime_vwap=25640.0,
            future_regime_vwap_slope_atr=0.40,
        ),
    )
    assert breakout.regime == "trend"
    assert breakout.reason == "futures_vwap_structure"
    assert breakout.adjustments["futures_range_failures"] == ("efficiency",)

    displaced = detector.evaluate(
        "NSE:NIFTY",
        _dec21_futures_features(future_local_30bar_displacement_atr=-3.01),
    )
    assert displaced.regime == "unknown"
    assert displaced.adjustments["futures_range_failures"] == ("displacement",)

    volatile = detector.evaluate(
        "NSE:NIFTY",
        _dec21_futures_features(future_atr=26.0),
    )
    assert volatile.regime == "volatile"
    assert volatile.reason == "futures_atr_above_volatile"
    assert volatile.adjustments["futures_structure_status"] == (
        "safety_regime_preempts_structure"
    )
    assert _strategy_regime_rejection("RangeVWAPReclaim", volatile.regime) == (
        "strategy_regime_ineligible"
    )
    assert _strategy_regime_rejection("VWAPPro", volatile.regime) == (
        "strategy_regime_ineligible"
    )


@pytest.mark.parametrize(
    ("overrides", "reason", "status"),
    [
        (
            {"future_completed_bar_timestamp": _DEC21_STAMP - 60},
            "futures_evidence_unavailable",
            "paired_evidence_unavailable",
        ),
        (
            {"future_verified_completed_bars": None},
            "futures_evidence_unavailable",
            "paired_evidence_unavailable",
        ),
        (
            {"future_verified_completed_bars": 29.0},
            "futures_range_evidence_unverified",
            "structure_evidence_unavailable",
        ),
        (
            {"future_regime_vwap_slope_atr": None},
            "futures_range_evidence_unverified",
            "structure_evidence_unavailable",
        ),
        (
            {"future_regime_vwap": None},
            "futures_range_evidence_unverified",
            "structure_evidence_unavailable",
        ),
    ],
)
def test_incomplete_futures_structure_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object],
    reason: str,
    status: str,
) -> None:
    from nifty_scalper_bot.core import market_regime as module

    detector = _futures_detector(monkeypatch)
    if overrides.get("future_completed_bar_timestamp") == _DEC21_STAMP - 60:
        monkeypatch.setattr(module.time, "time", lambda: _DEC21_STAMP + 61)
    snapshot = detector.evaluate("NSE:NIFTY", _dec21_futures_features(**overrides))
    assert snapshot.regime == "unknown"
    assert snapshot.reason == reason
    assert snapshot.adjustments["futures_structure_status"] == status
    assert snapshot.confidence == 0.0
    assert _strategy_regime_rejection("RangeVWAPReclaim", snapshot.regime) == (
        "strategy_regime_ineligible"
    )
    assert _strategy_regime_rejection("VWAPPro", snapshot.regime) == (
        "strategy_regime_ineligible"
    )

    stale = detector.evaluate("NSE:NIFTY", _dec21_futures_features())
    monkeypatch.setattr(module.time, "time", lambda: _DEC21_STAMP + 200)
    aged = detector.evaluate("NSE:NIFTY", _dec21_futures_features())
    assert stale.regime == "range"
    assert aged.regime == "unknown"
    assert aged.reason == "futures_evidence_unavailable"


@pytest.mark.parametrize(
    ("overrides", "regime", "failures"),
    [
        ({"future_local_30bar_directional_efficiency": 0.25}, "range", ()),
        (
            {"future_local_30bar_directional_efficiency": 0.2501},
            "unknown",
            ("efficiency",),
        ),
        ({"future_local_30bar_displacement_atr": -3.0}, "range", ()),
        ({"future_local_30bar_displacement_atr": 3.0}, "range", ()),
        (
            {"future_local_30bar_displacement_atr": -3.01},
            "unknown",
            ("displacement",),
        ),
        ({"future_local_30bar_center_crossings": 3.0}, "range", ()),
        (
            {"future_local_30bar_center_crossings": 2.0},
            "unknown",
            ("center_crossings",),
        ),
    ],
)
def test_futures_range_threshold_boundaries_are_deterministic(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object],
    regime: str,
    failures: tuple[str, ...],
) -> None:
    detector = _futures_detector(monkeypatch)
    snapshot = detector.evaluate("NSE:NIFTY", _dec21_futures_features(**overrides))
    assert snapshot.regime == regime
    assert snapshot.adjustments["futures_range_failures"] == failures
    if regime == "range":
        assert snapshot.reason == "futures_vwap_structure"
        assert _strategy_regime_rejection("RangeVWAPReclaim", snapshot.regime) is None
    else:
        assert snapshot.reason == "futures_range_evidence_unverified"
        assert _strategy_regime_rejection("RangeVWAPReclaim", snapshot.regime) == (
            "strategy_regime_ineligible"
        )
