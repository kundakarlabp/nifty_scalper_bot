import importlib

from nifty_scalper_bot.core.strategy_manager import StrategyManager

STRATEGY_MANAGER_MODULE = importlib.import_module(
    "nifty_scalper_bot.core.strategy_manager"
)


def _direction_manager() -> StrategyManager:
    manager = object.__new__(StrategyManager)
    manager._latest_context_snapshots = {}
    return manager


def _direction_inputs(side: str | None) -> dict[str, float]:
    if side == "PE":
        return {
            "close": 99.0,
            "vwap": 100.0,
            "ema_fast": 99.0,
            "ema_slow": 100.0,
            "ema_50": 100.0,
            "vwap_slope": -0.1,
        }
    if side == "CE":
        return {
            "close": 101.0,
            "vwap": 100.0,
            "ema_fast": 101.0,
            "ema_slow": 100.0,
            "ema_50": 100.0,
            "vwap_slope": 0.1,
        }
    return {
        "close": 100.0,
        "vwap": 100.0,
        "ema_fast": 100.0,
        "ema_slow": 100.0,
        "ema_50": 100.0,
        "vwap_slope": 0.0,
    }


def test_strategy_manager_context_age_uses_canonical_quote_age_schema() -> None:
    assert StrategyManager._context_tick_age_seconds({"quote_age_s": 0.25}) == 0.25
    assert StrategyManager._context_tick_age_seconds({"tick_age_ms": 250}) == 0.25
    assert StrategyManager._context_tick_age_seconds({"tick_age_ms": "invalid"}) is None


def test_futures_context_neutral_values_do_not_create_direction() -> None:
    from nifty_scalper_bot.core.strategy_manager import StrategyManager

    manager = object.__new__(StrategyManager)
    manager._latest_context_snapshots = {}
    manager._update_context_snapshot(
        symbol="NFO:NIFTY26JULFUT",
        indicators={
            "close": 25000.0,
            "vwap": 25000.0,
            "ema_fast": 25000.0,
            "ema_slow": 25000.0,
            "ema_50": 25000.0,
            "vwap_slope": 0.0,
        },
        role="futures_context",
    )
    snapshot = manager._latest_context_snapshots["futures_context"]
    assert snapshot["vwap_slope"] == 0.0
    assert snapshot["direction_bias"] is None


def test_futures_context_slope_without_location_evidence_stays_unresolved() -> None:
    from nifty_scalper_bot.core.strategy_manager import StrategyManager

    manager = object.__new__(StrategyManager)
    manager._latest_context_snapshots = {"futures_context": {"vwap": 100.0}}
    manager._update_context_snapshot(
        symbol="NFO:NIFTY26JULFUT",
        indicators={"close": 101.0, "vwap": 101.0, "vwap_slope": 0.001},
        role="futures_context",
    )
    snapshot = manager._latest_context_snapshots["futures_context"]
    assert snapshot["vwap_slope"] == 0.001
    assert snapshot["direction_bias"] is None
    manager._update_context_snapshot(
        symbol="NFO:NIFTY26JULFUT",
        indicators={"close": 102.0, "vwap": 102.0},
        role="futures_context",
    )
    assert manager._latest_context_snapshots["futures_context"]["vwap_slope"] is None


def test_futures_context_uses_hydrated_history_when_ema_aliases_are_absent() -> None:
    from datetime import datetime, timedelta, timezone

    from nifty_scalper_bot.strategies.indicators import IndicatorEngine

    symbol = "NFO:NIFTY26AUGFUT"
    engine = IndicatorEngine()
    started_at = datetime(2026, 8, 5, 3, 45, tzinfo=timezone.utc)
    for index in range(60):
        price = 25000.0 + float(index)
        engine.update_price(
            symbol,
            {"open": price, "high": price, "low": price, "close": price},
            volume=0,
            timestamp=started_at + timedelta(minutes=index),
        )

    manager = object.__new__(StrategyManager)
    manager._indicator_engine = engine
    manager._latest_context_snapshots = {}
    manager._update_context_snapshot(
        symbol=symbol,
        indicators={"ltp": 25059.0, "close": 25059.0},
        role="futures_context",
    )

    snapshot = manager._latest_context_snapshots["futures_context"]
    assert snapshot["vwap"] is None
    assert snapshot["ema_fast"] > snapshot["ema_slow"] > snapshot["ema_50"]
    assert snapshot["ema_fast_source"] == "indicator_engine_history"
    assert snapshot["ema_slow_source"] == "indicator_engine_history"
    assert snapshot["ema_50_source"] == "indicator_engine_history"
    assert snapshot["direction_bias"] == "CE"
    assert "ema_fast_above_slow" in snapshot["direction_context_reasons"]


def test_futures_context_derives_current_vwap_slope_from_hydrated_history() -> None:
    from datetime import datetime, timedelta, timezone

    from nifty_scalper_bot.strategies.indicators import IndicatorEngine

    symbol = "NFO:NIFTY26AUGFUT"
    engine = IndicatorEngine()
    started_at = datetime(2026, 8, 5, 3, 45, tzinfo=timezone.utc)
    for index in range(10):
        price = 25000.0 + float(index)
        engine.update_price(
            symbol,
            {"open": price, "high": price, "low": price, "close": price},
            volume=100,
            timestamp=started_at + timedelta(minutes=index),
        )

    manager = object.__new__(StrategyManager)
    manager._indicator_engine = engine
    manager._latest_context_snapshots = {}
    manager._update_context_snapshot(
        symbol=symbol,
        indicators={"ltp": 25009.0, "close": 25009.0},
        role="futures_context",
    )

    snapshot = manager._latest_context_snapshots["futures_context"]
    assert snapshot["vwap_slope"] > 0
    assert snapshot["vwap_slope_source"] == "indicator_engine_history"
    assert "vwap_slope_positive" in snapshot["direction_context_reasons"]


def test_transient_tick_reversal_cannot_flip_authoritative_source_direction(
    monkeypatch,
) -> None:
    now = [1_000.0]
    monkeypatch.setattr(STRATEGY_MANAGER_MODULE.time, "time", lambda: now[0])
    manager = _direction_manager()
    manager._update_context_snapshot(
        symbol="NFO:NIFTY26SEPFUT",
        indicators={**_direction_inputs("PE"), "recent_ltp_delta": -1.0},
        role="futures_context",
    )

    now[0] += 1.0
    manager._update_context_snapshot(
        symbol="NFO:NIFTY26SEPFUT",
        indicators={**_direction_inputs(None), "recent_ltp_delta": 1.0},
        role="futures_context",
    )

    snapshot = manager._latest_context_snapshots["futures_context"]
    assert snapshot["direction_bias"] == "PE"
    assert "direction_tie_hysteresis" in snapshot["direction_context_reasons"]


def test_tick_movement_cannot_manufacture_source_direction() -> None:
    manager = _direction_manager()
    manager._update_context_snapshot(
        symbol="NSE:NIFTY",
        indicators={**_direction_inputs(None), "recent_ltp_delta": 1.0},
        role="spot_context",
    )

    snapshot = manager._latest_context_snapshots["spot_context"]
    assert snapshot["direction_bias"] is None
    assert "tick_slope_positive" in snapshot["direction_context_reasons"]


def test_ltp_close_delta_alone_does_not_claim_direction_fallback() -> None:
    manager = _direction_manager()
    manager._update_context_snapshot(
        symbol="NSE:NIFTY",
        indicators={**_direction_inputs(None), "ltp": 100.10},
        role="spot_context",
    )

    snapshot = manager._latest_context_snapshots["spot_context"]
    assert snapshot["direction_bias"] is None
    reasons = snapshot["direction_context_reasons"]
    assert "direction_requires_location_and_trend" in reasons
    assert "ltp_above_close_fallback" not in snapshot["direction_context_reasons"]


def test_source_direction_switch_requires_persistent_contrary_structure(
    monkeypatch,
) -> None:
    now = [2_000.0]
    monkeypatch.setenv("STRATEGY_CONTEXT_REVERSAL_CONFIRM_SECONDS", "5")
    monkeypatch.setenv("STRATEGY_CONTEXT_REVERSAL_MIN_OBSERVATIONS", "3")
    monkeypatch.setattr(STRATEGY_MANAGER_MODULE.time, "time", lambda: now[0])
    manager = _direction_manager()
    manager._update_context_snapshot(
        symbol="NFO:NIFTY26SEPFUT",
        indicators=_direction_inputs("PE"),
        role="futures_context",
    )

    for timestamp in (2_001.0, 2_003.0):
        now[0] = timestamp
        manager._update_context_snapshot(
            symbol="NFO:NIFTY26SEPFUT",
            indicators=_direction_inputs("CE"),
            role="futures_context",
        )
        assert (
            manager._latest_context_snapshots["futures_context"]["direction_bias"]
            == "PE"
        )

    now[0] = 2_006.0
    manager._update_context_snapshot(
        symbol="NFO:NIFTY26SEPFUT",
        indicators=_direction_inputs("CE"),
        role="futures_context",
    )
    snapshot = manager._latest_context_snapshots["futures_context"]
    assert snapshot["direction_bias"] == "CE"
    assert "direction_reversal_confirmed" in snapshot["direction_context_reasons"]


def test_reversal_requires_distinct_increasing_market_times(monkeypatch) -> None:
    monkeypatch.setenv("STRATEGY_CONTEXT_REVERSAL_CONFIRM_SECONDS", "5")
    monkeypatch.setenv("STRATEGY_CONTEXT_REVERSAL_MIN_OBSERVATIONS", "3")
    manager = _direction_manager()
    role = "futures_context"
    symbol = "NFO:NIFTY26SEPFUT"
    manager._latest_context_snapshots[role] = {
        "symbol": symbol,
        "direction_bias": "PE",
        "underlying_direction_confidence": 0.85,
    }

    for epoch, expected_count, expected_side in (
        (2001.0, 1, "PE"),
        (2001.0, 1, "PE"),
        (2000.0, 1, "PE"),
        (2003.0, 2, "PE"),
        (2003.0, 2, "PE"),
        (2006.0, 0, "CE"),
    ):
        result = manager._stabilize_context_direction(
            symbol=symbol,
            role=role,
            direction="CE",
            confidence=0.85,
            reasons=[],
            market_epoch=epoch,
        )
        assert result["direction"] == expected_side
        assert result["reversal_observations"] == expected_count
        manager._latest_context_snapshots[role] = {
            "symbol": symbol,
            "direction_bias": result["direction"],
            "underlying_direction_confidence": result["confidence"],
            "direction_last_conclusive_at": result["last_conclusive_at"],
            "direction_reversal_candidate": result["reversal_candidate"],
            "direction_reversal_since": result["reversal_since"],
            "direction_reversal_observations": result["reversal_observations"],
            "direction_reversal_last_observation_at": result[
                "reversal_last_observation_at"
            ],
        }


def test_temporary_direction_tie_expires_fail_closed(monkeypatch) -> None:
    now = [3_000.0]
    monkeypatch.setenv("STRATEGY_CONTEXT_TIE_GRACE_SECONDS", "5")
    monkeypatch.setattr(STRATEGY_MANAGER_MODULE.time, "time", lambda: now[0])
    manager = _direction_manager()
    manager._update_context_snapshot(
        symbol="NSE:NIFTY",
        indicators=_direction_inputs("PE"),
        role="spot_context",
    )

    now[0] = 3_002.0
    manager._update_context_snapshot(
        symbol="NSE:NIFTY",
        indicators=_direction_inputs(None),
        role="spot_context",
    )
    assert manager._latest_context_snapshots["spot_context"]["direction_bias"] == "PE"

    now[0] = 3_006.0
    manager._update_context_snapshot(
        symbol="NSE:NIFTY",
        indicators=_direction_inputs(None),
        role="spot_context",
    )
    assert manager._latest_context_snapshots["spot_context"]["direction_bias"] is None


def test_entry_acceptance_forwards_exact_setup_identity_to_strategy() -> None:
    observed: list[tuple[str, str | None]] = []

    class _Strategy:
        name = "SMC"

        def notify_entry_accepted(
            self, side: str, *, setup_id: str | None = None
        ) -> None:
            observed.append((side, setup_id))

    manager = object.__new__(StrategyManager)
    manager._strategies = [_Strategy()]

    manager.notify_entry_accepted("SMC", "PE", setup_id="smcv2:nifty:PE:1")

    assert observed == [("PE", "smcv2:nifty:PE:1")]


def test_direction_evidence_score_changes_with_independent_corroboration() -> None:
    manager = _direction_manager()
    weak = {"close": 101.0, "vwap": 100.0, "ema_fast": 101.0, "ema_slow": 100.0}
    strong = {
        **weak,
        "ema_50": 100.0,
        "previous_close": 99.0,
        "day_open": 99.5,
        "vwap_slope": 0.1,
    }
    weak_side, weak_score, _ = manager._derive_context_direction(
        weak, role="futures_context"
    )
    strong_side, strong_score, _ = manager._derive_context_direction(
        strong, role="futures_context"
    )
    assert weak_side == strong_side == "CE"
    assert weak_score == 0.80  # Preserve the existing VWAP quality-gate floor.
    assert weak_score < strong_score <= 0.95  # Corroboration is not probability.


def test_direction_price_noise_floor_prevents_minuscule_crossovers(
    monkeypatch,
) -> None:
    manager = _direction_manager()
    tiny = {
        "close": 100.2,
        "vwap": 100.0,
        "ema_fast": 100.2,
        "ema_slow": 100.0,
        "atr": 10.0,
        "vwap_slope": 0.1,
    }
    side, confidence, reasons = manager._derive_context_direction(
        tiny, role="futures_context"
    )
    assert side is None and confidence == 0.0
    assert "direction_price_inside_atr_noise_floor" in reasons

    actual = {**tiny, "close": 101.0, "ema_fast": 101.0}
    side, confidence, _ = manager._derive_context_direction(
        actual, role="futures_context"
    )
    assert side == "CE" and confidence >= 0.80
    monkeypatch.setenv("STRATEGY_CONTEXT_PRICE_NOISE_FLOOR_ATR", "0")
    side, _, _ = manager._derive_context_direction(tiny, role="futures_context")
    assert side == "CE"


def test_nonfinite_context_input_cannot_supply_direction() -> None:
    manager = _direction_manager()
    side, score, _ = manager._derive_context_direction(
        {
            "close": float("nan"),
            "vwap": 100.0,
            "ema_fast": float("inf"),
            "ema_slow": 100.0,
            "vwap_slope": 0.1,
        },
        role="spot_context",
    )
    assert side is None and score == 0.0


def test_atr_noise_does_not_create_a_false_ema_trend_conflict() -> None:
    manager = _direction_manager()
    direction, confidence, reasons = manager._derive_context_direction(
        {
            "close": 101.0,
            "vwap": 100.0,
            "ema_50": 100.0,
            "ema_fast": 100.02,
            "ema_slow": 100.0,
            "vwap_slope": 0.2,
            "atr": 2.0,
        },
        role="futures_context",
    )
    # Session slope cannot replace inconclusive EMA9/21 structure.
    assert direction is None
    assert confidence == 0.0
    assert "ema_fast_above_slow" not in reasons
    assert "direction_price_inside_atr_noise_floor" in reasons
    assert "direction_requires_location_and_trend" in reasons
    assert "horizon_disagreement" not in reasons


def test_atr_normalized_vwap_slope_ignores_micro_conflict() -> None:
    manager = _direction_manager()
    direction, _confidence, reasons = manager._derive_context_direction(
        {
            "close": 101.0,
            "vwap": 100.0,
            "ema_fast": 100.8,
            "ema_slow": 100.0,
            "vwap_slope": -0.001,
            "atr": 2.0,
        },
        role="futures_context",
    )
    assert direction == "CE"
    assert "vwap_slope_negative" not in reasons
    assert "vwap_slope_inside_atr_noise_floor" in reasons


def test_material_atr_scaled_horizon_disagreement_remains_unresolved_in_live(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _direction_manager()
    direction, confidence, reasons = manager._derive_context_direction(
        {
            "close": 101.0,
            "vwap": 100.0,
            "ema_fast": 99.0,
            "ema_slow": 100.0,
            "vwap_slope": 0.25,
            "atr": 2.0,
        },
        role="futures_context",
    )
    # Location is CE while EMA structure is PE, so this remains a family
    # conflict rather than a reliable same-side horizon disagreement.
    assert direction is None
    assert confidence == 0.0
    assert "direction_family_conflict" in reasons
    assert "trend_structure_conflict" not in reasons


def test_verified_reversal_probe_requires_explicit_live_pilot(monkeypatch) -> None:
    from types import SimpleNamespace

    manager = _direction_manager()
    manager._strategies = [SimpleNamespace(name="RangeVWAPReclaim")]
    manager._disabled_strategies = set()

    for key in ("PAPER__ENABLED", "PAPER_MODE", "SHADOW_MODE"):
        monkeypatch.setenv(key, "false")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("ENABLE_RANGE_VWAP_LIVE", "false")
    assert not manager.can_evaluate_verified_reversal()

    monkeypatch.setenv("ENABLE_RANGE_VWAP_LIVE", "true")
    assert manager.can_evaluate_verified_reversal()

    manager._disabled_strategies.add("RangeVWAPReclaim")
    assert not manager.can_evaluate_verified_reversal()

    manager._disabled_strategies.clear()
    monkeypatch.setenv("PAPER_MODE", "true")
    assert not manager.can_evaluate_verified_reversal()


def test_unresolved_future_explains_direction_without_manufacturing_bias(
    monkeypatch,
) -> None:
    events = []
    monkeypatch.setattr(
        STRATEGY_MANAGER_MODULE,
        "log_state_change",
        lambda *args, **kwargs: events.append(kwargs["msg"]),
    )
    manager = _direction_manager()
    manager._update_context_snapshot(
        symbol="NFO:NIFTY26DECFUT",
        indicators=dict(_direction_inputs("CE"), vwap=102.0),
        role="futures_context",
    )
    context = manager._latest_context_snapshots["futures_context"]
    assert context["direction_bias"] is None
    assert any(
        "CONTEXT_DIRECTION_STATE" in event and "price_location_conflict" in event
        for event in events
    )
