import inspect

import pytest

from nifty_scalper_bot.core.strategy_manager import signal_to_evidence
from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    VWAPProStrategyConfig,
)
from nifty_scalper_bot.strategies.elite_strategies.vwap_pro import VWAPProStrategy


@pytest.fixture(autouse=True)
def _preserve_legacy_vwap_contract_profile(monkeypatch):
    """Existing indicator-contract cases intentionally test the rollback profile."""
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "false")


class _DummyEngine:
    pass


BAR_TS = 1_785_000_000.0


def _indicators(**updates):
    payload = {
        "vwap": 100.0,
        "atr": 5.0,
        "close": 103.0,
        "open": 100.0,
        "high": 104.0,
        "low": 99.0,
        "volume": 1000.0,
        "avg_volume": 900.0,
        "spread_pct": 0.5,
        "bid": 102.5,
        "ask": 103.0,
        "quote_depth_valid": True,
        "tradable_quote": True,
        "direction_bias": "CE",
        "underlying_direction_bias": "CE",
        "underlying_direction_confidence": 0.95,
        "context_age_seconds": 0.0,
        "context_fresh": True,
        "regime": "TREND_UP",
        "stale_data_used": False,
        "futures_vwap_slope": 1.0,
        "latest_bar_ts": BAR_TS,
    }
    payload.update(updates)
    return payload


def test_live_vwap_rejects_impossible_option_ohlc_before_arming_thesis(
    monkeypatch,
):
    """Malformed premium candles must never create a reclaim or continuation."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    for invalid in (
        {"high": 102.0},
        {"low": 101.0},
        {"open": 105.0},
        {"low": -1.0},
        {"high": 99.0, "low": 101.0},
    ):
        strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())
        signal = strategy._evaluate_signal(
            "NFO:NIFTY26FEB22500CE",
            _indicators(**invalid, futures_volume_ratio=1.2),
            103.0,
        )
        assert signal is None, invalid
        assert strategy.last_no_vote_reason == "invalid_option_candle_geometry"
        assert strategy._thesis_anchor_by_scope == {}


def test_live_vwap_blocks_untraded_option_candle_despite_strong_futures_volume(
    monkeypatch,
):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("VWAP_ALLOW_PENETRATION_ONLY_ENTRY", "false")
    for volume in (0.0, -1.0):
        strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())
        signal = strategy._evaluate_signal(
            "NFO:NIFTY26FEB22500CE",
            _indicators(
                volume=volume,
                avg_volume=900.0,
                futures_volume_ratio=1.2,
            ),
            103.0,
        )
        assert signal is None
        assert strategy.last_no_vote_reason == "option_candle_no_trades"
        # A stale untraded premium touch must not prime the next signal.
        assert strategy._thesis_anchor_by_scope == {}


def test_live_vwap_penetration_opt_in_does_not_bypass_traded_premium(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("VWAP_ALLOW_PENETRATION_ONLY_ENTRY", "true")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())

    signal = strategy._evaluate_signal(
        "NFO:NIFTY26FEB22500CE",
        _indicators(
            close=100.80,
            open=99.80,
            high=100.85,
            low=99.50,
            volume=0.0,
            avg_volume=0.0,
            futures_volume_ratio=1.2,
        ),
        100.80,
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "option_candle_no_trades"
    assert strategy._thesis_anchor_by_scope == {}


def test_live_vwap_futures_confirmation_preserved_on_thin_traded_option(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())
    signal = strategy._evaluate_signal(
        "NFO:NIFTY26FEB22500CE",
        _indicators(
            volume=10.0,
            avg_volume=900.0,
            futures_volume_ratio=1.2,
        ),
        103.0,
    )

    assert signal is not None
    assert signal.metadata["volume_confirmation_source"] == "futures"


def test_live_vwap_skips_invalid_primary_reference_and_uses_valid_session(
    monkeypatch,
):
    """An invalid exchange VWAP must not mask a valid session reference."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    for invalid_value in (float("nan"), float("inf"), -10.0, 0.0):
        strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())
        signal = strategy._evaluate_signal(
            "NFO:NIFTY26FEB22500CE",
            _indicators(
                exchange_vwap=invalid_value,
                session_vwap=100.0,
                vwap=95.0,
            ),
            103.0,
        )
        assert signal is not None
        assert signal.metadata["vwap"] == 100.0
        assert signal.metadata["vwap_reference_source"] == "session_vwap"
        assert signal.metadata["premium_above_vwap"] is True


def test_live_vwap_with_only_nonfinite_or_nonpositive_references_fails_closed(
    monkeypatch,
):
    """NaN VWAP must never become an apparently valid entry thesis."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())

    signal = strategy._evaluate_signal(
        "NFO:NIFTY26FEB22500CE",
        _indicators(
            exchange_vwap=float("nan"),
            session_vwap=float("inf"),
            vwap=-1.0,
        ),
        103.0,
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "missing_vwap"


def test_vwap_metadata_contract_side_and_structural_setup_present():
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())
    signal = strategy._evaluate_signal(
        "NFO:NIFTY26FEB22500CE",
        _indicators(),
        101.0,
    )
    assert signal is not None
    metadata = signal.metadata
    assert metadata["contract_side"] == "CE"
    assert metadata["direction_bias"] == "CE"
    assert metadata["setup_pass"] is True
    assert "underlying_direction_alignment" in metadata["setup_reasons"]
    assert metadata["setup_id"].startswith("vwap:CE:")


def test_live_vwap_rejects_threshold_pass_from_small_noise(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())

    signal = strategy._evaluate_signal(
        "NFO:NIFTY26FEB22500CE",
        _indicators(
            close=100.05,
            open=100.04,
            high=100.10,
            low=99.90,
            volume=1000.0,
            avg_volume=900.0,
            futures_volume_ratio=1.2,
        ),
        100.05,
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_event_unconfirmed"


def test_live_vwap_rejects_penetration_only_by_default(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("VWAP_ALLOW_PENETRATION_ONLY_ENTRY", "false")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())

    signal = strategy._evaluate_signal(
        "NFO:NIFTY26FEB22500CE",
        _indicators(
            close=100.80,
            open=99.80,
            high=100.85,
            low=99.50,
            volume=1000.0,
            avg_volume=900.0,
            futures_volume_ratio=1.2,
        ),
        100.80,
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_penetration_only_disabled"


def test_vwap_penetration_only_requires_explicit_opt_in(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("VWAP_ALLOW_PENETRATION_ONLY_ENTRY", "true")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())

    signal = strategy._evaluate_signal(
        "NFO:NIFTY26FEB22500CE",
        _indicators(
            close=100.80,
            open=99.80,
            high=100.85,
            low=99.50,
            volume=1000.0,
            avg_volume=900.0,
            futures_volume_ratio=1.2,
        ),
        100.80,
    )

    assert signal is not None
    assert signal.metadata["penetration_confirmed"] is True
    assert signal.metadata["setup_type"] == "vwap_penetration"
    assert signal.metadata["vwap_event_confirmed"] is True


def test_live_vwap_bearish_or_doji_hold_is_not_bullish_continuation(monkeypatch):
    """Holding above VWAP is insufficient when premium cannot close bullish."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("VWAP_ALLOW_PENETRATION_ONLY_ENTRY", "false")
    symbol = "NFO:NIFTY26FEB22500CE"

    for open_price in (104.0, 103.0):
        strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())
        reset_signal = strategy._evaluate_signal(
            symbol,
            _indicators(
                open=100.0,
                high=101.0,
                low=98.0,
                close=99.0,
                futures_volume_ratio=1.2,
            ),
            99.0,
        )
        assert reset_signal is None
        assert strategy.last_no_vote_reason == "vwap_thesis_reset"

        signal = strategy._evaluate_signal(
            symbol,
            _indicators(
                latest_bar_ts=BAR_TS + 60,
                open=open_price,
                high=105.0,
                low=102.0,
                close=103.0,
                futures_volume_ratio=1.2,
            ),
            103.0,
        )

        assert signal is None
        assert strategy.last_no_vote_reason == "vwap_penetration_only_disabled"


def test_live_vwap_bullish_hold_remains_valid_without_momentum_body(monkeypatch):
    """A traded bullish hold still qualifies without meeting body momentum."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("VWAP_ALLOW_PENETRATION_ONLY_ENTRY", "false")
    symbol = "NFO:NIFTY26FEB22500CE"
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())

    reset_signal = strategy._evaluate_signal(
        symbol,
        _indicators(
            open=100.0,
            high=101.0,
            low=98.0,
            close=99.0,
            futures_volume_ratio=1.2,
        ),
        99.0,
    )
    assert reset_signal is None

    signal = strategy._evaluate_signal(
        symbol,
        _indicators(
            latest_bar_ts=BAR_TS + 60,
            open=102.5,
            high=104.0,
            low=102.0,
            close=103.0,
            futures_volume_ratio=1.2,
        ),
        103.0,
    )
    assert signal is not None
    assert signal.metadata["setup_type"] == "vwap_continuation"
    assert signal.metadata["continuation_hold_confirmed"] is True
    assert signal.metadata["momentum_continuation_confirmed"] is False


def test_vwap_reclaim_momentum_has_distinct_structural_subtype(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())

    signal = strategy._evaluate_signal(
        "NFO:NIFTY26FEB22500CE",
        _indicators(
            open=99.0,
            high=103.5,
            low=98.0,
            close=103.0,
            futures_volume_ratio=1.2,
        ),
        103.0,
    )

    assert signal is not None
    assert signal.metadata["setup_type"] == "vwap_reclaim_momentum"
    assert signal.metadata["setup_name"] == "vwap_reclaim_momentum"
    assert signal.metadata["signal_family"] == "reclaim_structure"


def test_vwap_default_strong_trend_distance_cap_is_three_atr(monkeypatch):
    monkeypatch.delenv("VWAP_TREND_QUALITY_MAX_DISTANCE_ATR", raising=False)
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())

    assert strategy._trend_quality_max_distance_atr == 3.0


def test_vwap_futures_slope_uses_bps_floor(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    # Isolate the original strict-slope contract from the new LIVE opt-in lane.
    monkeypatch.setenv("VWAP_LIVE_NEUTRAL_SLOPE_ENABLED", "false")
    monkeypatch.setenv("VWAP_FUTURES_SLOPE_MIN_BPS", "1.0")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())

    signal = strategy._evaluate_signal(
        "NFO:NIFTY26FEB22500CE",
        _indicators(
            futures_vwap_slope=0.005,
            futures_volume_ratio=1.2,
        ),
        103.0,
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "futures_slope_not_aligned"


def test_vwap_emits_sigma_and_volume_quality_telemetry(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())

    signal = strategy._evaluate_signal(
        "NFO:NIFTY26FEB22500CE",
        _indicators(
            vwap_stddev=2.0,
            volume=450.0,
            avg_volume=1000.0,
            futures_volume_ratio=1.2,
        ),
        103.0,
    )

    assert signal is not None
    assert signal.metadata["vwap_distance_sigma"] == 1.5
    assert signal.metadata["option_volume_ratio"] == 0.45
    assert signal.metadata["volume_confirmation_source"] == "futures"
    assert signal.metadata["quality_calibrated"] is False
    assert signal.metadata["quality_probability"] is None


def test_relaxed_vwap_distance_requires_high_confidence_context(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    symbol = "NFO:NIFTY26FEB22500CE"
    setup = _indicators(
        atr=1.0,
        close=103.0,
        open=99.0,
        high=103.2,
        low=99.0,
        volume=1000.0,
        avg_volume=900.0,
        context_age_seconds=0.0,
        futures_vwap_slope=1.0,
    )

    low_confidence = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())
    rejected = low_confidence._evaluate_signal(
        symbol,
        {**setup, "underlying_direction_confidence": 0.50},
        103.0,
    )

    assert rejected is None
    assert low_confidence.last_no_vote_reason == "distance_outside_band"

    high_confidence = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())
    accepted = high_confidence._evaluate_signal(
        symbol,
        {**setup, "underlying_direction_confidence": 0.95},
        103.0,
    )

    assert accepted is not None
    assert (
        accepted.metadata["vwap_distance_atr"]
        > accepted.metadata["vwap_base_quality_max_distance_atr"]
    )
    assert accepted.metadata["vwap_strong_fresh_trend_context"] is True


def test_vwap_thesis_uses_stable_structural_id_until_closed_candle_reset(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())
    symbol = "NFO:NIFTY26FEB22500CE"

    first = strategy._evaluate_signal(symbol, _indicators(), 103.0)
    assert first is not None
    strategy.notify_entry_accepted("CE")

    same_thesis = strategy._evaluate_signal(
        symbol,
        _indicators(
            latest_bar_ts=BAR_TS + 60.0,
            close=104.0,
            open=103.8,
            high=104.2,
            low=103.5,
        ),
        104.0,
    )
    assert same_thesis is not None
    assert same_thesis.metadata["setup_id"] == first.metadata["setup_id"]

    assert (
        strategy._evaluate_signal(
            symbol,
            _indicators(
                latest_bar_ts=BAR_TS + 120.0,
                close=99.5,
                open=100.0,
                high=100.2,
                low=99.2,
            ),
            99.5,
        )
        is None
    )
    assert strategy.last_no_vote_reason == "vwap_thesis_reset"

    next_thesis = strategy._evaluate_signal(
        symbol,
        _indicators(
            latest_bar_ts=BAR_TS + 180.0,
            close=103.0,
            open=100.5,
            high=103.2,
            low=100.2,
        ),
        103.0,
    )
    assert next_thesis is not None
    assert next_thesis.metadata["setup_id"] != first.metadata["setup_id"]


def test_vwap_thesis_does_not_leak_across_same_side_contracts(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())

    assert (
        strategy._evaluate_signal(
            "NFO:NIFTY2690124100CE",
            _indicators(
                session_date="2026-09-01",
                close=99.5,
                open=100.2,
                high=100.4,
                low=99.2,
            ),
            99.5,
        )
        is None
    )
    assert strategy.last_no_vote_reason == "vwap_thesis_reset"

    rotated = strategy._evaluate_signal(
        "NFO:NIFTY2690124050CE",
        _indicators(
            session_date="2026-09-01",
            latest_bar_ts=BAR_TS + 60.0,
            close=103.0,
            open=102.0,
            high=103.2,
            low=101.8,
        ),
        103.0,
    )

    assert rotated is None
    assert strategy.last_no_vote_reason == "vwap_thesis_not_armed"


def test_vwap_thesis_does_not_leak_across_sessions(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())
    symbol = "NFO:NIFTY2690124100CE"

    assert (
        strategy._evaluate_signal(
            symbol,
            _indicators(
                session_date="2026-09-01",
                close=99.5,
                open=100.2,
                high=100.4,
                low=99.2,
            ),
            99.5,
        )
        is None
    )

    next_session = strategy._evaluate_signal(
        symbol,
        _indicators(
            session_date="2026-09-02",
            latest_bar_ts=BAR_TS + 86_400.0,
            close=103.0,
            open=102.0,
            high=103.2,
            low=101.8,
        ),
        103.0,
    )

    assert next_session is None
    assert strategy.last_no_vote_reason == "vwap_thesis_not_armed"


def test_real_vwap_emits_structural_evidence(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())
    indicators = _indicators()

    signal = strategy.generate_signal(
        "NFO:NIFTY26FEB22500CE",
        indicators,
        103.0,
    )

    assert signal is not None
    evidence = signal_to_evidence(signal, "VWAPPro")
    assert evidence.side == "CE"
    assert evidence.metadata["setup_pass"] is True
    assert evidence.metadata["requires_runner_execution_validation"] is True
    assert evidence.metadata["direction_bias"] == "CE"
    assert evidence.metadata["futures_slope_alignment"] is True
    assert evidence.metadata["volume_confirmation"] is True


def test_vwap_has_no_unreachable_early_trend_pullback_branch():
    init_source = inspect.getsource(VWAPProStrategy.__init__)
    evaluate_source = inspect.getsource(VWAPProStrategy._evaluate_signal)

    assert "_allow_early_trend_pullback" not in init_source
    assert "early_trend_pullback" not in evaluate_source
    assert "VWAP_PRO_ALLOW_EARLY_TREND_PULLBACK" not in init_source


@pytest.mark.parametrize(
    "updates,reason",
    [
        ({"stale_data_used": True}, "stale_or_invalid_data"),
        ({"data_age_seconds": 46.0}, "stale_or_invalid_data"),
        ({"context_fresh": False}, "underlying_context_stale"),
        (
            {
                "context_fresh": False,
                "direction_resolution_reason": "fresh_underlying_direction_unresolved",
            },
            "underlying_direction_unavailable",
        ),
    ],
)
def test_live_vwap_never_arms_thesis_from_stale_inputs(monkeypatch, updates, reason):
    """The strategy itself must fail closed, not only downstream admission."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _DummyEngine())
    signal = strategy._evaluate_signal(
        "NFO:NIFTY26FEB22500CE",
        _indicators(**updates, futures_volume_ratio=1.2),
        103.0,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == reason
    assert strategy._thesis_anchor_by_scope == {}
