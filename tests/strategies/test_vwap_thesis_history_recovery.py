from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    VWAPProStrategyConfig,
)
from nifty_scalper_bot.strategies.elite_strategies.vwap_pro import VWAPProStrategy
from nifty_scalper_bot.strategies.signal_identity import deterministic_signal_id


@pytest.fixture(autouse=True)
def _prior_thesis_identity_profile(monkeypatch):
    """These fixtures isolate thesis recovery from new entry-quality evidence."""
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "false")


class _HistoryEngine:
    def __init__(self, rows):
        self.rows = list(rows)

    def get_history(self, _symbol, count=None, field=None):
        assert field in (None, "bars")
        return list(self.rows[-count:] if count is not None else self.rows)


def _bar(
    ts: str,
    *,
    open_: float,
    high: float,
    low: float,
    close: float,
    volume: float = 1000.0,
):
    return {
        "timestamp": datetime.fromisoformat(ts).replace(
            tzinfo=ZoneInfo("Asia/Kolkata")
        ),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "is_complete": True,
    }


def _indicators(*, session_date: str, latest_bar_ts: str):
    return {
        "vwap": 100.0,
        "atr": 5.0,
        "close": 103.0,
        "open": 102.0,
        "high": 103.5,
        "low": 101.5,
        "volume": 1200.0,
        "avg_volume": 900.0,
        "spread_pct": 0.3,
        "quote_depth_valid": True,
        "tradable_quote": True,
        "direction_bias": "CE",
        "underlying_direction_bias": "CE",
        "underlying_direction_confidence": 0.95,
        "context_age_seconds": 0.0,
        "futures_vwap_slope": 0.01,
        "futures_volume_ratio": 1.1,
        "stale_data_used": False,
        "session_date": session_date,
        "latest_bar_ts": latest_bar_ts,
    }


def test_new_strategy_instance_recovers_same_contract_same_session_thesis(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    history = [
        _bar("2026-09-08T10:00:00", open_=101.0, high=101.2, low=99.4, close=99.8),
        _bar("2026-09-08T10:01:00", open_=100.2, high=102.0, low=100.1, close=101.8),
    ]
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine(history))

    signal = strategy._evaluate_signal(
        "NFO:NIFTY2690823650CE",
        _indicators(
            session_date="2026-09-08",
            latest_bar_ts="2026-09-08T10:02:00+05:30",
        ),
        103.0,
    )

    assert signal is not None
    assert signal.metadata["thesis_recovered_from_history"] is True
    assert signal.metadata["thesis_scope_session"] == "2026-09-08"
    assert "2026-09-08 04:31:00+00:00" in signal.metadata["setup_id"]


@pytest.mark.parametrize("age", [float("nan"), -0.01, -float("inf"), True])
def test_vwap_pro_invalid_quote_age_cannot_arm_thesis(monkeypatch, age):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine([]))
    symbol = "NFO:NIFTY2690823650CE"
    evidence = _indicators(
        session_date="2026-09-08", latest_bar_ts="2026-09-08T10:02:00+05:30"
    )
    rejected = dict(evidence, low=99.0, data_age_seconds=age)
    assert strategy._evaluate_signal(symbol, rejected, 103.0) is None
    assert strategy.last_no_vote_reason == "stale_or_invalid_data"
    assert strategy._evaluate_signal(symbol, evidence, 103.0) is None
    assert strategy.last_no_vote_reason == "vwap_thesis_not_armed"


@pytest.mark.parametrize("label", ["synthetic", "provisional"])
def test_vwap_pro_recovery_rejects_non_observed_thesis_bar(monkeypatch, label):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    false_touch = _bar("2026-09-08T10:01:00", open_=101, high=104, low=99, close=102)
    false_touch[label] = True
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine([false_touch]))
    evidence = _indicators(
        session_date="2026-09-08", latest_bar_ts="2026-09-08T10:02:00+05:30"
    )
    assert strategy._evaluate_signal("NFO:NIFTY2690823650CE", evidence, 103.0) is None
    assert strategy.last_no_vote_reason == "vwap_thesis_not_armed"


def test_default_recovery_scans_all_available_same_session_history(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.delenv("VWAP_THESIS_RECOVERY_LOOKBACK_BARS", raising=False)
    history = [
        _bar(
            "2026-09-08T10:00:00",
            open_=101.0,
            high=101.2,
            low=99.0,
            close=99.5,
        )
    ]
    history.extend(
        _bar(
            f"2026-09-08T10:{minute:02d}:00",
            open_=110.0,
            high=110.0,
            low=110.0,
            close=110.0,
        )
        for minute in range(1, 40)
    )
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine(history))

    signal = strategy._evaluate_signal(
        "NFO:NIFTY2690823650CE",
        _indicators(
            session_date="2026-09-08",
            latest_bar_ts="2026-09-08T10:40:00+05:30",
        ),
        103.0,
    )

    assert signal is not None
    assert signal.metadata["thesis_recovered_from_history"] is True
    assert "2026-09-08 04:30:00+00:00" in signal.metadata["setup_id"]


def test_overextended_quote_still_recovers_same_session_thesis_state(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    symbol = "NFO:NIFTY2690823650CE"
    history = [
        _bar(
            "2026-09-08T10:00:00",
            open_=101.0,
            high=101.2,
            low=99.0,
            close=99.5,
        )
    ]
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine(history))
    indicators = _indicators(
        session_date="2026-09-08",
        latest_bar_ts="2026-09-08T10:40:00+05:30",
    )
    indicators.update(
        {
            "close": 140.0,
            "open": 139.0,
            "high": 141.0,
            "low": 138.0,
        }
    )

    signal = strategy._evaluate_signal(symbol, indicators, 140.0)

    assert signal is None
    assert strategy.last_no_vote_reason == "distance_outside_band"
    assert strategy._thesis_anchor_by_scope[(symbol, "2026-09-08")]


@pytest.mark.parametrize(
    ("option_premium", "fraction_failed"), [(140.0, True), (116.0, False)]
)
def test_distance_veto_reports_quantitative_reason_without_admitting_entry(
    monkeypatch, option_premium, fraction_failed
):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    observed = []

    def capture(_logger, _key, _msg, *_args, **kwargs):
        observed.append(kwargs)

    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.elite_strategies.vwap_pro.log_throttled",
        capture,
    )
    symbol = "NFO:NIFTY2690823650CE"
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine([]))
    indicators = _indicators(
        session_date="2026-09-08",
        latest_bar_ts="2026-09-08T10:40:00+05:30",
    )
    indicators.update(
        {
            "open": option_premium - 1.0,
            "high": option_premium + 1.0,
            "low": option_premium - 2.0,
            "close": option_premium,
        }
    )
    assert strategy._evaluate_signal(symbol, indicators, option_premium) is None
    assert strategy.last_no_vote_reason == "distance_outside_band"
    assert len(observed) == 1
    diagnostic = observed[0]["extra"]
    assert diagnostic["event"] == "VWAP_DISTANCE_REJECTED"
    assert diagnostic["symbol"] == symbol
    assert diagnostic["fraction_failed"] is fraction_failed
    assert diagnostic["atr_failed"] is True
    assert diagnostic["distance_fraction"] == pytest.approx(
        (option_premium - 100.0) / 100.0
    )
    assert diagnostic["allowed_fraction"] >= 0.18
    assert diagnostic["extension_max_atr"] == strategy._trend_retest_extension_max_atr
    assert diagnostic["extension_max_fraction"] == pytest.approx(
        diagnostic["allowed_fraction"] * 1.25
    )
    assert diagnostic["extension_atr_failed"] is (
        diagnostic["distance_atr"] > diagnostic["extension_max_atr"]
    )
    assert diagnostic["extension_fraction_failed"] is (
        diagnostic["distance_fraction"] > diagnostic["extension_max_fraction"]
    )
    assert observed[0]["interval_sec"] == 60.0


def test_overextended_below_vwap_records_current_reset_anchor(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    symbol = "NFO:NIFTY2690823650CE"
    history = [
        _bar(
            "2026-09-08T10:00:00",
            open_=101.0,
            high=101.2,
            low=99.0,
            close=99.5,
        )
    ]
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine(history))
    indicators = _indicators(
        session_date="2026-09-08",
        latest_bar_ts="2026-09-08T10:40:00+05:30",
    )
    indicators.update(
        {
            "close": 70.0,
            "open": 72.0,
            "high": 73.0,
            "low": 69.0,
        }
    )

    signal = strategy._evaluate_signal(symbol, indicators, 70.0)

    assert signal is None
    assert strategy.last_no_vote_reason == "distance_outside_band"
    anchor = str(strategy._thesis_anchor_by_scope[(symbol, "2026-09-08")])
    assert "05:10:00+00:00" in anchor


def test_recovery_never_uses_prior_session_history(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    history = [
        _bar("2026-09-07T15:20:00", open_=101.0, high=101.2, low=99.0, close=99.5),
    ]
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine(history))

    signal = strategy._evaluate_signal(
        "NFO:NIFTY2690823650CE",
        _indicators(
            session_date="2026-09-08",
            latest_bar_ts="2026-09-08T10:02:00+05:30",
        ),
        103.0,
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_thesis_not_armed"


def test_recovery_never_uses_another_contract(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine([]))
    strategy._thesis_anchor_by_scope[("NFO:NIFTY2690823700CE", "2026-09-08")] = "other"

    signal = strategy._evaluate_signal(
        "NFO:NIFTY2690823650CE",
        _indicators(
            session_date="2026-09-08",
            latest_bar_ts="2026-09-08T10:02:00+05:30",
        ),
        103.0,
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_thesis_not_armed"


def test_recovery_does_not_compare_old_bars_with_latest_vwap(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("VWAP_THESIS_RECOVERY_LOOKBACK_BARS", "5")
    history = [
        _bar(
            f"2026-09-08T09:{minute:02d}:00",
            open_=90.0,
            high=90.0,
            low=90.0,
            close=90.0,
            volume=100.0,
        )
        for minute in range(15, 20)
    ]
    history.extend(
        _bar(
            f"2026-09-08T09:{minute:02d}:00",
            open_=110.0,
            high=111.0,
            low=109.8,
            close=110.5,
            volume=10.0,
        )
        for minute in range(20, 24)
    )
    history.append(
        _bar(
            "2026-09-08T09:24:00",
            open_=130.0,
            high=131.0,
            low=129.5,
            close=130.5,
            volume=2000.0,
        )
    )
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine(history))
    indicators = _indicators(
        session_date="2026-09-08",
        latest_bar_ts="2026-09-08T09:25:00+05:30",
    )
    indicators.update(
        {
            "vwap": 120.0,
            "open": 130.0,
            "high": 132.0,
            "low": 129.0,
            "close": 131.0,
        }
    )

    signal = strategy._evaluate_signal(
        "NFO:NIFTY2690823650CE",
        indicators,
        131.0,
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_thesis_not_armed"


@pytest.mark.parametrize(
    "live_anchor",
    [
        "2026-09-08T10:00:00+05:30",
        "2026-09-08T04:30:00Z",
        datetime.fromisoformat("2026-09-08T04:30:00+00:00").timestamp(),
        datetime.fromisoformat("2026-09-08T04:30:00+00:00").timestamp() * 1000,
        "1788841800000.0",
        datetime.fromisoformat("2026-09-08T04:30:00+00:00"),
        datetime.fromisoformat("2026-09-08T04:30:00"),
    ],
)
@pytest.mark.parametrize("reset_close", [99.5, 103.0])
def test_restart_preserves_identity_for_equivalent_anchor_formats(
    monkeypatch, live_anchor, reset_close
):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    symbol = "NFO:NIFTY2690823650CE"
    reset = _bar("2026-09-08T10:00:00", open_=101, high=104, low=99, close=reset_close)
    live = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine([]))
    reset_indicators = _indicators(session_date="2026-09-08", latest_bar_ts=live_anchor)
    reset_indicators.update({k: reset[k] for k in ("open", "high", "low", "close")})
    initial = live._evaluate_signal(symbol, reset_indicators, reset_close)
    if reset_close < 100.0:
        assert initial is None
    else:
        assert initial is not None
    current = _indicators(
        session_date="2026-09-08", latest_bar_ts="2026-09-08T10:02:00+05:30"
    )
    uninterrupted = live._evaluate_signal(symbol, current, 103.0)
    restarted = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine([reset]))
    recovered = restarted._evaluate_signal(symbol, current, 103.0)

    assert uninterrupted is not None and recovered is not None
    # Preserve the existing ID representation emitted by UTC indicator bars.
    assert uninterrupted.metadata["setup_id"] == (
        f"vwap:CE:2026-09-08 04:30:00+00:00:2026-09-08:{symbol}"
    )
    assert uninterrupted.metadata["setup_id"] == recovered.metadata["setup_id"]
    assert deterministic_signal_id(uninterrupted) == deterministic_signal_id(recovered)


def test_vwap_recovery_cannot_use_later_same_session_bar(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    history = [
        _bar("2026-09-08T10:00:00", open_=102.0, high=102.0, low=102.0, close=102.0),
        _bar("2026-09-08T10:02:00", open_=100.0, high=101.0, low=90.0, close=92.0),
    ]
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine(history))
    assert (
        strategy._recover_thesis_anchor_from_history(
            "NFO:NIFTY2690823650CE",
            session_scope="2026-09-08",
            vwap=100.0,
            observation_anchor="2026-09-08T10:01:00+05:30",
        )
        is None
    )
    assert (
        strategy._recover_thesis_anchor_from_history(
            "NFO:NIFTY2690823650CE",
            session_scope="2026-09-08",
            vwap=100.0,
            observation_anchor="2026-09-08T10:03:00+05:30",
        )
        is not None
    )


def test_recovery_uses_chronological_vwap_for_out_of_order_history(monkeypatch):
    """Unsorted candles must not manufacture a historical VWAP crossing."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    history = [
        _bar("2026-09-08T10:02:00", open_=100, high=100, low=100, close=100),
        _bar("2026-09-08T10:01:00", open_=110, high=110, low=110, close=110),
        _bar("2026-09-08T10:00:00", open_=90, high=90, low=90, close=90),
    ]
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine(history))
    signal = strategy._evaluate_signal(
        "NFO:NIFTY2690823650CE",
        _indicators(
            session_date="2026-09-08",
            latest_bar_ts="2026-09-08T10:03:00+05:30",
        ),
        103.0,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_thesis_not_armed"


@pytest.mark.parametrize(
    "bad_field,bad_value",
    [
        ("high", float("nan")),
        ("volume", float("inf")),
    ],
)
def test_recovery_ignores_nonfinite_history_before_valid_reclaim(
    monkeypatch, bad_field, bad_value
):
    """One corrupted candle must not poison all subsequent session VWAP values."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    corrupt = _bar("2026-09-08T10:00:00", open_=101, high=101, low=101, close=101)
    corrupt[bad_field] = bad_value
    history = [
        corrupt,
        _bar(
            "2026-09-08T10:01:00",
            open_=101.0,
            high=101.2,
            low=99.0,
            close=99.8,
        ),
    ]
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine(history))
    signal = strategy._evaluate_signal(
        "NFO:NIFTY2690823650CE",
        _indicators(
            session_date="2026-09-08",
            latest_bar_ts="2026-09-08T10:02:00+05:30",
        ),
        103.0,
    )
    assert signal is not None
    assert signal.metadata["thesis_recovered_from_history"] is True
    assert "2026-09-08 04:31:00+00:00" in signal.metadata["setup_id"]


@pytest.mark.parametrize("duplicate_representation", ["native", "equivalent_utc"])
def test_recovery_does_not_double_count_repeated_minute_candles(
    duplicate_representation,
):
    """A duplicate high-price minute must not invent a later below-VWAP touch."""
    bars = [
        _bar("2026-09-08T10:00:00", open_=100, high=100, low=100, close=100),
        _bar("2026-09-08T10:01:00", open_=110, high=110, low=110, close=110),
        _bar("2026-09-08T10:02:00", open_=105, high=105, low=105, close=105),
    ]
    duplicate = dict(bars[1])
    if duplicate_representation == "equivalent_utc":
        duplicate["timestamp"] = "2026-09-08T04:31:00+00:00"
    bars.insert(2, duplicate)
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine(bars))

    assert (
        strategy._recover_thesis_anchor_from_history(
            "NFO:NIFTY2690823650CE",
            session_scope="2026-09-08",
            vwap=105.0,
            observation_anchor="2026-09-08T10:03:00+05:30",
        )
        is None
    )


def test_recovery_fails_closed_on_conflicting_completed_same_minute_bars():
    """Inconsistent duplicate OHLC cannot produce a trustworthy session VWAP."""
    bars = [
        _bar("2026-09-08T10:00:00", open_=100, high=100, low=100, close=100),
        _bar("2026-09-08T10:01:00", open_=110, high=110, low=110, close=110),
        _bar("2026-09-08T10:01:00", open_=120, high=120, low=120, close=120),
        _bar("2026-09-08T10:02:00", open_=90, high=90, low=90, close=90),
    ]
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine(bars))

    assert (
        strategy._recover_thesis_anchor_from_history(
            "NFO:NIFTY2690823650CE",
            session_scope="2026-09-08",
            vwap=100.0,
            observation_anchor="2026-09-08T10:03:00+05:30",
        )
        is None
    )


def test_recovery_ignores_impossible_ohlc_candle():
    bars = [
        _bar("2026-09-08T10:00:00", open_=100, high=100, low=100, close=100),
        _bar("2026-09-08T10:01:00", open_=120, high=105, low=99, close=105),
    ]
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine(bars))

    assert (
        strategy._recover_thesis_anchor_from_history(
            "NFO:NIFTY2690823650CE",
            session_scope="2026-09-08",
            vwap=100.0,
            observation_anchor="2026-09-08T10:02:00+05:30",
        )
        is None
    )


def test_zero_volume_history_cannot_arm_a_fresh_vwap_touch():
    bars = [
        _bar("2026-09-08T10:00:00", open_=110, high=110, low=110, close=110),
        _bar(
            "2026-09-08T10:01:00",
            open_=100,
            high=100,
            low=100,
            close=100,
            volume=0.0,
        ),
    ]
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine(bars))

    assert (
        strategy._recover_thesis_anchor_from_history(
            "NFO:NIFTY2690823650CE",
            session_scope="2026-09-08",
            vwap=110.0,
            observation_anchor="2026-09-08T10:02:00+05:30",
        )
        is None
    )


def test_recovery_preserves_real_touch_with_identical_duplicate():
    """Deduplication must retain an actual valid completed VWAP reclaim anchor."""
    bars = [
        _bar("2026-09-08T10:00:00", open_=110, high=110, low=110, close=110),
        _bar("2026-09-08T10:01:00", open_=90, high=90, low=90, close=90),
    ]
    bars.append(dict(bars[-1]))
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine(bars))
    anchor = strategy._recover_thesis_anchor_from_history(
        "NFO:NIFTY2690823650CE",
        session_scope="2026-09-08",
        vwap=100.0,
        observation_anchor="2026-09-08T10:02:00+05:30",
    )
    assert anchor == "2026-09-08 04:31:00+00:00"


def test_recovery_ignores_provisional_version_of_valid_completed_bar():
    """An unfinished market-data update must not invalidate the final bar."""
    first = _bar("2026-09-08T10:00:00", open_=110, high=110, low=110, close=110)
    final = _bar("2026-09-08T10:01:00", open_=90, high=90, low=90, close=90)
    provisional = dict(final, close=91, is_complete=False, is_provisional=True)
    strategy = VWAPProStrategy(
        VWAPProStrategyConfig(), _HistoryEngine([first, provisional, final])
    )
    anchor = strategy._recover_thesis_anchor_from_history(
        "NFO:NIFTY2690823650CE",
        session_scope="2026-09-08",
        vwap=100.0,
        observation_anchor="2026-09-08T10:02:00+05:30",
    )
    assert anchor == "2026-09-08 04:31:00+00:00"


def test_delayed_reset_cannot_rewind_same_session_thesis(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    symbol = "NFO:NIFTY2690823650CE"
    scope = (symbol, "2026-09-08")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine([]))
    reset = _indicators(
        session_date="2026-09-08", latest_bar_ts="2026-09-08T10:04:00+05:30"
    )
    reset.update(open=101.0, high=102.0, low=99.0, close=99.5)
    assert strategy._evaluate_signal(symbol, reset, 99.5) is None
    newer_anchor = "2026-09-08 04:34:00+00:00"
    assert strategy._thesis_anchor_by_scope[scope] == newer_anchor

    delayed = dict(reset, latest_bar_ts="2026-09-08T04:30:00+00:00")
    assert strategy._evaluate_signal(symbol, delayed, 99.5) is None
    assert strategy.last_no_vote_reason == "vwap_thesis_observation_out_of_order"
    assert strategy._thesis_anchor_by_scope[scope] == newer_anchor

    # An earlier above-VWAP continuation cannot borrow the later thesis.
    delayed_continuation = _indicators(
        session_date="2026-09-08", latest_bar_ts="2026-09-08T10:03:00+05:30"
    )
    assert strategy._evaluate_signal(symbol, delayed_continuation, 103.0) is None
    assert strategy.last_no_vote_reason == "vwap_thesis_observation_out_of_order"
    assert strategy._thesis_anchor_by_scope[scope] == newer_anchor

    current = _indicators(
        session_date="2026-09-08", latest_bar_ts="2026-09-08T10:05:00+05:30"
    )
    signal = strategy._evaluate_signal(symbol, current, 103.0)
    assert signal is not None
    assert signal.metadata["setup_candle_timestamp"] == newer_anchor

    # Equal and later observations retain normal reset behavior.
    assert strategy._evaluate_signal(symbol, reset, 99.5) is None
    assert strategy._thesis_anchor_by_scope[scope] == newer_anchor
    later = dict(reset, latest_bar_ts="2026-09-08T10:06:00+05:30")
    assert strategy._evaluate_signal(symbol, later, 99.5) is None
    assert strategy._thesis_anchor_by_scope[scope] == "2026-09-08 04:36:00+00:00"


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize(
    "changes",
    [
        {"is_complete": False},
        {"is_provisional": True},
        {"synthetic": True},
        {"volume": 0.0},
        {"low": 98.0},
        {"high": 104.0},
    ],
)
def test_unverified_live_touch_cannot_renew_existing_thesis(monkeypatch, side, changes):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    symbol = f"NFO:NIFTY2690823650{side}"
    scope = (symbol, "2026-09-08")
    old = "2026-09-08 04:30:00+00:00"
    reset = _bar("2026-09-08T10:04:00", open_=101, high=102, low=99, close=99.5)
    history = _HistoryEngine([dict(reset, **changes)])
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), history)
    strategy._thesis_anchor_by_scope[scope] = old
    indicators = _indicators(
        session_date="2026-09-08", latest_bar_ts="2026-09-08T10:04:00+05:30"
    )
    indicators.update(
        open=101.0,
        high=102.0,
        low=99.0,
        close=99.5,
        direction_bias=side,
        underlying_direction_bias=side,
    )
    assert strategy._evaluate_signal(symbol, indicators, 99.5) is None
    assert strategy.last_no_vote_reason == "vwap_signal_bar_unconfirmed"
    assert strategy._thesis_anchor_by_scope[scope] == old

    # When the actual completed bar arrives, renew exactly once.
    history.rows = [reset]
    assert strategy._evaluate_signal(symbol, indicators, 99.5) is None
    assert strategy.last_no_vote_reason == "vwap_thesis_reset"
    assert strategy._thesis_anchor_by_scope[scope] == "2026-09-08 04:34:00+00:00"


def test_strict_live_touch_rejects_explicit_provisional_snapshot(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    symbol = "NFO:NIFTY2690823650CE"
    row = _bar("2026-09-08T10:04:00", open_=101, high=102, low=99, close=99.5)
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine([row]))
    indicators = _indicators(
        session_date="2026-09-08", latest_bar_ts="2026-09-08T10:04:00+05:30"
    )
    indicators.update(open=101.0, high=102.0, low=99.0, close=99.5, is_complete=False)
    assert strategy._evaluate_signal(symbol, indicators, 99.5) is None
    assert strategy.last_no_vote_reason == "vwap_signal_bar_unconfirmed"
    assert strategy._thesis_anchor_by_scope == {}


def test_strict_live_flat_traded_bar_can_reset_thesis(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    symbol = "NFO:NIFTY2690823650CE"
    row = _bar("2026-09-08T10:04:00", open_=99, high=99, low=99, close=99)
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _HistoryEngine([row]))
    indicators = _indicators(
        session_date="2026-09-08", latest_bar_ts="2026-09-08T10:04:00+05:30"
    )
    indicators.update(open=99.0, high=99.0, low=99.0, close=99.0)
    assert strategy._evaluate_signal(symbol, indicators, 99.0) is None
    assert strategy.last_no_vote_reason == "vwap_thesis_reset"
    assert (
        strategy._thesis_anchor_by_scope[(symbol, "2026-09-08")]
        == "2026-09-08 04:34:00+00:00"
    )
