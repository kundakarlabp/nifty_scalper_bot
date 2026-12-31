"""Unit tests for market regime manager indicator integration."""

from __future__ import annotations

import time
from dataclasses import dataclass

import pytest

from nifty_scalper_bot.core.market_regime import MarketRegimeDetector, RegimeSnapshot
from nifty_scalper_bot.core.market_regime_manager import MarketRegimeManager


@dataclass(slots=True)
class DummyIndicators:
    """Indicator provider that speaks the production get_indicators contract."""

    def get_indicators(self, symbol: str, names=None) -> dict[str, float]:
        del symbol, names
        return {
            "ema_fast": 102.0,
            "ema_slow": 100.0,
            "adx": 32.0,
            "atr": 14.0,
            "volume_spike_ratio": 1.1,
            "iv_rank": 10.0,
            "price": 100.0,
            "close": 100.0,
            "price_momentum": 0.02,
        }


@pytest.mark.asyncio
async def test_refresh_from_indicators_updates_snapshot() -> None:
    """Ensure indicator refresh updates regime state and history."""

    detector = MarketRegimeDetector()
    indicators = DummyIndicators()
    manager = MarketRegimeManager(
        detector,
        indicators=indicators,
        regime_settings={
            "symbol": "NIFTY",
            "atr_trend_threshold": 1.5,
            "vol_threshold": 25.0,
        },
    )

    await manager.refresh_from_indicators()

    assert manager.get_current_regime() == "trend"
    history = manager.get_history(limit=5)
    assert any(snapshot.regime == "trend" for snapshot in history)


@pytest.mark.asyncio
async def test_refresh_from_indicators_does_not_fabricate_features() -> None:
    """A mapping-style .get() provider must not invent ema/price evidence."""

    class MappingOnlyIndicators:
        def get(self, key: str) -> float:
            return {"atr_trend": 2.0, "volatility_index": 10.0}[key]

    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(
        detector,
        indicators=MappingOnlyIndicators(),
        regime_settings={"symbol": "NIFTY"},
    )

    await manager.refresh_from_indicators()

    assert manager.get_latest_snapshot() is None


def test_can_trade_respects_bypass_toggle() -> None:
    """Verify bypass toggle allows trading even when regime blocks it."""

    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector)
    manager.block_thresholds["VOLATILE"] = 0.5
    snapshot = RegimeSnapshot(
        symbol="NIFTY",
        regime="VOLATILE",
        confidence=0.9,
        reason="vol spike",
        updated_at=time.time(),
        adjustments={},
    )
    manager.ingest_snapshot(snapshot)

    assert manager.can_trade(record_decision=False) is False
    assert manager.toggle_bypass() is True
    assert manager.can_trade(record_decision=False) is True


@pytest.mark.asyncio
async def test_indicator_refresh_does_not_double_ingest_transition(monkeypatch) -> None:
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(
        detector,
        indicators=DummyIndicators(),
        transition_confirmations=2,
    )
    manager.ingest_snapshot(
        RegimeSnapshot(
            symbol="NIFTY",
            regime="trend",
            confidence=0.80,
            reason="baseline",
            updated_at=time.time(),
            adjustments={},
        )
    )
    candidate = RegimeSnapshot(
        symbol="NIFTY",
        regime="range",
        confidence=0.70,
        reason="single-observation",
        updated_at=time.time(),
        adjustments={},
    )

    def _evaluate(*args, **kwargs):
        del args, kwargs
        detector._record_snapshot(candidate)
        return candidate

    monkeypatch.setattr(detector, "evaluate", _evaluate)
    await manager.refresh_from_indicators()

    assert manager.get_current_regime() == "trend"
    diagnostics = manager.build_diagnostics()
    assert diagnostics["transition"]["pending_regime"] == "RANGE"
    assert diagnostics["transition"]["pending_count"] == 1


@pytest.mark.asyncio
async def test_refresh_ignores_price_only_inputs_instead_of_fabricating_range() -> None:
    class PriceOnlyIndicators:
        def get_indicators(self, symbol: str, names=None) -> dict[str, float]:
            del symbol, names
            return {"price": 22750.0, "close": 22750.0}

    manager = MarketRegimeManager(
        MarketRegimeDetector(),
        indicators=PriceOnlyIndicators(),
    )

    await manager.refresh_from_indicators()

    assert manager.get_latest_snapshot() is None
    assert manager.get_raw_snapshot() is None


@pytest.mark.asyncio
async def test_verified_completed_session_history_feeds_range_momentum(
    monkeypatch,
) -> None:
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from nifty_scalper_bot.core import market_regime_manager as regime_module

    session_now = datetime(2026, 11, 20, 11, 30, tzinfo=ZoneInfo("Asia/Kolkata"))

    class FixedSessionDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return session_now.astimezone(tz) if tz is not None else session_now

    monkeypatch.setattr(regime_module, "datetime", FixedSessionDateTime)

    class HistoryIndicators:
        def get_indicators(self, symbol, names=None):
            return {"adx": 10.0, "atr": 4.0, "volume_spike_ratio": 1.0}

        def get_history(self, symbol, count=None, *, field="close"):
            assert field == "bars" and count == 16
            last = session_now.replace(second=0, microsecond=0) - timedelta(minutes=1)
            return [
                {
                    "timestamp": last - timedelta(minutes=idx),
                    "close": 25000.0 + (idx % 2) * 0.1,
                    "is_complete": True,
                    "is_provisional": False,
                }
                for idx in reversed(range(8))
            ]

    diagnostics = []

    def capture_diagnostic(_logger, key, message, *args, **kwargs):
        if key.startswith("regime_input_verification:"):
            diagnostics.append((message % args, kwargs["extra"]))

    monkeypatch.setattr(regime_module, "log_throttled", capture_diagnostic)
    manager = MarketRegimeManager(
        MarketRegimeDetector(), indicators=HistoryIndicators()
    )
    await manager.refresh_from_indicators()
    raw = manager.get_raw_snapshot()
    assert raw.regime == "range"
    message, extra = diagnostics[-1]
    bar_timestamp = (session_now - timedelta(minutes=1)).timestamp()
    assert extra["completed_bar_timestamp"] == bar_timestamp
    assert extra["evaluation_timestamp"] == raw.updated_at
    assert f"completed_bar_timestamp={bar_timestamp}" in message
    assert f"evaluation_timestamp={raw.updated_at}" in message
    assert "shadow_transition_candidate_v2=None" in message
    assert "broader_displacement_atr=None" in message
    assert extra["shadow_transition_candidate_v2"] is None


@pytest.mark.asyncio
async def test_stale_or_unfinished_history_never_proves_range() -> None:
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    class StaleHistoryIndicators:
        def get_indicators(self, symbol, names=None):
            return {"adx": 10.0, "atr": 4.0}

        def get_history(self, symbol, count=None, *, field="close"):
            stamp = datetime.now(ZoneInfo("Asia/Kolkata")) - timedelta(minutes=15)
            return [
                {
                    "timestamp": stamp - timedelta(minutes=i),
                    "close": 25000.0,
                    "is_complete": i > 0,
                    "is_provisional": i == 0,
                }
                for i in range(8)
            ]

    manager = MarketRegimeManager(
        MarketRegimeDetector(), indicators=StaleHistoryIndicators()
    )
    await manager.refresh_from_indicators()
    assert manager.get_raw_snapshot().regime == "unknown"
    assert manager.get_raw_snapshot().reason == "range_evidence_unverified"


def test_raw_low_activity_blocks_while_stable_trend_is_held() -> None:
    manager = MarketRegimeManager(MarketRegimeDetector(), transition_confirmations=3)
    manager.ingest_snapshot(
        RegimeSnapshot(
            symbol="NIFTY",
            regime="trend",
            confidence=0.8,
            reason="confirmed_trend",
            updated_at=time.time(),
            adjustments={},
        )
    )
    manager.ingest_snapshot(
        RegimeSnapshot(
            symbol="NIFTY",
            regime="low_activity",
            confidence=0.75,
            reason="current_low_activity",
            updated_at=time.time(),
            adjustments={},
        )
    )

    assert manager.get_latest_snapshot().regime == "trend"
    assert manager.get_raw_snapshot().regime == "low_activity"
    assert manager.get_execution_snapshot().regime == "low_activity"
    assert manager.can_trade(record_decision=False) is False
    assert "regime_low_activity" in manager.get_filter_reasons()


def test_raw_event_threshold_causes_immediate_safety_transition() -> None:
    manager = MarketRegimeManager(MarketRegimeDetector(), transition_confirmations=3)
    manager.ingest_snapshot(
        RegimeSnapshot(
            symbol="NIFTY",
            regime="trend",
            confidence=0.8,
            reason="confirmed_trend",
            updated_at=time.time(),
            adjustments={},
        )
    )
    manager.ingest_snapshot(
        RegimeSnapshot(
            symbol="NIFTY",
            regime="event",
            confidence=0.9,
            reason="fresh_event",
            updated_at=time.time(),
            adjustments={},
        )
    )

    assert manager.get_latest_snapshot().regime == "event"
    assert manager.get_raw_snapshot().regime == "event"
    assert manager.can_trade(record_decision=False) is False
    assert any(
        reason.startswith("regime_block_") for reason in manager.get_filter_reasons()
    )


@pytest.mark.parametrize("invalid_time", ("future", "nan"))
def test_invalid_raw_regime_timestamp_fails_closed(invalid_time: str) -> None:
    manager = MarketRegimeManager(MarketRegimeDetector())
    timestamp = time.time() + 3600.0 if invalid_time == "future" else float("nan")
    manager.ingest_snapshot(
        RegimeSnapshot(
            symbol="NIFTY",
            regime="trend",
            confidence=0.8,
            reason="unverified_clock",
            updated_at=timestamp,
            adjustments={},
        )
    )

    assert manager.can_trade(record_decision=False) is False
    assert "regime_timestamp_invalid" in manager.get_filter_reasons()


def test_nonfinite_raw_regime_confidence_fails_closed() -> None:
    manager = MarketRegimeManager(MarketRegimeDetector())
    manager.ingest_snapshot(
        RegimeSnapshot(
            symbol="NIFTY",
            regime="trend",
            confidence=float("nan"),
            reason="unverified_confidence",
            updated_at=time.time(),
            adjustments={},
        )
    )

    assert manager.can_trade(record_decision=False) is False
    assert "confidence_invalid" in manager.get_filter_reasons()


def test_directional_transition_counts_only_adjacent_completed_bars() -> None:
    manager = MarketRegimeManager(MarketRegimeDetector(), transition_confirmations=2)
    now = time.time()
    first = float(int(now // 60) * 60 - 180)
    manager.ingest_snapshot(RegimeSnapshot("NIFTY", "trend", 0.8, "baseline", now))
    for i, bar_at in enumerate((first, first, first - 60, first + 120)):
        manager.ingest_snapshot(
            RegimeSnapshot(
                "NIFTY",
                "range",
                0.8,
                "candidate",
                now + i * 0.01,
                {"completed_bar_timestamp": bar_at},
            )
        )
        assert manager.get_current_regime() == "trend"
    manager.ingest_snapshot(
        RegimeSnapshot(
            "NIFTY",
            "range",
            0.8,
            "confirmed",
            now + 0.1,
            {"completed_bar_timestamp": first + 180},
        )
    )
    assert manager.get_current_regime() == "range"


def test_missing_candle_identity_cannot_confirm_directional_transition() -> None:
    manager = MarketRegimeManager(MarketRegimeDetector(), transition_confirmations=2)
    now = time.time()
    manager.ingest_snapshot(RegimeSnapshot("NIFTY", "trend", 0.8, "baseline", now))
    for offset in (0.01, 0.02, 0.03):
        manager.ingest_snapshot(
            RegimeSnapshot(
                "NIFTY",
                "range",
                0.8,
                "no completed evidence",
                now + offset,
                {"completed_bar_timestamp": 0.0},
            )
        )
    assert manager.get_current_regime() == "trend"
    manager.ingest_snapshot(RegimeSnapshot("NIFTY", "event", 0.99, "shock", now + 0.04))
    assert manager.get_current_regime() == "event"


def test_live_regime_requires_completed_evidence_and_reconfirms_after_gap(
    monkeypatch,
) -> None:
    from nifty_scalper_bot.core import market_regime_manager as regime_module

    clock = [float(int(time.time() // 60) * 60 + 15)]
    monkeypatch.setattr(regime_module.time, "time", lambda: clock[0])
    manager = MarketRegimeManager(
        MarketRegimeDetector(),
        regime_settings={"symbol": "NSE:NIFTY", "require_completed_evidence": True},
    )

    def ingest(*, stamp=None, symbol="NSE:NIFTY", regime="trend"):
        adjustments = {} if stamp is None else {"completed_bar_timestamp": stamp}
        manager.ingest_snapshot(
            RegimeSnapshot(symbol, regime, 0.8, "test", clock[0], adjustments)
        )

    ingest()
    assert manager.get_current_regime() is None
    assert not manager.can_trade()
    manager.set_regime_filter_bypass(True)
    assert not manager.can_trade()
    manager.set_regime_filter_bypass(False)
    first = clock[0] - 75
    ingest(stamp=first)
    clock[0] += 1
    ingest(stamp=first)
    assert not manager.can_trade()
    assert manager.evaluate_trade().confirmed_completed_bars == 0
    clock[0] += 59
    ingest(stamp=first + 60)
    assert manager.can_trade(
        expected_regime="TREND", expected_completed_bar_timestamp=first + 60
    )
    assert manager.evaluate_trade().confirmed_completed_bars == 2
    assert not manager.can_trade(
        expected_regime="RANGE", expected_completed_bar_timestamp=first + 60
    )
    assert not manager.can_trade(
        expected_regime="TREND", expected_completed_bar_timestamp=first
    )
    ingest(stamp=first + 60, symbol="NFO:OTHER", regime="event")
    assert manager.can_trade()
    clock[0] += 120
    ingest(stamp=first + 180)
    assert not manager.can_trade()
    clock[0] += 60
    ingest(stamp=first + 240)
    assert manager.can_trade()
    ingest(stamp=first + 180, regime="range")
    assert manager.can_trade(
        expected_regime="TREND", expected_completed_bar_timestamp=first + 240
    )
    clock[0] += 181
    assert not manager.can_trade()


def test_completed_regime_inputs_exclude_provisional_and_unverified_volume(
    monkeypatch,
) -> None:
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from nifty_scalper_bot.strategies.indicators import IndicatorEngine

    engine = IndicatorEngine()
    start = datetime(2026, 11, 27, 9, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    rows = []
    for i in range(65):
        close = 25000.0 + 1.25 * i
        rows.append(
            {
                "timestamp": start + timedelta(minutes=i),
                "open": close - 1,
                "high": close + 2,
                "low": close - 2,
                "close": close,
                "volume": 1000,
                "is_complete": True,
                "is_provisional": False,
            }
        )
    now = start + timedelta(minutes=65, seconds=20)
    monkeypatch.setattr(engine, "get_history", lambda *args, **kwargs: list(rows))
    baseline = engine.get_completed_regime_inputs("NSE:NIFTY", now=now)
    assert baseline["verified_completed_bars"] == 65
    assert baseline["broader_60bar_directional_efficiency"] == 1
    assert baseline["broader_60bar_displacement_atr"] == pytest.approx(73.75 / 4)
    assert baseline["adx"] == 100.0
    assert MarketRegimeDetector().evaluate("NSE:NIFTY", baseline).regime == "trend"
    assert "volume_spike_ratio" not in baseline
    assert (
        engine.get_completed_regime_inputs("NFO:NIFTY26NOVFUT", now=now)[
            "volume_spike_ratio"
        ]
        == 1
    )
    rows[-1]["volume"] = 0
    assert "volume_spike_ratio" not in engine.get_completed_regime_inputs(
        "NFO:NIFTY26NOVFUT", now=now
    )
    rows.append(dict(rows[-1], timestamp=now, close=1e9, is_provisional=True))
    assert engine.get_completed_regime_inputs("NSE:NIFTY", now=now) == baseline
    rows.pop()
    missing = rows.pop(-3)
    assert engine.get_completed_regime_inputs("NSE:NIFTY", now=now) == {}
    rows.append(missing)
    rows.append(dict(rows[-1], close=rows[-1]["close"] + 0.5))
    assert engine.get_completed_regime_inputs("NSE:NIFTY", now=now) == {}


@pytest.mark.asyncio
async def test_regime_volume_uses_the_spot_bar_not_newer_futures_history(
    monkeypatch,
) -> None:
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from nifty_scalper_bot.core import market_regime_manager as regime_module
    from nifty_scalper_bot.strategies.indicators import IndicatorEngine
    from nifty_scalper_bot.utils.log_throttle import LogThrottle

    start = datetime(2026, 11, 27, 9, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    now = start + timedelta(minutes=65, seconds=20)
    future = "NFO:NIFTY26NOVFUT"
    rows = [
        {
            "timestamp": start + timedelta(minutes=i),
            "open": 25000.0,
            "high": 25002.0,
            "low": 24998.0,
            "close": 25000.0,
            "volume": 1000.0,
            "is_complete": True,
            "is_provisional": False,
        }
        for i in range(65)
    ]
    rows[-2]["volume"] = 2000.0
    rows[-1]["volume"] = 9000.0

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    class Hub:
        def get_active_futures_symbol(self):
            return future

    engine = IndicatorEngine()
    future_rows = rows[:-2]
    alignment_log = []
    throttle = LogThrottle()

    def capture_diagnostic(_logger, key, _message, *args, **kwargs):
        extra = kwargs["extra"]
        if extra["event"] == "REGIME_INPUT_VERIFICATION" and throttle.should_log(
            key, kwargs["interval_sec"]
        ):
            alignment_log.append(
                (extra["completed_bar_timestamp"], extra["volume_alignment"])
            )

    monkeypatch.setattr(
        engine,
        "get_history",
        lambda symbol, **kwargs: future_rows if symbol == future else rows[:-1],
    )
    monkeypatch.setattr(regime_module, "datetime", FixedDatetime)
    monkeypatch.setattr(regime_module.time, "time", lambda: now.timestamp())
    manager = MarketRegimeManager(
        MarketRegimeDetector(),
        indicators=engine,
        datahub=Hub(),
        regime_settings={"symbol": "NSE:NIFTY", "require_completed_evidence": True},
    )
    monkeypatch.setattr(regime_module, "log_throttled", capture_diagnostic)
    # Within the close-publication window no provisional classification may
    # become executable or consume a directional confirmation.
    now = start + timedelta(minutes=64, milliseconds=200)
    await manager.refresh_from_indicators()
    assert manager.get_raw_snapshot() is None
    assert not manager.can_trade()
    assert "regime_volume_alignment_pending" in manager.evaluate_trade().reasons

    # Optional volume cannot block forever if the futures close never arrives.
    now = start + timedelta(minutes=65, seconds=20)
    await manager.refresh_from_indicators()
    assert "regime_volume_alignment_pending" not in manager.evaluate_trade().reasons
    snapshot = manager.get_raw_snapshot()
    assert snapshot is not None
    assert snapshot.adjustments.get("volume_ratio") is None

    # Same-minute recovery after a late futures close must not be hidden by
    # the earlier mismatch; the newer futures row still cannot substitute.
    future_rows = rows
    now += timedelta(seconds=1)
    await manager.refresh_from_indicators()
    await manager.refresh_from_indicators()
    snapshot = manager.get_raw_snapshot()
    assert snapshot is not None
    assert (
        snapshot.adjustments["completed_bar_timestamp"]
        == rows[-2]["timestamp"].timestamp()
    )
    assert snapshot.adjustments["volume_ratio"] == 2.0
    spot_bar = rows[-2]["timestamp"].timestamp()
    assert alignment_log == [(spot_bar, "future_bar_mismatch"), (spot_bar, "aligned")]

    # The aligned bar becomes unavailable; a later futures bar cannot stand in.
    rows[-2]["volume"] = 0.0
    now += timedelta(seconds=1)
    await manager.refresh_from_indicators()
    snapshot = manager.get_raw_snapshot()
    assert snapshot is not None
    assert snapshot.adjustments.get("volume_ratio") is None


@pytest.mark.asyncio
async def test_paired_close_wait_preserves_confirmed_range(monkeypatch) -> None:
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from nifty_scalper_bot.core import market_regime_manager as regime_module

    now = datetime(2026, 12, 4, 10, 0, 0, 200000, tzinfo=ZoneInfo("Asia/Kolkata"))
    future = "NFO:NIFTY26DECFUT"
    future_ready = True
    spot_ready = True

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    class Hub:
        def get_active_futures_symbol(self):
            return future

    class Indicators:
        def get_completed_regime_inputs(self, symbol, *, now):
            bar = now.replace(second=0, microsecond=0) - timedelta(minutes=1)
            if symbol == future:
                if not future_ready:
                    bar -= timedelta(minutes=1)
                return {
                    "completed_bar_timestamp": bar.timestamp(),
                    "volume_spike_ratio": 1.0,
                }
            if not spot_ready:
                return {}
            return {
                "completed_bar_timestamp": bar.timestamp(),
                "verified_completed_bars": 40.0,
                "price": 25000.0,
                "close": 25000.0,
                "price_series": [25000.0] * 16,
                "adx": 10.0,
                "atr": 4.0,
                "ema_fast": 25000.0,
                "ema_slow": 25000.0,
            }

    monkeypatch.setattr(regime_module, "datetime", FixedDatetime)
    monkeypatch.setattr(regime_module.time, "time", lambda: now.timestamp())
    manager = MarketRegimeManager(
        MarketRegimeDetector(),
        indicators=Indicators(),
        datahub=Hub(),
        regime_settings={
            "symbol": "NSE:NIFTY",
            "require_completed_evidence": True,
            "transition_confirmations": 2,
        },
    )
    await manager.refresh_from_indicators()
    now += timedelta(minutes=1)
    await manager.refresh_from_indicators()
    previous = manager.get_raw_snapshot()
    assert previous is not None
    assert manager.can_trade()

    # Spot closes first: keep the preceding confirmation and block entries.
    now += timedelta(minutes=1)
    future_ready = False
    await manager.refresh_from_indicators()
    assert manager.get_raw_snapshot() is previous
    assert not manager.can_trade()
    assert "regime_volume_alignment_pending" in manager.evaluate_trade().reasons

    # Futures closes within the same minute; the previous adjacent RANGE
    # observation must carry forward without another two-bar warmup.
    now += timedelta(milliseconds=600)
    future_ready = True
    await manager.refresh_from_indicators()
    assert manager.can_trade()
    assert manager.get_raw_snapshot() is not previous

    # A subsequent missing pair must not remain labelled a normal two-second
    # wait after the refresh deadline. It must also never reuse the old RANGE.
    now += timedelta(minutes=1)
    future_ready = False
    await manager.refresh_from_indicators()
    assert "regime_volume_alignment_pending" in manager.evaluate_trade().reasons
    now += timedelta(seconds=3)
    overdue = manager.evaluate_trade()
    assert not overdue.allowed
    assert "regime_volume_alignment_refresh_overdue" in overdue.reasons
    assert "regime_volume_alignment_pending" not in overdue.reasons

    # Publication of missing spot evidence ends the obsolete wait, but UNKNOWN
    # still blocks entry and must be the primary diagnostic.
    spot_ready = False
    await manager.refresh_from_indicators()
    unavailable = manager.evaluate_trade()
    assert not unavailable.allowed
    assert unavailable.reasons[0] == "regime_unknown"
    assert "regime_volume_alignment_refresh_overdue" not in unavailable.reasons
    assert manager._pending_volume_bar is None


def test_shared_price_path_keeps_flat_and_directional_evidence_distinct():
    from nifty_scalper_bot.utils.indicators import price_path_metrics

    assert price_path_metrics([100.0, 102.0, 101.0]) == (1.0, 3.0, 1 / 3)
    assert price_path_metrics([102.0, 100.0]) == (-2.0, 2.0, 1.0)
    assert price_path_metrics([100.0, 100.0]) == (0.0, 0.0, None)


def test_indicator_history_does_not_promote_synthetic_or_incomplete_rows():
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from nifty_scalper_bot.strategies.indicators import IndicatorEngine

    engine = IndicatorEngine()
    symbol = "NSE:NIFTY"
    start = datetime(2026, 11, 30, 9, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    rows = [
        {
            "timestamp": start + timedelta(minutes=i),
            "open": 25000.0,
            "high": 25001.0,
            "low": 24999.0,
            "close": 25000.0,
            "volume": 0,
        }
        for i in range(8)
    ]
    rows[5]["synthetic"] = True
    rows[6]["is_provisional"] = True
    rows[7]["is_complete"] = False
    for row in rows:
        engine.ingest_bar(symbol, row)
    assert len(engine.get_history(symbol, field="bars")) == 5
    assert engine.replace_history(symbol, rows) == 5
    engine.update_price(symbol, rows[5], volume=0, timestamp=rows[5]["timestamp"])
    assert len(engine.get_history(symbol, field="bars")) == 5


def test_gate_decision_retains_evidence_after_next_snapshot():
    detector = MarketRegimeDetector()
    manager = MarketRegimeManager(detector, transition_confirmations=1)
    trend = RegimeSnapshot("NIFTY", "trend", 0.8, "trend", time.time())
    manager.ingest_snapshot(trend)
    decision = manager.evaluate_trade()
    manager.ingest_snapshot(
        RegimeSnapshot("NIFTY", "event", 0.99, "shock", time.time())
    )
    assert decision.allowed
    assert decision.execution_snapshot is trend
    assert decision.raw_snapshot is trend
    assert decision.stable_snapshot is trend
    assert manager.can_trade() is False
    assert "regime_block_event" in manager.get_filter_reasons()


def test_underlying_close_requests_coalesce_without_option_refresh():
    import asyncio

    async def exercise():
        manager = MarketRegimeManager(
            MarketRegimeDetector(),
            regime_settings={"symbol": "NSE:NIFTY"},
        )
        manager._refresh_loop = asyncio.get_running_loop()
        manager.request_refresh("NFO:NIFTY26DEC25000CE")
        await asyncio.sleep(0)
        assert not manager._refresh_requested.is_set()
        manager.request_refresh("NSE:NIFTY")
        manager.request_refresh("NSE:NIFTY")
        await asyncio.sleep(0)
        assert manager._refresh_requested.is_set()

    asyncio.run(exercise())


def test_fresh_intrabar_shock_latches_until_completed_observation(monkeypatch) -> None:
    from types import SimpleNamespace

    from nifty_scalper_bot.core import market_regime_manager as regime_module

    clock = [float(int(time.time() // 60) * 60 + 15)]
    monkeypatch.setattr(regime_module.time, "time", lambda: clock[0])
    quote = {"symbol": "NSE:NIFTY", "ltp": 25000.0}

    def get_quote(_symbol, *, allow_pull):
        assert allow_pull is False
        return quote

    manager = MarketRegimeManager(
        MarketRegimeDetector(),
        datahub=SimpleNamespace(get_quote=get_quote),
        regime_settings={"symbol": "NSE:NIFTY", "require_completed_evidence": True},
    )

    def ingest(stamp):
        manager.ingest_snapshot(
            RegimeSnapshot(
                "NSE:NIFTY",
                "trend",
                0.8,
                "completed",
                clock[0],
                {
                    "completed_bar_timestamp": stamp,
                    "completed_reference_price": 25000.0,
                    "intrabar_event_move_points": 35.0,
                },
            )
        )

    first = clock[0] - 75
    ingest(first)
    clock[0] += 60
    ingest(first + 60)
    quote["timestamp_ms"] = clock[0] * 1000
    assert manager.can_trade()
    quote.update(ltp=25040.0, timestamp_ms=(clock[0] - 5) * 1000)
    assert manager.can_trade()
    quote.update(symbol="NFO:OTHER", timestamp_ms=clock[0] * 1000)
    assert manager.can_trade()
    quote.update(symbol="NSE:NIFTY")
    assert not manager.can_trade()
    assert "regime_block_intrabar_spot_shock" in manager.get_filter_reasons()
    assert manager.get_current_regime() == "trend"
    quote.update(ltp=25000.0)
    assert not manager.can_trade()
    clock[0] += 60
    ingest(first + 120)
    quote["timestamp_ms"] = clock[0] * 1000
    assert manager.can_trade()


@pytest.mark.parametrize(
    "mode,complete_prior",
    [
        ("LIVE_SIMULATION", True),
        ("LIVE_SIMULATION", False),
        ("LIVE", True),
    ],
)
def test_opening_adx_warmup_preserves_current_session_evidence(
    monkeypatch, mode, complete_prior
) -> None:
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from nifty_scalper_bot.strategies.indicators import IndicatorEngine

    engine = IndicatorEngine()
    start = datetime(2026, 11, 30, 9, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    prior_start = (start - timedelta(days=3)).replace(hour=15, minute=2)
    rows = [
        {
            "timestamp": anchor + timedelta(minutes=i),
            "open": price + i - 0.5,
            "high": price + i + 1,
            "low": price + i - 1,
            "close": price + i,
            "volume": 1000.0,
            "is_complete": True,
            "is_provisional": False,
        }
        for anchor, count, price in (
            (prior_start, 28 if complete_prior else 27, 25000.0),
            (start, 28, 25030.0),
        )
        for i in range(count)
    ]
    monkeypatch.setattr(engine, "get_history", lambda *args, **kwargs: list(rows))
    monkeypatch.setenv("EXECUTION_MODE", mode)
    monkeypatch.setenv("REPLAY_ISOLATED_PROCESS", "true")
    monkeypatch.setenv("BROKER_SIMULATION", "true")
    for flag in (
        "ALLOW_REAL_BROKER",
        "ALLOW_NETWORK",
        "ENABLE_LIVE",
        "ENABLE_LIVE_TRADING",
        "ORDERS__ENABLE_LIVE",
        "PAPER__ENABLED",
        "PAPER_MODE",
        "SHADOW_MODE",
    ):
        monkeypatch.setenv(flag, "false")
    now = start + timedelta(minutes=21, seconds=1)
    monkeypatch.setenv("REGIME_OPENING_ADX_WARMUP_REPLAY", "false")
    baseline = engine.get_completed_regime_inputs("NSE:NIFTY", now=now)
    assert "adx" not in baseline
    assert baseline["verified_completed_bars"] == 21
    monkeypatch.setenv("REGIME_OPENING_ADX_WARMUP_REPLAY", "true")
    candidate = engine.get_completed_regime_inputs("NSE:NIFTY", now=now)
    if mode == "LIVE_SIMULATION" and complete_prior:
        assert candidate.pop("opening_adx_warmup_bars") == 28
        assert candidate.pop("adx") == pytest.approx(100)
    assert candidate == baseline
    later = start + timedelta(minutes=28, seconds=1)
    assert "opening_adx_warmup_bars" not in engine.get_completed_regime_inputs(
        "NSE:NIFTY", now=later
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,expected",
    [
        ("trend_up", "trend"),
        ("trend_down", "trend"),
        ("opening_25", "trend"),
        ("opening_24", "unknown"),
        ("opening_25_live", "trend"),
        ("opening_25_live_rollback", "unknown"),
        ("live_adaptive", "trend"),
        ("live_adaptive_weak", "unknown"),
        ("live_adaptive_short", "unknown"),
        ("live_adaptive_rollback", "unknown"),
        ("opening_25_disabled", "unknown"),
        ("opening_25_missing_vwap", "unknown"),
        ("trend_pullback_crossings", "trend"),
        ("trend_down_pullback_crossings", "trend"),
        ("trend_shallow_positive_slope", "trend"),
        ("live_trend_low_volume", "trend"),
        ("trend_down_low_volume", "trend"),
        ("low_volume_unconfirmed_structure", "unknown"),
        ("low_volume_range", "unknown"),
        ("live_quiet_range", "range"),
        ("live_quiet_range_zero_volume", "unknown"),
        ("live_quiet_range_low_activity", "low_activity"),
        ("spot_soft_live_quiet_range", "unknown"),
        ("range", "range"),
        ("live", "trend"),
        ("live_rollback", "unknown"),
        ("disabled", "unknown"),
        ("spot_trend_future_range", "range"),
        ("spot_soft_live", "trend"),
        ("spot_soft_replay", "trend"),
        ("spot_soft_range", "range"),
        ("spot_soft_misaligned", "unknown"),
        ("spot_soft_future_hazard", "volatile"),
        ("spot_soft_down", "trend"),
        ("spot_soft_no_structure", "unknown"),
        ("spot_soft_missing", "unknown"),
        ("spot_soft_future_event", "event"),
        ("spot_soft_future_quiet", "low_activity"),
        ("future_soft", "trend"),
        ("future_soft_no_structure", "unknown"),
        ("spot_real_spike", "volatile"),
        ("future_real_spike", "volatile"),
        ("spot_range_future_trend", "trend"),
        ("spot_trend_future_missing", "unknown"),
        ("misaligned", "unknown"),
        ("missing_vwap", "unknown"),
        ("opposing_vwap", "trend"),
        ("trend_price_below_vwap", "trend"),
        ("trend_down_price_above_vwap", "trend"),
        ("both_opposing_vwap", "unknown"),
        ("future_volatile", "volatile"),
        ("future_event", "event"),
        ("spot_event", "event"),
        ("quiet_volume", "low_activity"),
    ],
)
async def test_futures_regime_live_and_replay_preserve_safety(
    monkeypatch, case, expected
) -> None:
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from nifty_scalper_bot.core import market_regime_manager as regime_module

    now = datetime(2026, 12, 8, 11, 0, 10, tzinfo=ZoneInfo("Asia/Kolkata"))
    future = "NFO:NIFTY26DECFUT"
    live_cases = {
        "spot_soft_live",
        "live",
        "live_rollback",
        "live_trend_low_volume",
        "live_quiet_range",
        "live_quiet_range_zero_volume",
        "live_quiet_range_low_activity",
        "spot_soft_live_quiet_range",
        "opening_25_live",
        "opening_25_live_rollback",
        "live_adaptive",
        "live_adaptive_weak",
        "live_adaptive_short",
        "live_adaptive_rollback",
    }
    monkeypatch.setenv(
        "REGIME_FUTURES_STRUCTURE_V3_ENABLED",
        "true" if case in live_cases and not case.endswith("_rollback") else "false",
    )
    monkeypatch.setenv(
        "EXECUTION_MODE", "LIVE" if case in live_cases else "LIVE_SIMULATION"
    )
    monkeypatch.setenv(
        "REGIME_FUTURES_LED_ENABLED", "false" if case == "live_rollback" else "true"
    )
    monkeypatch.setenv("REPLAY_ISOLATED_PROCESS", "true")
    monkeypatch.setenv("BROKER_SIMULATION", "true")
    monkeypatch.setenv(
        "REGIME_FUTURES_LED_REPLAY", "false" if case == "disabled" else "true"
    )
    monkeypatch.setenv(
        "REGIME_FUTURES_OPENING_25_REPLAY",
        (
            "true"
            if case.startswith("opening_") and case != "opening_25_disabled"
            else "false"
        ),
    )
    for flag in (
        "ALLOW_REAL_BROKER",
        "ALLOW_NETWORK",
        "ENABLE_LIVE",
        "ENABLE_LIVE_TRADING",
        "ORDERS__ENABLE_LIVE",
        "PAPER__ENABLED",
        "PAPER_MODE",
        "SHADOW_MODE",
    ):
        monkeypatch.setenv(flag, "false")

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    class Hub:
        def get_active_futures_symbol(self):
            return future

    class Indicators:
        def get_completed_regime_inputs(self, symbol, *, now):
            stamp = now.replace(second=0, microsecond=0) - timedelta(minutes=1)
            result = {
                "completed_bar_timestamp": stamp.timestamp(),
                "verified_completed_bars": 60.0,
                "price": 25000.0,
                "close": 25000.0,
                "price_series": [25000.0, 25000.0],
                "adx": 20.0,
                "atr": 40.0 if case == "spot_event" else 8.0,
                "ema_fast": 25000.0,
                "ema_slow": 25000.0,
            }
            if case.startswith("opening_"):
                result["verified_completed_bars"] = (
                    24.0 if case == "opening_24" else 25.0
                )
                result.pop("adx")
            if symbol != future:
                if case in {"spot_trend_future_range", "spot_trend_future_missing"}:
                    result["adx"] = 32.0
                elif case.startswith("spot_soft"):
                    # 15 Dec 11:29 IST spot move. Below the volatility threshold.
                    result["adx"] = 22.49946
                    result["price_series"] = [25000.0 / 1.001665, 25000.0]
                elif case == "spot_real_spike":
                    result["price_series"] = [24880.0, 25000.0]
                elif case == "spot_range_future_trend":
                    result["adx"] = 10.0
            if symbol == future:
                sign = (
                    -1
                    if case.startswith("trend_down") or case == "spot_soft_down"
                    else 1
                )
                result.update(
                    price=25000.0 + 30 * sign,
                    adx=10.0 if case == "quiet_volume" else 20.0,
                    price_series=[25000.0, 25000.0 + 30 * sign],
                    ema_fast=25000.0 + 20 * sign,
                    ema_slow=25000.0 + 10 * sign,
                    volume_spike_ratio=(
                        0.5
                        if case
                        in {
                            "quiet_volume",
                            "live_trend_low_volume",
                            "trend_down_low_volume",
                            "low_volume_unconfirmed_structure",
                            "low_volume_range",
                            "live_quiet_range",
                            "live_quiet_range_zero_volume",
                            "live_quiet_range_low_activity",
                            "spot_soft_live_quiet_range",
                        }
                        else 1.0
                    ),
                    local_30bar_directional_efficiency=0.4,
                    local_30bar_displacement_atr=3.0 * sign,
                    local_30bar_center_crossings=1.0,
                    regime_vwap=25000.0 + 10 * sign,
                    regime_vwap_slope_atr=0.4 * sign,
                )
                if case.startswith("future_soft"):
                    result["price_series"] = [24980.0, 25030.0]
                if case == "future_real_spike":
                    result["price_series"] = [24910.0, 25030.0]
                if case == "spot_soft_future_hazard":
                    result.update(atr=24.0, adx=48.0)
                if case == "spot_soft_misaligned":
                    result["completed_bar_timestamp"] -= 60
                if case == "spot_soft_missing":
                    result.pop("atr")
                if case == "spot_soft_future_event":
                    result["atr"] = 40.0
                if case == "spot_soft_future_quiet":
                    result.update(adx=10.0, volume_spike_ratio=0.5)
                if case.endswith("soft_no_structure"):
                    result["local_30bar_directional_efficiency"] = 0.235
                    result["local_30bar_displacement_atr"] = 3.782
                if case.startswith("opening_"):
                    result.pop("adx")
                    for feature in (
                        "directional_efficiency",
                        "displacement_atr",
                        "center_crossings",
                    ):
                        result[f"local_25bar_{feature}"] = result.pop(
                            f"local_30bar_{feature}"
                        )
                if case.startswith("live_adaptive"):
                    result["local_30bar_directional_efficiency"] = (
                        0.29 if case.endswith("_weak") else 0.32
                    )
                    result["local_30bar_displacement_atr"] = (
                        2.9 if case.endswith("_short") else 3.0
                    )
                if case.endswith("pullback_crossings"):
                    result["local_30bar_center_crossings"] = 5.0
                if case == "trend_shallow_positive_slope":
                    result["regime_vwap_slope_atr"] = 0.01
                if case == "low_volume_unconfirmed_structure":
                    result.update(
                        local_30bar_directional_efficiency=0.15,
                        local_30bar_displacement_atr=0.5,
                    )
                if case in {
                    "range",
                    "spot_trend_future_range",
                    "low_volume_range",
                    "spot_soft_range",
                    "live_quiet_range",
                    "live_quiet_range_zero_volume",
                    "live_quiet_range_low_activity",
                    "spot_soft_live_quiet_range",
                }:
                    result.update(
                        local_30bar_directional_efficiency=0.15,
                        local_30bar_displacement_atr=0.5,
                        local_30bar_center_crossings=5.0,
                        regime_vwap_slope_atr=0.01,
                    )
                if case == "live_quiet_range_zero_volume":
                    result["volume_spike_ratio"] = 0.0
                if case == "live_quiet_range_low_activity":
                    result["adx"] = 10.0
                if case in {"misaligned", "spot_trend_future_missing"}:
                    result["completed_bar_timestamp"] -= 60
                if case in {"missing_vwap", "opening_25_missing_vwap"}:
                    result.pop("regime_vwap")
                if case in {"opposing_vwap", "both_opposing_vwap"}:
                    result["regime_vwap_slope_atr"] = -0.4
                if case == "both_opposing_vwap":
                    result["regime_vwap"] = 25040.0
                if case == "trend_price_below_vwap":
                    result["regime_vwap"] = 25040.0
                if case == "trend_down_price_above_vwap":
                    result["regime_vwap"] = 24960.0
                if case == "future_volatile":
                    result["atr"] = 30.0
                if case == "future_event":
                    result["atr"] = 40.0
            return result

    monkeypatch.setattr(regime_module, "datetime", FixedDatetime)
    monkeypatch.setattr(regime_module.time, "time", lambda: now.timestamp())
    manager = MarketRegimeManager(
        MarketRegimeDetector(),
        indicators=Indicators(),
        datahub=Hub(),
        regime_settings={"symbol": "NSE:NIFTY", "require_completed_evidence": True},
    )
    diagnostics = []

    def capture_diagnostic(_logger, _key, message, *args, **kwargs):
        if kwargs["extra"]["event"] == "REGIME_INPUT_VERIFICATION":
            diagnostics.append(message % args)

    monkeypatch.setattr(regime_module, "log_throttled", capture_diagnostic)
    await manager.refresh_from_indicators()
    raw = manager.get_raw_snapshot()
    assert raw is not None
    assert raw.regime == expected
    assert diagnostics
    if case in {
        "spot_soft_live",
        "spot_soft_replay",
        "spot_soft_range",
        "spot_soft_down",
        "spot_soft_no_structure",
        "future_soft",
        "future_soft_no_structure",
    }:
        # Relative label confidence is not an independently measured hazard.
        assert raw.adjustments["volatility_risk_confidence"] == 0.0
        assert raw.adjustments["futures_context_hazard"] is False
    if case in {"spot_soft_live", "future_soft", "future_soft_no_structure"}:
        from types import SimpleNamespace

        # Exercise the live context gate with the detector's actual snapshot.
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
        quote = {
            "symbol": "NSE:NIFTY",
            "ltp": raw.adjustments["completed_reference_price"],
            "timestamp_ms": now.timestamp() * 1000,
        }
        live_manager = MarketRegimeManager(
            MarketRegimeDetector(),
            datahub=SimpleNamespace(get_quote=lambda _s, **_kw: quote),
            regime_settings={"symbol": "NSE:NIFTY", "require_completed_evidence": True},
        )
        live_manager.ingest_snapshot(raw)
        decision = live_manager.evaluate_trade(
            context={"symbol": "NFO:NIFTY2691523400CE", "context_only_live": True}
        )
        assert decision.allowed, decision.reasons
        assert decision.context_only_live
        assert decision.intrabar_safety_status == "clear"
        quote["ltp"] = float(quote["ltp"]) + 40.0
        shock = live_manager.evaluate_trade(
            context={"symbol": "NFO:NIFTY2691523400CE", "context_only_live": True}
        )
        assert not shock.allowed
        assert "regime_block_intrabar_spot_shock" in shock.reasons
    if case in {"spot_real_spike", "future_real_spike", "spot_soft_future_hazard"}:
        assert raw.adjustments["volatility_risk_confidence"] > 0.0
    if case == "live":
        assert "future_completed_bars=60.0" in diagnostics[-1]
        assert "future_adx=20.0" in diagnostics[-1]
        assert "future_atr=8.0" in diagnostics[-1]
        assert "future_volume_ratio=1.0" in diagnostics[-1]
        assert "future_local_efficiency=0.4" in diagnostics[-1]
        assert "future_local_displacement_atr=3.0" in diagnostics[-1]
    elif case == "misaligned":
        assert "future_completed_bars=None" in diagnostics[-1]
        assert "future_local_efficiency=None" in diagnostics[-1]
    assert raw.adjustments["completed_reference_price"] == 25000.0
    if expected in {"trend", "range"}:
        assert raw.reason == "futures_vwap_structure"
        if "soft" in case:
            cap = MarketRegimeDetector()._build_adjustments("volatile")
            assert raw.adjustments["sizing_multiplier"] <= cap["sizing_multiplier"]
        expected_side = None
        if expected == "trend":
            expected_side = (
                "PE"
                if case.startswith("trend_down") or case == "spot_soft_down"
                else "CE"
            )
        assert raw.adjustments["futures_structure_side"] == expected_side
        assert not manager.can_trade()
        now += timedelta(seconds=1)
        await manager.refresh_from_indicators()
        assert not manager.can_trade()
        now += timedelta(minutes=1)
        await manager.refresh_from_indicators()
        assert manager.can_trade()
    else:
        assert raw.reason != "futures_vwap_structure"
        if expected != "volatile":
            assert not manager.can_trade()


def test_futures_regime_vwap_uses_completed_traded_volume(monkeypatch) -> None:
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from nifty_scalper_bot.strategies import indicators as indicator_module

    monkeypatch.setattr(indicator_module, "futures_regime_enabled", lambda: True)
    monkeypatch.setattr(indicator_module, "futures_structure_v3_enabled", lambda: False)
    start = datetime(2026, 12, 8, 9, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    rows = [
        {
            "timestamp": start + timedelta(minutes=i),
            "open": 25000.0 + i,
            "high": 25001.0 + i,
            "low": 24999.0 + i,
            "close": 25000.0 + i,
            "volume": 1000.0,
            "is_complete": True,
            "is_provisional": False,
        }
        for i in range(31)
    ]
    engine = indicator_module.IndicatorEngine()
    monkeypatch.setattr(engine, "get_history", lambda *args, **kwargs: list(rows))
    now = start + timedelta(minutes=30, seconds=1)
    future = "NFO:NIFTY26DECFUT"
    early = start + timedelta(minutes=25, seconds=1)
    monkeypatch.setattr(
        indicator_module, "futures_opening_25_replay_enabled", lambda: False
    )
    assert "regime_vwap" not in engine.get_completed_regime_inputs(future, now=early)
    monkeypatch.setattr(
        indicator_module, "futures_opening_25_replay_enabled", lambda: True
    )
    features = engine.get_completed_regime_inputs(future, now=early)
    assert features["verified_completed_bars"] == 25
    assert features["local_25bar_directional_efficiency"] == pytest.approx(1)
    assert "local_30bar_directional_efficiency" not in features
    assert "adx" not in features
    assert features["regime_vwap"] == pytest.approx(25014.5)
    assert "regime_vwap" not in engine.get_completed_regime_inputs(
        future, now=early - timedelta(minutes=1)
    )
    spot_features = engine.get_completed_regime_inputs("NSE:NIFTY", now=early)
    assert "local_25bar_directional_efficiency" not in spot_features
    features = engine.get_completed_regime_inputs(future, now=now)
    assert "local_25bar_directional_efficiency" not in features
    assert "local_30bar_directional_efficiency" in features
    assert features["verified_completed_bars"] == 30
    assert features["regime_vwap"] == pytest.approx(25019.5)
    assert features["regime_vwap_slope_atr"] == pytest.approx(2.5)
    assert "regime_vwap" not in engine.get_completed_regime_inputs("NSE:NIFTY", now=now)
    rows[15]["volume"] = 0.0
    assert "regime_vwap" not in engine.get_completed_regime_inputs(future, now=now)


def test_futures_structure_window_ignores_provisional_and_in_progress_bars(
    monkeypatch,
) -> None:
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from nifty_scalper_bot.strategies import indicators as indicator_module
    from nifty_scalper_bot.utils.indicators import price_path_metrics

    monkeypatch.setattr(indicator_module, "futures_regime_enabled", lambda: True)
    monkeypatch.setattr(indicator_module, "futures_structure_v3_enabled", lambda: True)
    start = datetime(2026, 12, 21, 9, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    completed = []
    for i in range(30):
        close = 25640.0 + (8.0 if i % 2 else -8.0)
        completed.append(
            {
                "timestamp": start + timedelta(minutes=i),
                "open": close,
                "high": close + 2.0,
                "low": close - 2.0,
                "close": close,
                "volume": 1000.0,
                "is_complete": True,
                "is_provisional": False,
            }
        )
    provisional = {
        "timestamp": start + timedelta(minutes=30),
        "open": 25880.0,
        "high": 25900.0,
        "low": 25870.0,
        "close": 25890.0,
        "volume": 4000.0,
        "is_complete": False,
        "is_provisional": True,
    }
    engine = indicator_module.IndicatorEngine()
    monkeypatch.setattr(
        engine, "get_history", lambda *args, **kwargs: [*completed, provisional]
    )
    now = start + timedelta(minutes=30, seconds=30)
    features = engine.get_completed_regime_inputs("NFO:NIFTY26DECFUT", now=now)
    closes = [row["close"] for row in completed]
    move, _, efficiency = price_path_metrics(closes)
    atr = features["atr"]
    assert features["verified_completed_bars"] == 30
    assert features["completed_bar_timestamp"] == completed[-1]["timestamp"].timestamp()
    assert features["price"] == completed[-1]["close"]
    assert features["local_30bar_displacement_atr"] == pytest.approx(move / atr)
    assert features["local_30bar_directional_efficiency"] == pytest.approx(efficiency)
    leaked = engine.get_completed_regime_inputs(
        "NFO:NIFTY26DECFUT",
        now=start + timedelta(minutes=29, seconds=30),
    )
    assert leaked["verified_completed_bars"] == 29
    assert "local_30bar_directional_efficiency" not in leaked
