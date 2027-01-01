"""Tests for CE/PE parity and bounded distance and slope rejection sampling."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from nifty_scalper_bot.core.research_observability import (
    observe_completed_selected_pair,
    record_strategy_rejection_sample,
    sample_selected_option_parity,
)

CE = "NFO:NIFTY26N0323700CE"
PE = "NFO:NIFTY26N0323700PE"
STAMP = datetime(2026, 11, 3, 8, 0, tzinfo=timezone.utc)


def _bar(volume: int, timestamp: datetime = STAMP) -> dict:
    return {
        "timestamp": timestamp,
        "open": 10.0,
        "high": 11.0,
        "low": 9.0,
        "close": 10.5,
        "volume": volume,
        "is_complete": True,
    }


def _owner(
    indicator: dict[str, list[dict]],
    canonical: dict[str, list[dict]],
):
    hub = SimpleNamespace(
        get_selected_option_symbols=lambda: (CE, PE),
        get_ohlc_bars=lambda symbol, limit: canonical.get(symbol, [])[-limit:],
    )
    engine = SimpleNamespace(
        get_history=lambda symbol, count, field: indicator.get(symbol, [])[-count:]
    )
    return SimpleNamespace(
        _data_hub=hub,
        _indicator_engine=engine,
        _signal_observability_lock=threading.RLock(),
    )


def test_parity_samples_both_options_once_per_minute(caplog) -> None:
    owner = _owner(
        {CE: [_bar(6_989_060)], PE: [_bar(7_854_730)]},
        {CE: [_bar(6_989_060)], PE: [_bar(7_854_730)]},
    )
    at = STAMP + timedelta(minutes=1, seconds=8)
    with caplog.at_level(logging.INFO):
        result = sample_selected_option_parity(owner, at=at)
        assert sample_selected_option_parity(owner, at=at) == []
    assert len(result) == 2
    assert all(item["status"] == "same_minute_volume_match" for item in result)
    assert {item["symbol"] for item in result} == {CE, PE}
    assert caplog.text.count("OPTION_COMPLETED_VOLUME_PARITY") == 2


def test_parity_does_not_call_zero_or_different_minute_verified() -> None:
    owner = _owner(
        {CE: [_bar(0)], PE: [_bar(400)]},
        {
            CE: [_bar(0)],
            PE: [_bar(400, STAMP + timedelta(minutes=1))],
        },
    )
    status = {
        record["symbol"]: record["status"]
        for record in sample_selected_option_parity(
            owner, at=STAMP + timedelta(minutes=1)
        )
    }
    assert status[CE] == "zero_volume_match_unverified"
    assert status[PE] == "different_completed_minutes"


def test_parity_selects_matching_canonical_minute_not_latest_tail() -> None:
    owner = _owner(
        {CE: [_bar(7_854_730)], PE: [_bar(1_234_560)]},
        {
            CE: [_bar(7_854_730), _bar(1, STAMP + timedelta(minutes=1))],
            PE: [_bar(1_234_560)],
        },
    )
    observed = sample_selected_option_parity(owner, at=STAMP + timedelta(minutes=1))
    assert all(row["status"] == "same_minute_volume_match" for row in observed)


def test_parity_uses_latest_common_minute_and_exposes_flush_lag() -> None:
    owner = _owner(
        {
            CE: [_bar(150), _bar(250, STAMP + timedelta(minutes=1))],
            PE: [_bar(300), _bar(400, STAMP + timedelta(minutes=1))],
        },
        {CE: [_bar(150)], PE: [_bar(300)]},
    )
    observed = sample_selected_option_parity(owner, at=STAMP + timedelta(minutes=2))
    assert len(observed) == 2
    assert all(row["status"] == "same_minute_volume_match" for row in observed)
    assert all(row["compared_common_minute"] == STAMP.isoformat() for row in observed)
    assert all(row["comparison_used_older_common_minute"] for row in observed)
    assert all(row["latest_sources_aligned"] is False for row in observed)
    assert all(row["volume_difference"] == 0 for row in observed)


def test_parity_does_not_hide_genuine_older_same_minute_divergence() -> None:
    owner = _owner(
        {CE: [_bar(150), _bar(250, STAMP + timedelta(minutes=1))]},
        {CE: [_bar(175)]},
    )
    observed = sample_selected_option_parity(owner, at=STAMP + timedelta(minutes=2))
    ce = next(row for row in observed if row["symbol"] == CE)
    assert ce["status"] == "same_minute_volume_mismatch"
    assert ce["volume_difference"] == -25
    assert ce["comparison_used_older_common_minute"]
    assert ce["latest_sources_aligned"] is False


def test_rejections_are_exact_contract_minute_samples_not_fake_setups(caplog) -> None:
    owner = _owner({}, {})
    at = STAMP + timedelta(minutes=2, seconds=4)
    with caplog.at_level(logging.INFO):
        a = record_strategy_rejection_sample(
            owner,
            strategy="SMC",
            symbol=CE,
            reason="underlying_no_liquidity_sweep",
            indicators={"latest_bar_ts": STAMP},
            at=at,
        )
        b = record_strategy_rejection_sample(
            owner,
            strategy="SMC",
            symbol=CE,
            reason="smc_underlying_side_mismatch",
            indicators={},
            at=at,
        )
        c = record_strategy_rejection_sample(
            owner,
            strategy="VWAPPro",
            symbol=PE,
            reason="distance_outside_band",
            indicators={},
            at=at,
        )
        for expected in (True, False):
            sample = record_strategy_rejection_sample(
                owner,
                strategy="RangeVWAPReclaim",
                symbol=PE,
                reason="reclaim_volume_weak",
                indicators={},
                at=at,
            )
            assert (sample is not None) is expected
    assert a is not None and b is None and c is not None
    assert "setup_id" not in a
    assert "context_fresh" not in a["context"]
    assert "direction_transition" not in a["context"]
    assert "underlying_direction_state" not in a["context"]
    assert "regime_transition_pending" not in a["context"]
    assert a["decision_at"] == at.isoformat()
    assert caplog.text.count("RESEARCH_STRATEGY_REJECTION") == 3
    assert (
        record_strategy_rejection_sample(
            owner,
            strategy="SMC",
            symbol=CE,
            reason="underlying_no_liquidity_sweep",
            indicators={},
            at=at + timedelta(minutes=1),
        )
        is not None
    )


def test_rejection_stores_trend_evidence_without_depth_or_secrets(caplog) -> None:
    owner = _owner({}, {})
    with caplog.at_level(logging.INFO):
        row = record_strategy_rejection_sample(
            owner,
            strategy="VWAPPro",
            symbol=CE,
            reason="distance_outside_band",
            indicators={
                "ltp": 28.35,
                "vwap": 20.39,
                "atr": float("nan"),
                "bid": 28.25,
                "ask": 28.35,
                "selected_ce": CE,
                "quote_update_version": 1177,
                "underlying_direction_state": "CONFIRMED_BULL",
                "direction_transition": False,
                "context_fresh": True,
                "regime_transition_pending": False,
                "depth": {"full_book": "never_archive_in_journal"},
                "api_secret": "NOT_FOR_RESEARCH",
            },
            at=STAMP,
        )
    assert row is not None
    assert row["context"]["ltp"] == 28.35
    assert row["context"]["vwap"] == 20.39
    assert row["context"]["selected_ce"] == CE
    assert row["context"]["underlying_direction_state"] == "CONFIRMED_BULL"
    assert row["context"]["direction_transition"] is False
    assert row["context"]["context_fresh"] is True
    assert row["context"]["regime_transition_pending"] is False
    assert "atr" not in row["context"]
    assert "depth" not in row["context"]
    assert "api_secret" not in row["context"]
    assert "NOT_FOR_RESEARCH" not in caplog.text
    assert "never_archive_in_journal" not in caplog.text


def test_rejection_keeps_exact_direction_source_proof_not_runner_copy(caplog) -> None:
    owner = _owner({}, {})
    with caplog.at_level(logging.INFO):
        row = record_strategy_rejection_sample(
            owner,
            strategy="VWAPPro",
            symbol=PE,
            reason="strategy_regime_ineligible",
            indicators={
                "spot_context": {"ltp": 999.0},
                "_research_direction_sources": {
                    "spot_context": {
                        "snapshot": {
                            "symbol": "NSE:NIFTY",
                            "context_snapshot_version": 331,
                            "ltp": 25373.25,
                            "close": 25373.25,
                            "ema_fast": 25394.81,
                            "ema_slow": 25393.68,
                            "ema_50": 25378.58,
                            "current_structure": "CE",
                            "direction_context_reasons": [
                                "close_below_ema50",
                                "ema_fast_above_slow",
                                "direction_family_conflict",
                                "NEVER_ARCHIVE_ARBITRARY_REASON",
                                {"secret": "NEVER_ARCHIVE_REASON_OBJECT"},
                            ],
                            "atr": 12.45,
                            "api_secret": "NEVER_ARCHIVE_DIRECTION_SECRET",
                        },
                        "fresh": True,
                        "age_seconds": 0.65,
                        "observation_bias": None,
                    },
                    "futures_context": {
                        "snapshot": {
                            "symbol": "NFO:NIFTY26DECFUT",
                            "context_snapshot_version": 332,
                            "ltp": 25395.0,
                            "close": 25383.1,
                            "vwap": 25381.11,
                            "session_bias": "CE",
                            "ema_fast": float("nan"),
                            "depth": {"secret": "NEVER_ARCHIVE_FULL_BOOK"},
                        },
                        "fresh": True,
                        "age_seconds": 0.75,
                        "observation_bias": "CE",
                    },
                },
            },
            at=STAMP,
        )
    assert row is not None
    proof = row["direction_sources"]
    assert proof["spot_context"]["ltp"] == 25373.25
    assert proof["spot_context"]["fresh"] is True
    assert proof["spot_context"]["observation_bias"] is None
    assert proof["spot_context"]["direction_context_reasons"] == [
        "close_below_ema50",
        "ema_fast_above_slow",
        "direction_family_conflict",
    ]
    assert "direction_context_reasons" not in proof["futures_context"]
    assert proof["futures_context"]["observation_bias"] == "CE"
    assert proof["futures_context"]["context_snapshot_version"] == 332
    assert proof["futures_context"]["age_seconds"] == 0.75
    assert "ema_fast" not in proof["futures_context"]
    assert "api_secret" not in proof["spot_context"]
    assert "depth" not in proof["futures_context"]
    assert "NEVER_ARCHIVE_" not in caplog.text


def test_passive_parity_waits_for_both_canonical_closes_without_strategy_vote() -> None:
    next_minute = STAMP + timedelta(minutes=1)
    indicator = {
        CE: [_bar(200, next_minute)],
        PE: [_bar(250, next_minute)],
    }
    canonical = {
        CE: [_bar(200, next_minute)],
        PE: [_bar(240)],
    }
    owner = _owner(indicator, canonical)
    mdm = SimpleNamespace(
        get_latest_closed_bar=lambda symbol: (
            canonical[symbol][-1] if canonical.get(symbol) else None
        )
    )
    assert (
        observe_completed_selected_pair(
            owner, {"symbol": CE, "timestamp": next_minute}, mdm
        )
        == []
    )
    canonical[PE].append(_bar(250, next_minute))
    observed = observe_completed_selected_pair(
        owner, {"symbol": PE, "timestamp": next_minute}, mdm
    )
    assert len(observed) == 2
    assert {item["status"] for item in observed} == {"same_minute_volume_match"}
    assert (
        observe_completed_selected_pair(
            owner, {"symbol": PE, "timestamp": next_minute}, mdm
        )
        == []
    )


def test_rejection_retains_independent_futures_bar_volume() -> None:
    owner = _owner({}, {})
    sample = record_strategy_rejection_sample(
        owner,
        strategy="VWAPPro",
        symbol=CE,
        reason="distance_outside_band",
        indicators={
            "regime": "trend",
            "regime_stable": "trend",
            "regime_raw": "range",
            "regime_gate_allowed": True,
            "regime_evidence_status": "transition_pending",
            "regime_shadow_transition_v2": "TREND",
            "regime_shadow_bar_timestamp": STAMP.timestamp() - 60,
            "futures_volume_ratio": 0.0,
            "futures_completed_bar_volume_ratio": 1.25,
            "futures_completed_bar_volume_ready": True,
            "futures_completed_bar_volume_symbol": "NFO:NIFTY26NOVFUT",
            "futures_completed_bar_volume_provenance": {
                "raw_depth": "must_not_enter_bounded_sample"
            },
        },
        at=STAMP,
    )
    assert sample is not None
    context = sample["context"]
    assert context["regime"] == "trend"
    assert context["regime_stable"] == "trend"
    assert context["regime_raw"] == "range"
    assert context["regime_gate_allowed"] is True
    assert context["regime_evidence_status"] == "transition_pending"
    assert context["regime_shadow_transition_v2"] == "TREND"
    assert context["regime_shadow_bar_timestamp"] == STAMP.timestamp() - 60
    assert context["futures_volume_ratio"] == 0.0
    assert context["futures_completed_bar_volume_ratio"] == 1.25
    assert context["futures_completed_bar_volume_ready"] is True
    assert context["futures_completed_bar_volume_symbol"] == "NFO:NIFTY26NOVFUT"
    assert "futures_completed_bar_volume_provenance" not in context
    assert (
        record_strategy_rejection_sample(
            owner,
            strategy="VWAPPro",
            symbol=CE,
            reason="distance_outside_band",
            indicators={},
            at=STAMP,
        )
        is None
    )


@pytest.mark.parametrize(
    "reason", ["distance_outside_band", "futures_slope_not_aligned"]
)
def test_vwap_rebreak_evidence_uses_only_causal_completed_history(reason) -> None:
    anchor = STAMP + timedelta(minutes=6)
    rows = [_bar(100, STAMP + timedelta(minutes=i)) for i in range(6)]
    rows.append(_bar(200, anchor))
    owner = _owner({PE: rows}, {})
    owner._indicator_engine.get_session_vwap_at = lambda symbol, ts: (
        9.5 if (symbol, ts) == (PE, anchor - timedelta(minutes=1)) else None
    )
    context = {
        "latest_bar_ts": anchor,
        "regime": "trend",
        "regime_gate_allowed": True,
        "context_fresh": True,
        "underlying_direction_bias": "PE",
        "tradable_quote": True,
        "quote_depth_valid": True,
    }
    at = anchor + timedelta(minutes=1)
    sample = record_strategy_rejection_sample(
        owner,
        strategy="VWAPPro",
        symbol=PE,
        reason=reason,
        indicators=context,
        at=at,
    )
    assert sample is not None
    assert sample["reason"] == reason
    assert sample["context"]["tradable_quote"] is True
    assert sample["vwap_rebreak_evidence"] == {
        "status": "observed",
        "prior_ts": (anchor - timedelta(minutes=1)).isoformat(),
        "prior_ohlcv": [10.0, 11.0, 9.0, 10.5, 100.0],
        "signal_ohlcv": [10.0, 11.0, 9.0, 10.5, 200.0],
        "baseline_count": 6,
        "completed_rvol": 2.0,
        "prior_session_vwap": 9.5,
    }
    assert (
        record_strategy_rejection_sample(
            owner,
            strategy="VWAPPro",
            symbol=PE,
            reason=reason,
            indicators=context,
            at=at,
        )
        is None
    )


def test_vwap_rebreak_evidence_never_uses_future_or_synthetic_rows() -> None:
    anchor = STAMP + timedelta(minutes=6)
    context = {
        "latest_bar_ts": anchor,
        "regime": "trend",
        "regime_gate_allowed": True,
        "context_fresh": True,
        "underlying_direction_bias": "PE",
    }
    at = anchor + timedelta(minutes=2)
    for extra, status in (
        (_bar(100, anchor + timedelta(minutes=1)), "history_timestamp_invalid"),
        (dict(_bar(100, anchor), synthetic=True), "history_unconfirmed"),
        (_bar(100, anchor), "history_timestamp_invalid"),
    ):
        owner = _owner(
            {PE: [_bar(100, anchor - timedelta(minutes=1)), _bar(100, anchor), extra]},
            {},
        )
        sample = record_strategy_rejection_sample(
            owner,
            strategy="VWAPPro",
            symbol=PE,
            reason="distance_outside_band",
            indicators=context,
            at=at,
        )
        assert sample is not None
        assert sample["vwap_rebreak_evidence"] == {"status": status}


def test_vwap_rebreak_evidence_omits_rvol_when_baseline_is_short() -> None:
    anchor = STAMP + timedelta(minutes=1)
    owner = _owner({PE: [_bar(100, STAMP), _bar(200, anchor)]}, {})
    sample = record_strategy_rejection_sample(
        owner,
        strategy="VWAPPro",
        symbol=PE,
        reason="distance_outside_band",
        indicators={
            "latest_bar_ts": anchor,
            "regime": "trend",
            "regime_gate_allowed": True,
            "context_fresh": True,
            "underlying_direction_bias": "PE",
        },
        at=anchor + timedelta(minutes=1),
    )
    assert sample is not None
    evidence = sample["vwap_rebreak_evidence"]
    assert evidence["baseline_count"] == 1
    assert "completed_rvol" not in evidence


def _early_watch_fixture(side="CE"):
    symbol = CE if side == "CE" else PE
    bar = STAMP + timedelta(minutes=6)
    at = bar + timedelta(minutes=1, seconds=1)
    rows = [_bar(100, STAMP + timedelta(minutes=i)) for i in range(7)]
    rows[-2].update(open=11.0, high=11.2, low=9.5, close=10.0)
    rows[-1].update(open=10.0, high=12.5, low=9.8, close=12.2, volume=150)
    owner = _owner({symbol: rows}, {})
    context = {
        "selected_ce": CE,
        "selected_pe": PE,
        "regime_gate_allowed": False,
        "regime_transition_pending": True,
        "regime_research_proof": {
            "source": "atomic_gate_decision",
            "raw_regime": "trend",
            "stable_regime": "range",
            "raw_completed_bar_timestamp": bar.timestamp(),
            "raw_updated_at": at.timestamp() - 0.8,
            "gate_decided_at": at.timestamp() - 0.1,
            "volatility_risk_confidence": 0.0,
            "futures_structure_side": None,
        },
        "watch_direction_reason": "spot_futures_agree",
        "watch_direction": side,
        "watch_direction_confidence": 0.85,
        "watch_direction_age_seconds": 1.0,
        "quote_source": "runner_context",
        "tradable_quote": True,
        "quote_depth_valid": True,
        "bid": 11.8,
        "ask": 12.0,
        "bid_qty": 130,
        "ask_qty": 130,
        "lot_size": 65,
        "data_age_seconds": 0.2,
    }
    return owner, symbol, at, rows, context


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_early_trend_qualifies_local_setup_without_strategy_or_order_permission(
    side, monkeypatch, caplog
):
    from nifty_scalper_bot.core import research_observability as research

    monkeypatch.setattr(research, "canonical_max_spread_pct", lambda: 3.0)
    owner, symbol, at, _, context = _early_watch_fixture(side)
    with caplog.at_level(logging.INFO):
        record = research.record_early_trend_setup_watch(
            owner,
            symbol=symbol,
            context=context,
            gate_reasons=("regime_transition_unconfirmed", "ctx_symbol"),
            at=at,
        )
        assert (
            research.record_early_trend_setup_watch(
                owner,
                symbol=symbol,
                context=context,
                gate_reasons=("regime_transition_unconfirmed",),
                at=at,
            )
            is None
        )
    assert record["status"] == "qualified_local_entry_watch"
    assert record["scope"] == "non_executable_watch"
    assert record["risk_approved"] is False
    assert record["candidate"]["local_breakout"] == 11.2
    assert record["candidate"]["local_invalidation"] == 9.5
    assert record["candidate"]["completed_rvol"] == 1.5
    assert caplog.text.count("EARLY_TREND_SETUP_WATCH") == 1


@pytest.mark.parametrize(
    "patch,status",
    [
        ({"watch_direction": "PE"}, "independent_direction_unconfirmed"),
        ({"watch_direction_age_seconds": 2.1}, "independent_direction_unconfirmed"),
        (
            {"watch_direction_reason": "single_fresh_underlying_source"},
            "independent_direction_unconfirmed",
        ),
        ({"ask": 13.0, "bid": 12.8}, "local_breakout_lost_or_ask_chasing"),
        ({"bid": 11.1, "ask": 11.2}, "local_breakout_lost_or_ask_chasing"),
        ({"ask_qty": 64}, "full_lot_executable_book_unconfirmed"),
        ({"data_age_seconds": True}, "full_lot_executable_book_unconfirmed"),
    ],
)
def test_early_trend_watch_rejects_unqualified_direction_and_quote(
    patch, status, monkeypatch
):
    from nifty_scalper_bot.core import research_observability as research

    monkeypatch.setattr(research, "canonical_max_spread_pct", lambda: 3.0)
    owner, symbol, at, _, context = _early_watch_fixture()
    record = research.record_early_trend_setup_watch(
        owner,
        symbol=symbol,
        context={**context, **patch},
        gate_reasons=("regime_transition_unconfirmed",),
        at=at,
    )
    assert record["status"] == status
    assert record["risk_approved"] is False
    assert record["candidate"] == {}


@pytest.mark.parametrize("reserve", [None, True, "0", float("nan"), 0.01])
def test_early_trend_watch_does_not_infer_zero_hazard(reserve):
    from nifty_scalper_bot.core import research_observability as research

    owner, symbol, at, _, context = _early_watch_fixture()
    context["regime_research_proof"]["volatility_risk_confidence"] = reserve
    record = research.record_early_trend_setup_watch(
        owner,
        symbol=symbol,
        context=context,
        gate_reasons=("regime_transition_unconfirmed",),
        at=at,
    )
    assert record["status"] == "completed_hazard_unavailable_or_nonzero"
    assert record["candidate"] == {}


@pytest.mark.parametrize("change", ["forming", "gap", "no_rebreak", "low_rvol"])
def test_early_trend_watch_requires_contiguous_own_traded_bars(change, monkeypatch):
    from nifty_scalper_bot.core import research_observability as research

    monkeypatch.setattr(research, "canonical_max_spread_pct", lambda: 3.0)
    owner, symbol, at, rows, context = _early_watch_fixture()
    if change == "forming":
        rows[-1]["is_complete"] = False
    elif change == "gap":
        del rows[-3]
    elif change == "no_rebreak":
        rows[-1]["close"] = 11.1
    else:
        rows[-1]["volume"] = 50
    record = research.record_early_trend_setup_watch(
        owner,
        symbol=symbol,
        context=context,
        gate_reasons=("regime_transition_unconfirmed",),
        at=at,
    )
    assert record["status"] != "qualified_local_entry_watch"
    assert record["candidate"] == {}


def test_early_trend_watch_never_interprets_other_blockers_as_transition():
    from nifty_scalper_bot.core import research_observability as research

    owner, symbol, at, _, context = _early_watch_fixture()
    assert (
        research.record_early_trend_setup_watch(
            owner,
            symbol=symbol,
            context=context,
            gate_reasons=(
                "regime_transition_unconfirmed",
                "regime_volume_alignment_pending",
            ),
            at=at,
        )
        is None
    )
    assert (
        research.record_early_trend_setup_watch(
            owner,
            symbol=symbol,
            context=context,
            gate_reasons=("regime_transition_unconfirmed",),
            at=at + timedelta(minutes=1),
        )
        is None
    )


def test_efficiency_only_unknown_has_independent_non_order_watch(monkeypatch):
    from nifty_scalper_bot.core import research_observability as research

    monkeypatch.setattr(research, "canonical_max_spread_pct", lambda: 3.0)
    owner, symbol, at, _, context = _early_watch_fixture()
    context["regime_transition_pending"] = False
    context["regime_research_proof"].update(
        raw_regime="unknown", stable_regime="unknown"
    )
    context.update(
        watch_unknown_status="futures_efficiency_only",
        watch_unknown_confirmed=True,
        watch_unknown_side="CE",
    )
    record = research.record_early_trend_setup_watch(
        owner,
        symbol=symbol,
        context=context,
        gate_reasons=("regime_unknown", "confidence_below_floor"),
        at=at,
    )
    assert record["watch_kind"] == "efficiency_only_unknown"
    assert record["status"] == "qualified_local_entry_watch"
    assert record["risk_approved"] is False
    owner, symbol, at, _, context = _early_watch_fixture()
    context["regime_research_proof"].update(
        raw_regime="unknown", stable_regime="unknown"
    )
    context.update(
        watch_unknown_status="structure_ambiguous", watch_unknown_confirmed=False
    )
    assert (
        research.record_early_trend_setup_watch(
            owner,
            symbol=symbol,
            context=context,
            gate_reasons=("regime_unknown",),
            at=at,
        )
        is None
    )


def test_unconfirmed_efficiency_only_is_separate_non_order_cohort(monkeypatch):
    from nifty_scalper_bot.core import research_observability as research

    monkeypatch.setattr(research, "canonical_max_spread_pct", lambda: 3.0)
    owner, symbol, at, _, context = _early_watch_fixture()
    context["regime_research_proof"].update(
        raw_regime="unknown", stable_regime="unknown"
    )
    context.update(
        watch_unknown_status="futures_efficiency_only",
        watch_unknown_confirmed=False,
        watch_unknown_side="CE",
    )
    reasons = ("regime_unknown",)
    first = research.record_early_trend_setup_watch(
        owner, symbol=symbol, context=context, gate_reasons=reasons, at=at
    )
    assert first is not None
    assert first["watch_kind"] == "unconfirmed_efficiency_only_unknown"
    assert first["status"] == "qualified_local_entry_watch"
    assert first["risk_approved"] is False
    assert first["scoped_strategy_evaluation_allowed"] is False
    assert (
        research.record_early_trend_setup_watch(
            owner, symbol=symbol, context=context, gate_reasons=reasons, at=at
        )
        is None
    )
    # A separate confirmed observation must not be consumed by the provisional cohort.
    context["watch_unknown_confirmed"] = True
    confirmed = research.record_early_trend_setup_watch(
        owner, symbol=symbol, context=context, gate_reasons=reasons, at=at
    )
    assert confirmed is not None
    assert confirmed["watch_kind"] == "efficiency_only_unknown"


@pytest.mark.parametrize(
    "reasons,allowed",
    [
        (("regime_guarded_vwap_retest_only",), True),
        (("regime_unknown", "intrabar_shock"), False),
    ],
)
def test_unconfirmed_efficiency_watch_never_claims_scoped_permission(
    monkeypatch, reasons, allowed
):
    from nifty_scalper_bot.core import research_observability as research

    monkeypatch.setattr(research, "canonical_max_spread_pct", lambda: 3.0)
    owner, symbol, at, _, context = _early_watch_fixture()
    context["regime_research_proof"].update(
        raw_regime="unknown", stable_regime="unknown"
    )
    context.update(
        watch_unknown_status="futures_efficiency_only",
        watch_unknown_confirmed=False,
        watch_unknown_side="CE",
        regime_gate_allowed=allowed,
    )
    assert (
        research.record_early_trend_setup_watch(
            owner, symbol=symbol, context=context, gate_reasons=reasons, at=at
        )
        is None
    )


def test_early_watch_recovers_after_first_unready_sample(monkeypatch):
    from nifty_scalper_bot.core import research_observability as research

    monkeypatch.setattr(research, "canonical_max_spread_pct", lambda: 3.0)
    owner, symbol, at, _, context = _early_watch_fixture()
    reasons = ("regime_transition_unconfirmed",)
    first = research.record_early_trend_setup_watch(
        owner,
        symbol=symbol,
        context={**context, "watch_direction_reason": "single_fresh_underlying_source"},
        gate_reasons=reasons,
        at=at,
    )
    assert first["status"] == "independent_direction_unconfirmed"
    later = at + timedelta(seconds=5)
    context["regime_research_proof"]["gate_decided_at"] = later.timestamp() - 0.1
    recovered = research.record_early_trend_setup_watch(
        owner,
        symbol=symbol,
        context=context,
        gate_reasons=reasons,
        at=later,
    )
    assert recovered["status"] == "qualified_local_entry_watch"
    assert recovered["risk_approved"] is False
    assert (
        research.record_early_trend_setup_watch(
            owner, symbol=symbol, context=context, gate_reasons=reasons, at=later
        )
        is None
    )


@pytest.mark.parametrize(
    "patch,status",
    [
        ({}, "qualified_local_horizon_entry_watch"),
        ({"watch_local_direction": "PE"}, "independent_direction_unconfirmed"),
        ({"_research_direction_sources": {}}, "independent_direction_unconfirmed"),
        (
            {"watch_local_direction_age_seconds": 2.1},
            "independent_direction_unconfirmed",
        ),
        (
            {"watch_direction_reason": "fresh_spot_futures_disagreement"},
            "independent_direction_unconfirmed",
        ),
        ({"ask": 13.0, "bid": 12.8}, "local_breakout_lost_or_ask_chasing"),
    ],
)
def test_local_horizon_watch_does_not_authorize_trading(patch, status, monkeypatch):
    from nifty_scalper_bot.core import research_observability as research

    monkeypatch.setattr(research, "canonical_max_spread_pct", lambda: 3.0)
    owner, symbol, at, _, context = _early_watch_fixture()
    context.update(
        watch_direction_reason="single_fresh_underlying_source",
        watch_direction="CE",
        watch_local_direction="CE",
        watch_local_direction_age_seconds=1.0,
        _research_direction_sources={
            "spot_context": {
                "snapshot": {
                    "symbol": "NSE:NIFTY",
                    "last_tick_ts_ms": (at.timestamp() - 0.5) * 1000,
                    "context_snapshot_version": 10,
                    "direction_bias": "CE",
                    "underlying_direction_confidence": 0.85,
                    "direction_context_reasons": [
                        "close_above_ema50",
                        "current_structure_ce",
                        "unknown_private",
                    ],
                },
                "fresh": True,
                "observation_bias": "CE",
                "age_seconds": 0.5,
            },
            "futures_context": {
                "snapshot": {
                    "symbol": "NFO:NIFTY26NOVFUT",
                    "last_tick_ts_ms": (at.timestamp() - 1.0) * 1000,
                    "context_snapshot_version": 11,
                    "direction_context_reasons": [
                        "close_above_ema50",
                        "current_structure_ce",
                        "close_below_vwap",
                        "price_location_conflict",
                    ],
                },
                "fresh": True,
                "observation_bias": None,
                "age_seconds": 1.0,
            },
        },
    )
    record = research.record_early_trend_setup_watch(
        owner,
        symbol=symbol,
        context={**context, **patch},
        gate_reasons=("regime_transition_unconfirmed",),
        at=at,
    )
    assert record["status"] == status
    assert record["scope"] == "non_executable_watch"
    assert record["risk_approved"] is False
    if status == "qualified_local_horizon_entry_watch":
        sources = record["direction_sources"]
        assert sources["spot_context"]["observation_bias"] == "CE"
        assert sources["spot_context"]["underlying_direction_confidence"] == 0.85
        assert sources["spot_context"]["context_snapshot_version"] == 10
        assert sources["futures_context"]["symbol"] == "NFO:NIFTY26NOVFUT"
        assert sources["futures_context"]["observation_bias"] is None
        assert sources["futures_context"]["fresh"] is True
        assert sources["futures_context"]["age_seconds"] == 1.0
        assert (
            sources["futures_context"]["last_tick_ts_ms"]
            == (at.timestamp() - 1.0) * 1000
        )
        assert (
            "price_location_conflict"
            in sources["futures_context"]["direction_context_reasons"]
        )
        assert (
            "unknown_private"
            not in sources["spot_context"]["direction_context_reasons"]
        )


def _range_breakout_watch_fixture(side="CE"):
    _, symbol, at, _, context = _early_watch_fixture(side)
    bar = datetime.fromtimestamp(
        context["regime_research_proof"]["raw_completed_bar_timestamp"], tz=timezone.utc
    )
    future = "NFO:NIFTY26NOVFUT"
    context["regime_research_proof"].update(
        raw_regime="range", stable_regime="range", raw_symbol="NSE:NIFTY"
    )
    context.update(
        regime="range",
        regime_gate_allowed=True,
        regime_transition_pending=False,
        active_futures_symbol=future,
        underlying_direction_bias=side,
        underlying_direction_state=(
            "CONFIRMED_BULL" if side == "CE" else "CONFIRMED_BEAR"
        ),
        direction_transition=False,
        direction_resolution_reason="spot_futures_agree",
        underlying_direction_confidence=0.85,
        context_age_seconds=0.5,
        quote_update_version=123,
        context_fresh=True,
        _research_direction_sources={
            role: {
                "snapshot": {
                    "symbol": contract,
                    "last_tick_ts_ms": (at.timestamp() - 0.5) * 1000,
                    "context_snapshot_version": 11,
                    "direction_bias": side,
                },
                "fresh": True,
                "observation_bias": side,
                "age_seconds": 0.5,
            }
            for role, contract in (
                ("spot_context", "NSE:NIFTY"),
                ("futures_context", future),
            )
        },
    )
    from nifty_scalper_bot.core.research_observability import project_range_watch_quote

    context["_research_range_quote"] = project_range_watch_quote(
        {
            "symbol": symbol,
            "source": "ws",
            "source_timestamp_valid": True,
            "timestamp_ms": (at.timestamp() - 0.2) * 1000,
            "instrument_token": 100,
            "quote_update_version": 123,
            "tradable_quote": True,
            "bid": 11.8,
            "ask": 12.0,
            "depth": {
                "buy": [{"price": 11.8, "quantity": 130}],
                "sell": [{"price": 12.0, "quantity": 130}],
            },
        },
        {
            "tradingsymbol": symbol.split(":")[-1],
            "name": "NIFTY",
            "instrument_type": side,
            "instrument_token": 100,
            "lot_size": 65,
        },
    )
    evidence = {
        "bar_timestamp": bar.isoformat(),
        "source": "contiguous_session_futures_1m",
        "local_range_breakout": True,
        "local_range_state": "BREAKOUT",
        "local_breakout_evidence": {
            "side": side,
            "mechanisms": ["prior_30_high" if side == "CE" else "prior_30_low"],
            "boundaries": {
                "prior_30_high" if side == "CE" else "prior_30_low": 25250.0
            },
            "current_close": 25260.0 if side == "CE" else 25240.0,
            "prior_close": 25248.0,
            "atr": 5.0,
        },
    }
    return symbol, at, context, evidence


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_range_breakout_watch_binds_direction_and_full_book_without_order_permission(
    side, monkeypatch
):
    from nifty_scalper_bot.core import research_observability as research

    monkeypatch.setattr(research, "canonical_max_spread_pct", lambda: 3.0)
    symbol, at, context, evidence = _range_breakout_watch_fixture(side)
    record = research.range_breakout_watch_record(
        symbol=symbol, context=context, structural=evidence, at=at
    )
    assert record["scope"] == "non_executable_watch"
    assert record["risk_approved"] is False
    assert record["side"] == side
    assert record["breakout_evidence"] == evidence["local_breakout_evidence"]
    assert record["direction_sources"]["futures_context"]["observation_bias"] == side
    assert record["book"]["lot_size"] == 65
    assert record["book"]["quote_update_version"] == 123


@pytest.mark.parametrize(
    "patch",
    [
        {"direction_transition": True},
        {"direction_resolution_reason": "single_fresh_underlying_source"},
        {"underlying_direction_bias": "PE"},
        {"_research_range_quote": {}},
        {"regime_gate_allowed": False},
        {"regime_transition_pending": True},
        {"_research_direction_sources": {}},
        {"selected_ce": "NFO:NIFTY26NOV25000CE"},
    ],
)
def test_range_breakout_watch_never_infers_qualification(patch, monkeypatch):
    from nifty_scalper_bot.core import research_observability as research

    monkeypatch.setattr(research, "canonical_max_spread_pct", lambda: 3.0)
    symbol, at, context, evidence = _range_breakout_watch_fixture()
    assert (
        research.range_breakout_watch_record(
            symbol=symbol, context={**context, **patch}, structural=evidence, at=at
        )
        is None
    )


@pytest.mark.parametrize("reserve", [None, True, "0", 0.1])
def test_range_breakout_watch_requires_exact_zero_hazard(reserve, monkeypatch):
    from nifty_scalper_bot.core import research_observability as research

    monkeypatch.setattr(research, "canonical_max_spread_pct", lambda: 3.0)
    symbol, at, context, evidence = _range_breakout_watch_fixture()
    context["regime_research_proof"]["volatility_risk_confidence"] = reserve
    assert (
        research.range_breakout_watch_record(
            symbol=symbol, context=context, structural=evidence, at=at
        )
        is None
    )


@pytest.mark.parametrize(
    "change",
    [
        {"source": "rest"},
        {"lot_size": 131},
        {"lot_source": None},
        {"source_timestamp_valid": False},
        {"timestamp_ms": 1},
        {"sell": {"price": 12.0, "quantity": 64}},
        {"bid": 11.7},
        {"quote_identity_token_mismatch": True},
        {"symbol": PE},
    ],
)
def test_range_breakout_watch_checks_original_book_not_mixed_fields(
    change, monkeypatch
):
    from nifty_scalper_bot.core import research_observability as research

    monkeypatch.setattr(research, "canonical_max_spread_pct", lambda: 3.0)
    symbol, at, context, evidence = _range_breakout_watch_fixture()
    context["_research_range_quote"].update(change)
    assert (
        research.range_breakout_watch_record(
            symbol=symbol, context=context, structural=evidence, at=at
        )
        is None
    )


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {
            "name": "NIFTY",
            "instrument_type": "CE",
            "lot_size": 65,
            "tradingsymbol": CE.split(":")[-1],
            "instrument_token": 999,
        },
        {
            "name": "NIFTY",
            "instrument_type": "PE",
            "lot_size": 65,
            "tradingsymbol": PE.split(":")[-1],
            "instrument_token": 123,
        },
    ],
)
def test_range_book_projection_never_inherits_lot_from_unverified_contract(metadata):
    from nifty_scalper_bot.core.research_observability import project_range_watch_quote

    quote = {"symbol": CE, "instrument_token": 123, "lot_size": 65}
    assert "lot_size" not in project_range_watch_quote(quote, metadata)


def test_regime_denial_records_evaluated_predicates_without_claiming_a_trade(caplog):
    from nifty_scalper_bot.core import research_observability as research

    owner = _owner({}, {})
    context = {
        "selected_ce": CE,
        "regime_gate_allowed": False,
        "regime_research_proof": {
            "source": "atomic_gate_decision",
            "raw_regime": "unknown",
            "futures_structure_status": "structure_ambiguous",
            "futures_trend_failures": ("efficiency",),
            "futures_range_failures": ("displacement", "center_crossings"),
            "volatility_risk_confidence": 0.0,
            "context_only_denial": True,
            "intrabar_safety_status": "clear",
            "futures_context_data_ready": True,
            "futures_context_hazard": False,
            "raw_context_bar_age_seconds": 120.4,
        },
        "bid": 99.0,
        "ask": 100.0,
        "lot_size": 65,
    }
    with caplog.at_level(logging.INFO):
        record = research.record_regime_denial_sample(
            owner,
            symbol=CE,
            context=context,
            gate_reasons=("regime_unknown", "confidence_below_floor", "ctx_secret"),
            at=STAMP,
        )
    assert record is not None
    assert record["gate_reasons"] == ["regime_unknown", "confidence_below_floor"]
    assert record["stages"] == {
        "regime_gate": "failed",
        "strategy_route": "not_evaluated",
        "native_strategy_vote": "not_evaluated",
        "risk": "not_evaluated",
        "execution": "not_evaluated",
    }
    assert record["regime_research_proof"]["context_only_denial"] is True
    assert record["regime_research_proof"]["intrabar_safety_status"] == "clear"
    assert record["regime_research_proof"]["futures_context_data_ready"] is True
    assert record["regime_research_proof"]["futures_context_hazard"] is False
    assert record["regime_research_proof"]["raw_context_bar_age_seconds"] == 120.4
    predicates = record["regime_research_proof"]["structural_predicates"]
    assert predicates["trend"]["efficiency"] == "failed"
    assert predicates["trend"]["displacement"] == "passed"
    assert predicates["range"]["center_crossings"] == "failed"
    assert "ctx_secret" not in caplog.text
    assert (
        research.record_regime_denial_sample(
            owner,
            symbol=CE,
            context=context,
            gate_reasons=("regime_unknown",),
            at=STAMP,
        )
        is None
    )
    assert (
        research.record_regime_denial_sample(
            owner,
            symbol=PE,
            context=context,
            gate_reasons=("regime_unknown",),
            at=STAMP,
        )
        is None
    )

    # Zero reserved risk on missing inputs does not imply any passed predicate.
    context["regime_research_proof"] = {
        "source": "atomic_gate_decision",
        "raw_regime": "unknown",
        "futures_structure_status": "paired_evidence_unavailable",
        "volatility_risk_confidence": 0.0,
    }
    missing = research.record_regime_denial_sample(
        owner,
        symbol=CE,
        context=context,
        gate_reasons=("regime_unknown",),
        at=STAMP + timedelta(minutes=1),
    )
    assert missing is not None
    assert (
        missing["regime_research_proof"]["futures_structure_status"]
        == "paired_evidence_unavailable"
    )
    assert all(
        value == "not_evaluated"
        for group in missing["regime_research_proof"]["structural_predicates"].values()
        for value in group.values()
    )
    assert missing["stages"]["risk"] == "not_evaluated"
    projected = research._project_regime_proof(
        {
            "source": "atomic_gate_decision",
            "futures_context_data_ready": 1,
            "futures_context_hazard": "false",
            "raw_context_bar_age_seconds": float("nan"),
        }
    )
    assert projected["futures_context_data_ready"] is None
    assert projected["futures_context_hazard"] is None
    assert projected["raw_context_bar_age_seconds"] is None


def test_rejection_retains_simultaneous_pre_route_denials_and_no_native_vote():
    owner = _owner({}, {})
    record = record_strategy_rejection_sample(
        owner,
        strategy="VWAPPro",
        symbol=CE,
        reason="strategy_regime_ineligible",
        indicators={
            "_research_stage_results": {
                "regime_route": "failed",
                "direction_route": "failed",
                "native_strategy_vote": "not_evaluated",
                "risk": "not_evaluated",
                "execution": "not_evaluated",
                "arbitrary": "passed",
            },
            "regime_research_proof": {
                "source": "atomic_gate_decision",
                "futures_structure_status": "structure_ambiguous",
                "futures_trend_failures": ("efficiency",),
                "futures_range_failures": ("invalid_predicate",),
            },
        },
        at=STAMP,
    )
    assert record is not None
    assert (
        record["stages"]["regime_route"]
        == record["stages"]["direction_route"]
        == "failed"
    )
    assert record["stages"]["native_strategy_vote"] == "not_evaluated"
    assert "arbitrary" not in record["stages"]
    assert (
        record["regime_research_proof"]["structural_predicates"]["trend"]["efficiency"]
        == "failed"
    )
    assert all(
        v == "not_evaluated"
        for v in record["regime_research_proof"]["structural_predicates"][
            "range"
        ].values()
    )


def test_valid_structural_ambiguity_can_qualify_independent_watch(monkeypatch):
    from nifty_scalper_bot.core import research_observability as research

    monkeypatch.setattr(research, "canonical_max_spread_pct", lambda: 3.0)
    owner, symbol, at, _, context = _early_watch_fixture()
    context["regime_research_proof"].update(
        raw_regime="unknown",
        raw_symbol="NSE:NIFTY",
        raw_reason="futures_structure_unconfirmed",
        structural_selection_policy="futures_led",
        futures_structure_status="structure_ambiguous",
        futures_trend_failures=("efficiency", "displacement"),
        futures_range_failures=("center_crossings",),
    )
    context["watch_unknown_status"] = "directional_structure_ambiguous"
    reasons = ("regime_unknown", "confidence_below_floor")
    assert research.structural_ambiguity_watch_eligible(context, reasons)
    record = research.record_early_trend_setup_watch(
        owner, symbol=symbol, context=context, gate_reasons=reasons, at=at
    )
    assert record is not None
    assert record["watch_kind"] == "structural_ambiguity_unknown"
    assert record["status"] == "qualified_local_entry_watch"
    assert record["risk_approved"] is False
    assert record["scoped_strategy_evaluation_allowed"] is False
    assert (
        record["regime_research_proof"]["structural_predicates"]["trend"][
            "displacement"
        ]
        == "failed"
    )
    context["regime_gate_allowed"] = True
    assert research.structural_ambiguity_watch_eligible(
        context,
        ("regime_guarded_vwap_retest_only", "regime_guarded_structural_context_retest"),
    )
    context["regime_gate_allowed"] = False
    for status in (
        "spot_reference_missing",
        "paired_evidence_unavailable",
        "structure_evidence_unavailable",
        "structure_price_hazard",
    ):
        context["regime_research_proof"]["futures_structure_status"] = status
        assert not research.structural_ambiguity_watch_eligible(context, reasons)
    context["regime_research_proof"]["futures_structure_status"] = "structure_ambiguous"
    context["regime_research_proof"]["volatility_risk_confidence"] = 0.2
    assert not research.structural_ambiguity_watch_eligible(context, reasons)
    context["regime_research_proof"]["volatility_risk_confidence"] = 0.0
    assert not research.structural_ambiguity_watch_eligible(
        context, ("regime_unknown", "regime_block_intrabar_spot_shock")
    )
    context["regime_research_proof"].pop("futures_range_failures")
    assert not research.structural_ambiguity_watch_eligible(context, reasons)


def test_tcb_rejection_preserves_only_bounded_structure_evidence() -> None:
    owner = _owner({}, {})
    record = record_strategy_rejection_sample(
        owner,
        strategy="TrendCompressionBreakout",
        symbol=CE,
        reason="trend_compression_structure_not_confirmed",
        indicators={
            "_tcb_structure_failure": {
                "predicate": "retest_wick_distance",
                "observed": 4.0,
                "limit": 2.0,
                "private_payload": "must not be recorded",
            }
        },
        at=STAMP,
    )
    assert record is not None
    assert record["tcb_structure_failure"] == {
        "predicate": "retest_wick_distance",
        "observed": 4.0,
        "limit": 2.0,
    }
    assert "private_payload" not in str(record)
    assert (
        record_strategy_rejection_sample(
            owner,
            strategy="TrendCompressionBreakout",
            symbol=CE,
            reason="trend_compression_structure_not_confirmed",
            indicators={},
            at=STAMP,
        )
        is None
    )
