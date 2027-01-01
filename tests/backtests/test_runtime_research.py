import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from nifty_scalper_bot.backtesting.runtime_research import validate_snapshot
from nifty_scalper_bot.storage import replay_archive as archive

worker = import_module("scripts.run_runtime_replay")


def test_replay_uses_one_order_snapshot_for_cash_and_inventory():
    from unittest.mock import Mock

    from nifty_scalper_bot.backtesting.runtime_research import ArchivedBroker

    broker = ArchivedBroker({"initial_balance": 1000})
    broker.paper = Mock()
    broker.paper.get_orders.return_value = [
        {
            "symbol": "CE",
            "transaction_type": side,
            "filled_quantity": quantity,
            "average_price": price,
            "fees": 1,
        }
        for side, quantity, price in (("BUY", 3, 20), ("SELL", 1, 22))
    ]
    broker.paper.hub.get_quote.return_value = {"bid": 21, "ltp": 25}
    assert broker.account() == {
        "cash": 960,
        "net_equity_pnl": 2,
        "fees": 2,
        "open_position_value": 42,
    }
    broker.paper.get_orders.assert_called_once()


@pytest.mark.parametrize("release", [1, 3, 503, None])
def test_replay_drains_ready_callbacks_and_checks_last_wait(monkeypatch, release):
    import asyncio
    import threading

    from nifty_scalper_bot.backtesting.runtime_research import _drain_evaluations

    waits = []
    runner = SimpleNamespace(
        _eval_gate_lock=threading.Lock(),
        _pending_entry_eval_symbols=set(),
        _entry_eval_active=False,
        _entry_eval_drain_scheduled=True,
    )

    async def step(delay):
        waits.append(delay)
        if len(waits) == release:
            runner._entry_eval_drain_scheduled = False

    monkeypatch.setattr(asyncio, "sleep", step)
    if release is None:
        with pytest.raises(RuntimeError, match="replay_evaluation_drain_timeout"):
            asyncio.run(_drain_evaluations(runner))
    else:
        asyncio.run(_drain_evaluations(runner))
    assert waits == ([0] * 3 + [0.001] * 500)[:release]


def test_full_runtime_rejects_missing_identity_and_live_positions():
    with pytest.raises(ValueError, match="replay_instrument_catalog_missing"):
        validate_snapshot({"basket": {}, "initial_balance": 100000})
    with pytest.raises(ValueError, match="replay_initial_positions_unsupported"):
        validate_snapshot(
            {
                "instruments": [{"instrument_token": 1}],
                "initial_positions": [{"quantity": 1}],
            }
        )


def test_runtime_requires_captured_effective_configuration():
    with pytest.raises(ValueError, match="replay_configuration_missing"):
        validate_snapshot(
            {
                "instruments": [{"instrument_token": 1}],
                "initial_positions": [],
                "initial_balance": 100000,
                "basket": {"selected_ce": "CE"},
            }
        )


def test_replay_epoch_preflight_rejects_multiple_process_runs(tmp_path):
    from datetime import datetime, timedelta

    from nifty_scalper_bot.backtesting.runtime_research import validate_replay_epochs
    from nifty_scalper_bot.storage.replay_archive import ReplayArchive

    now = datetime.fromisoformat("2026-10-01T10:00:00+05:30")
    snapshot = {
        "instruments": [{"instrument_token": 100}],
        "basket": {"selected_ce": "CE"},
        "effective_settings": {"risk": {"enabled": True}},
        "runner_config": {"some_value": True},
        "initial_balance": 100000.0,
        "initial_positions": [],
    }
    first = ReplayArchive(tmp_path)
    first.record("snapshot", snapshot, now)
    first.close()
    second = ReplayArchive(tmp_path)
    second.record("snapshot", snapshot, now + timedelta(minutes=1))
    second.close()

    with pytest.raises(ValueError, match="replay_multiple_runs_unrestored_state"):
        validate_replay_epochs(tmp_path / "2026-10-01.jsonl")


def test_replay_epoch_preflight_rejects_changed_settings_but_allows_basket(
    tmp_path,
):
    from datetime import datetime, timedelta

    from nifty_scalper_bot.backtesting.runtime_research import validate_replay_epochs
    from nifty_scalper_bot.storage.replay_archive import ReplayArchive

    now = datetime.fromisoformat("2026-10-01T10:00:00+05:30")
    snapshot = {
        "instruments": [{"instrument_token": 100}],
        "basket": {"selected_ce": "CE"},
        "effective_settings": {"risk": {"enabled": True}},
        "runner_config": {"some_value": True},
        "initial_balance": 100000.0,
        "initial_positions": [],
    }
    archive = ReplayArchive(tmp_path)
    archive.record("snapshot", snapshot, now)
    archive.record(
        "snapshot",
        {**snapshot, "basket": {"selected_ce": "CE", "selected_pe": "PE"}},
        now + timedelta(minutes=1),
    )
    archive.close()
    path = tmp_path / "2026-10-01.jsonl"
    count, first_snapshot, snapshots = validate_replay_epochs(path)
    assert (count, snapshots) == (2, 2)
    assert first_snapshot == snapshot

    other = ReplayArchive(tmp_path / "changed")
    other.record("snapshot", snapshot, now)
    other.record(
        "snapshot",
        {**snapshot, "effective_settings": {"risk": {"enabled": False}}},
        now + timedelta(minutes=1),
    )
    other.close()
    with pytest.raises(ValueError, match="replay_snapshot_configuration_changed"):
        validate_replay_epochs(tmp_path / "changed/2026-10-01.jsonl")


def test_adaptive_replay_policy_preserves_explicit_research_ablation(monkeypatch):
    from nifty_scalper_bot.backtesting.runtime_research import (
        _resolve_replay_adaptive_policy,
    )

    captured = {"ADAPTIVE_PROFIT_LOCK_ENABLED": "true"}
    monkeypatch.delenv("ADAPTIVE_PROFIT_LOCK_ENABLED", raising=False)
    assert _resolve_replay_adaptive_policy(captured) == ("true", "captured_effective")
    assert _resolve_replay_adaptive_policy({}) == ("false", "unrecorded_default")
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "false")
    assert _resolve_replay_adaptive_policy(captured) == ("false", "research_override")
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "invalid")
    with pytest.raises(ValueError, match="replay_adaptive_policy_invalid"):
        _resolve_replay_adaptive_policy(captured)


def test_replay_regime_policy_preserves_captured_and_explicit_profiles() -> None:
    from nifty_scalper_bot.backtesting.runtime_research import (
        _resolve_replay_regime_policy,
    )

    captured = {"REGIME_STRUCTURAL_V2_ENABLED": "true"}
    assert _resolve_replay_regime_policy(captured, "captured") == (
        "structural_v2",
        "captured_effective",
    )
    assert _resolve_replay_regime_policy(captured, "baseline") == (
        "baseline",
        "research_override",
    )
    assert _resolve_replay_regime_policy({}, "captured") == (
        "baseline",
        "unrecorded_default",
    )
    assert _resolve_replay_regime_policy(
        {"REGIME_STRUCTURAL_V2_ENABLED": "false"}, "captured"
    ) == ("baseline", "captured_effective")
    with pytest.raises(ValueError, match="replay_regime_profile_invalid"):
        _resolve_replay_regime_policy(
            {"REGIME_STRUCTURAL_V2_ENABLED": "invalid"}, "captured"
        )


@pytest.mark.parametrize(
    ("range_vwap", "retest_only", "local_range", "directional_volatile"),
    [
        (False, False, False, False),
        (True, False, False, False),
        (False, True, False, False),
        (True, False, True, False),
        (False, False, False, True),
    ],
)
def test_recorded_feed_bootstraps_real_production_owners(
    tmp_path, range_vwap, retest_only, local_range, directional_volatile
):
    import json
    import os
    import subprocess
    import sys
    from datetime import datetime, timedelta

    import nifty_scalper_bot.core.app as app
    from nifty_scalper_bot.config.settings import get_settings
    from nifty_scalper_bot.storage.replay_archive import ReplayArchive, capture_settings
    from nifty_scalper_bot.utils.serialization import to_json_safe

    settings = get_settings()
    now = datetime.fromisoformat("2026-10-01T10:00:00+05:30")
    ce = "NFO:NIFTY26O0125000CE"
    pe = "NFO:NIFTY26O0125000PE"
    future = "NFO:NIFTY26OCTFUT"
    symbols = ["NSE:NIFTY 50", future, ce, pe]
    tokens = [256265, 101, 102, 103]
    basket = {
        "option_symbols": [ce, pe],
        "selected_ce": ce,
        "selected_pe": pe,
        "selected_ce_token": 102,
        "selected_pe_token": 103,
        "futures_symbol": future,
        "futures_token": 101,
        "option_expiry": "2026-10-01",
        "expiry": "2026-10-01",
        "all_tokens": tokens,
        "all_symbols": symbols,
        "token_by_symbol": dict(zip(symbols, tokens)),
        "basket_version": "test-v1",
    }
    instruments = [
        {
            "instrument_token": token,
            "tradingsymbol": symbol.split(":")[-1],
            "exchange": symbol.split(":")[0],
            "name": "NIFTY",
            "instrument_type": kind,
            "expiry": "2026-10-01",
            "strike": 25000 if kind in {"CE", "PE"} else 0,
            "lot_size": 65,
            "tick_size": 0.05,
        }
        for symbol, token, kind in zip(symbols, tokens, ["EQ", "FUT", "CE", "PE"])
    ]
    archive = ReplayArchive(tmp_path / "archive")
    archive.record(
        "snapshot",
        {
            "instruments": instruments,
            "basket": basket,
            "effective_settings": capture_settings(settings),
            "runner_config": to_json_safe(app._get_strategy_config(settings.app)),
            "initial_balance": 100000,
            "initial_positions": [],
            "history": {},
        },
        now,
    )
    for symbol, token in zip(symbols, tokens):
        archive.record(
            "tick",
            {
                "symbol": symbol,
                "instrument_token": token,
                "_mdm_subscription_generation": 10000,
                "timestamp": now.isoformat(),
                "exchange_timestamp": now.isoformat(),
                "received_at": now.timestamp(),
                "ltp": 100,
                "last_price": 100,
                "bid": 99.95,
                "ask": 100.05,
                "volume": 1000,
                "source": "ws",
                "depth": {
                    "buy": [{"price": 99.95, "quantity": 650}],
                    "sell": [{"price": 100.05, "quantity": 650}],
                },
            },
            now,
        )
    for symbol, token in zip(symbols, tokens):
        later = now + timedelta(minutes=1)
        archive.record(
            "tick",
            {
                "symbol": symbol,
                "instrument_token": token,
                "_mdm_subscription_generation": 10000,
                "timestamp": later.isoformat(),
                "exchange_timestamp": later.isoformat(),
                "received_at": later.timestamp(),
                "ltp": 101,
                "last_price": 101,
                "bid": 100.95,
                "ask": 101.05,
                "volume": 1000,
                "volume_delta": 1000,
                "source": "ws",
                "depth": {
                    "buy": [{"price": 100.95, "quantity": 650}],
                    "sell": [{"price": 101.05, "quantity": 650}],
                },
            },
            later,
        )
    archive.close()
    # Test a cold CLI process, not a pre-imported application in pytest.
    env = {
        key: value
        for key, value in os.environ.items()
        if key in {"PATH", "LANG", "LC_ALL", "TZ", "VIRTUAL_ENV"}
    }
    env.update(
        REPLAY_ISOLATED_PROCESS="true",
        VWAP_ADAPTIVE_CONTINUATION_DISTANCE_REPLAY="true",
        VWAP_LOCAL_ANCHOR_REPLAY="true",
        VWAP_RESEARCH_RETEST_REBREAK_ONLY="true",  # baseline must ignore inheritance
        RANGE_VWAP_LOCAL_REPLAY="true",
        VWAP_DIRECTIONAL_VOLATILE_REPLAY="true",
        EXECUTION_MODE="LIVE_SIMULATION",
        ENABLE_LIVE="false",
        ENABLE_LIVE_TRADING="false",
        ALLOW_REAL_BROKER="false",
        ALLOW_NETWORK="false",
        BROKER_API_KEY="offline_replay",
        BROKER_API_SECRET="offline_replay",
        BROKER_ACCESS_TOKEN="offline_replay",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(worker.ROOT / "scripts/run_runtime_replay.py"),
            "--session",
            str(tmp_path / "archive/2026-10-01.jsonl"),
            "--output",
            str(tmp_path / "run"),
            *(["--range-vwap"] if range_vwap else []),
            *(
                ["--range-vwap-local", "--regime-profile", "structural_v2"]
                if local_range
                else []
            ),
            *(["--vwap-retest-rebreak-only"] if retest_only else []),
            *(["--vwap-directional-volatile"] if directional_volatile else []),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=120,
        check=False,
    )
    failure = tmp_path / "run/failure.json"
    assert result.returncode == 0, (
        failure.read_text() if failure.exists() else result.returncode
    )
    report = json.loads((tmp_path / "run/report.json").read_text())
    assert report["range_vwap_research_enabled"] is range_vwap
    assert report["vwap_adaptive_continuation_distance_replay"] is False
    assert report["vwap_local_anchor_replay"] is False
    assert report["vwap_retest_rebreak_only"] is retest_only
    assert report["vwap_directional_volatile_replay"] is directional_volatile
    assert report["strategy_mode_profile"]["raw_mode"] == "LIVE_SIMULATION"
    assert report["strategy_mode_profile"]["live_effective"] is True
    assert report["range_vwap_local_replay"] is local_range
    assert report["regime_profile"] == ("structural_v2" if local_range else "baseline")
    assert report["regime_profile_source"] == "research_override"
    assert report["adaptive_policy_source"] == "unrecorded_default"
    assert report["adaptive_profit_lock_enabled"] is False
    assert report["events_processed"] == 9
    assert 2 <= report["regime_refresh_count"] <= 4
    assert report["regime_diagnostics"]["raw"]["regime"] is not None
    assert all(count >= 1 for count in report["candle_counts"].values())
    assert report["runtime_owners"]["strategy_runner"] == "StrategyRunner"
    assert report["live_equivalent"] is False
    assert report["orders"] == []  # insufficient warmup must not be bypassed
    diagnostics = report["replay_path_diagnostics"]
    assert diagnostics["evaluation_ready"] is False
    assert report["runner_status"]["running"] is True
    assert diagnostics["runner_ticks_total"] > 0
    assert diagnostics["readiness_refresh_count"] >= 2
    assert diagnostics["reconciliation_success_count"] >= 1
    assert diagnostics["evaluation_ready_count"] == 0
    assert diagnostics["snapshot_history_rows"] == 0
    assert diagnostics["rebound_generation_count"] > 0
    assert isinstance(diagnostics["readiness_blockers"], list)
    assert json.loads((tmp_path / "run/report.json").read_text())["scope"].startswith(
        "production_composition"
    )


def test_delivered_generation_translation_preserves_identity_and_lifecycle():
    from threading import RLock

    from nifty_scalper_bot.backtesting.runtime_research import (
        _rebind_delivered_generation,
    )

    symbol = "NFO:NIFTY26O0125000CE"
    mdm = SimpleNamespace(
        _canonical_symbol=lambda value: value,
        _current_symbol_token_locked=lambda value: 102 if value == symbol else None,
        _desired_tokens={102},
        _generation_for_raw_ingress=lambda *_: 7,
        _lock=RLock(),
    )
    seen = {}
    recorded = {
        "symbol": symbol,
        "instrument_token": 102,
        "source": "ws",
        "_mdm_subscription_generation": 10000,
    }
    tick = dict(recorded)
    assert _rebind_delivered_generation(mdm, tick, seen)
    assert tick["_mdm_subscription_generation"] == 7
    assert recorded["_mdm_subscription_generation"] == 10000

    wrong_token = dict(recorded, instrument_token=103)
    assert not _rebind_delivered_generation(mdm, wrong_token, seen)
    assert wrong_token["_mdm_subscription_generation"] == 10000

    advanced = dict(recorded, _mdm_subscription_generation=10001)
    with pytest.raises(ValueError, match="replay_subscription_lifecycle_unrestored"):
        _rebind_delivered_generation(mdm, advanced, seen)

    mdm._generation_for_raw_ingress = lambda *_: 8
    assert _rebind_delivered_generation(mdm, advanced, seen)
    assert advanced["_mdm_subscription_generation"] == 8
    with pytest.raises(ValueError, match="replay_subscription_generation_regressed"):
        _rebind_delivered_generation(mdm, dict(recorded), seen)


def test_explicit_snapshot_restores_generation_without_basket_change():
    from threading import RLock

    from nifty_scalper_bot.backtesting.runtime_research import (
        _rebind_delivered_generation,
        _restore_captured_generations,
    )

    symbol = "NFO:NIFTY26O0125000CE"
    generation = [7]
    transitions = []

    def advance(canonical, token, *, reason):
        transitions.append((canonical, token, reason))
        generation[0] += 1
        return generation[0]

    mdm = SimpleNamespace(
        _canonical_symbol=lambda value: value,
        _current_symbol_token_locked=lambda value: 102 if value == symbol else None,
        _desired_tokens={102},
        _generation_for_raw_ingress=lambda *_: generation[0],
        _begin_subscription_generation_locked=advance,
        _lock=RLock(),
    )
    seen = {}
    _restore_captured_generations(mdm, {symbol: [102, 10000]}, seen)
    assert not transitions
    recorded = {
        "symbol": symbol,
        "instrument_token": 102,
        "source": "ws",
        "_mdm_subscription_generation": 10001,
    }
    # A quote alone cannot authorize a missing lifecycle transition.
    with pytest.raises(ValueError, match="replay_subscription_lifecycle_unrestored"):
        _rebind_delivered_generation(mdm, dict(recorded), seen)
    _restore_captured_generations(mdm, {symbol: [102, 10001]}, seen)
    assert transitions == [(symbol, 102, "recorded_subscription_generation")]
    assert _rebind_delivered_generation(mdm, recorded, seen)
    assert recorded["_mdm_subscription_generation"] == 8
    _restore_captured_generations(mdm, {symbol: [102, 10001]}, seen)
    assert len(transitions) == 1
    with pytest.raises(ValueError, match="replay_subscription_generation_regressed"):
        _restore_captured_generations(mdm, {symbol: [102, 10000]}, seen)
    with pytest.raises(ValueError, match="replay_subscription_lifecycle_unrestored"):
        _restore_captured_generations(mdm, {symbol: [103, 10002]}, seen)
    generation[0] = 9
    with pytest.raises(ValueError, match="replay_subscription_lifecycle_unrestored"):
        _restore_captured_generations(mdm, {symbol: [102, 10001]}, seen)


# Quote-level exit research regressions reuse this canonical replay test module.


def _exit_research():
    from nifty_scalper_bot.backtesting import exit_policy_research

    return exit_policy_research


def _exit_trade():
    return {
        "trade_id": "test",
        "symbol": "NFO:NIFTY26OCT23100CE",
        "side": "BUY",
        "quantity": 65,
        "entry_price": 100,
        "initial_stop": 90,
        "net_pnl": 200,
        "effective_costs": 70,
        "ledger_complete": True,
        "entry_filled_at": "2026-10-21T04:03:00+00:00",
        "exit_filled_at": "2026-10-21T04:03:06+00:00",
    }


def _exit_quote(second: int, bid: float, *, qty: int = 65):
    return {
        "kind": "tick",
        "available_at": f"2026-10-21T04:03:{second:02d}+00:00",
        "payload": {
            "symbol": "NFO:NIFTY26OCT23100CE",
            "ltp": bid + 1,
            "depth": {"buy": [{"price": bid, "quantity": qty}]},
        },
    }


def test_exit_research_targets_require_executable_bid() -> None:
    quotes = [
        _exit_quote(1, 101),
        _exit_quote(2, 106),
        _exit_quote(3, 108.2),
        _exit_quote(4, 110.2),
        _exit_quote(5, 109),
        _exit_quote(6, 107),
    ]
    result = _exit_research().compare_trade(_exit_trade(), quotes)
    assert result["coverage_ready"] is True
    assert result["outcomes"]["target_0.6r"]["net"] == 287.5
    assert result["outcomes"]["target_0.8r"]["net"] == 417.5
    assert result["outcomes"]["target_1.0r"]["net"] == 547.5


def test_exit_research_target_cannot_follow_initial_stop_breach() -> None:
    quotes = [
        _exit_quote(i, price)
        for i, price in enumerate((101, 89, 111, 112, 110, 107), 1)
    ]
    result = _exit_research().compare_trade(_exit_trade(), quotes)
    for policy in ("target_0.6r", "target_0.8r", "target_1.0r"):
        outcome = result["outcomes"][policy]
        assert outcome["status"] == "MODELED_STOP"
        assert outcome["at"].endswith("04:03:02+00:00")
        assert outcome["net"] == -817.5


def test_exit_research_tier2_locks_ratchet_only_after_peak() -> None:
    bids = [101, 105, 111, 108, 105, 104]
    quotes = [_exit_quote(i, price) for i, price in enumerate(bids, 1)]
    result = _exit_research().compare_trade(_exit_trade(), quotes)
    assert result["outcomes"]["lock_40pct"]["status"] == "MODELED_STOP"
    assert result["outcomes"]["lock_50pct"]["status"] == "MODELED_STOP"
    assert result["outcomes"]["lock_60pct"]["at"].endswith("04:03:05+00:00")


def test_exit_research_rejects_ltp_without_sufficient_depth() -> None:
    quotes = [_exit_quote(i, 120, qty=1) for i in range(1, 7)]
    result = _exit_research().compare_trade(_exit_trade(), quotes)
    assert result["coverage_ready"] is False
    assert all(value["status"] == "UNRESOLVED" for value in result["outcomes"].values())


def test_exit_research_future_quotes_cannot_trigger_past_targets() -> None:
    quotes = [
        _exit_quote(i, price)
        for i, price in enumerate((100, 101, 102, 103, 102, 101, 120), 1)
    ]
    result = _exit_research().compare_trade(_exit_trade(), quotes)
    assert result["outcomes"]["target_0.8r"]["status"] == "UNCHANGED_ACTUAL"
    assert result["outcomes"]["lock_50pct"]["status"] == "UNRESOLVED"


def test_exit_research_stop_limit_gap_cannot_claim_fill() -> None:
    quotes = [
        _exit_quote(i, bid) for i, bid in enumerate((101, 111, 110, 85, 85, 85), 1)
    ]
    result = _exit_research().compare_trade(_exit_trade(), quotes)
    assert result["outcomes"]["lock_60pct"]["reason"] == "stop_limit_gap_risk"


def test_range_time_stop_comparison_never_uses_quotes_after_actual_exit() -> None:
    from datetime import datetime, timedelta, timezone

    trade = _exit_trade()
    trade["exit_filled_at"] = "2026-10-21T04:21:00+00:00"
    start = datetime(2026, 10, 21, 4, 3, tzinfo=timezone.utc)
    observed = []
    for seconds in range(5, 18 * 60 + 1, 5):
        at = start + timedelta(seconds=seconds)
        elapsed = seconds / 60
        bid = 112.0 if elapsed <= 10 else 104.0
        observed.append(
            {
                "kind": "tick",
                "available_at": at.isoformat(),
                "payload": {
                    "symbol": trade["symbol"],
                    "depth": {"buy": [{"price": bid, "quantity": 65}]},
                },
            }
        )
    comparison = _exit_research().compare_trade(trade, observed)
    assert comparison["coverage_ready"] is True
    assert comparison["outcomes"]["time_stop_10m"]["status"] == "MODELED_TIME_STOP"
    assert comparison["outcomes"]["time_stop_10m"]["net"] == 677.5
    assert comparison["outcomes"]["time_stop_15m"]["status"] == "MODELED_TIME_STOP"
    assert comparison["outcomes"]["time_stop_15m"]["net"] == 157.5
    assert comparison["outcomes"]["time_stop_20m"]["status"] == "UNRESOLVED"
    assert comparison["outcomes"]["time_stop_20m"]["reason"] == (
        "time_stop_outside_actual_observed_position"
    )


def test_exit_research_time_stop_cannot_override_concurrent_protection() -> None:
    from datetime import datetime, timedelta, timezone

    trade = _exit_trade()
    trade["exit_filled_at"] = "2026-10-21T04:14:00+00:00"
    start = datetime(2026, 10, 21, 4, 3, tzinfo=timezone.utc)
    observed = []
    for seconds in range(5, 661, 5):
        quote = _exit_quote(1, 89 if seconds == 600 else 101)
        quote["available_at"] = (start + timedelta(seconds=seconds)).isoformat()
        observed.append(quote)
    result = _exit_research().compare_trade(trade, observed)
    assert result["coverage_ready"] is True
    assert result["outcomes"]["time_stop_10m"]["reason"] == (
        "protective_stop_may_precede_time_stop"
    )


def test_exit_research_compressed_session_keeps_matching_trade(
    monkeypatch, tmp_path
) -> None:
    import json

    research = _exit_research()
    trade = _exit_trade()
    trade["trading_date"] = "2026-10-21"
    trades = tmp_path / "trades.json"
    trades.write_text(json.dumps([trade, dict(trade, trading_date="2026-10-20")]))
    monkeypatch.setattr(research, "iter_session", lambda _path: iter(()))
    report = research.run_exit_comparison(tmp_path / "2026-10-21.jsonl.gz", trades)
    assert report["trade_count"] == 1
    assert report["excluded_other_dates"] == 1


def test_exit_research_invalid_trade_geometry_or_slippage_fails_closed() -> None:
    trade = _exit_trade()
    trade["initial_stop"] = None
    with pytest.raises(ValueError, match="exit_replay_invalid_trade_geometry"):
        _exit_research().compare_trade(trade, [])
    with pytest.raises(ValueError, match="exit_replay_invalid_slippage"):
        _exit_research().compare_trade(_exit_trade(), [], slippage_points=-1)


def _paired_report(*, net=200.0, price=102.0, symbol="NFO:NIFTY26OCT23100CE"):
    return {
        "archive_sha256": "verified_sha",
        "events_processed": 12,
        "snapshots_processed": 1,
        "captured_revision": "run_sha",
        "runner_status": {"completed_strategy_evaluations_total": {"VWAPPro": 4}},
        "regime_profile": "structural_v2",
        "regime_profile_source": "captured_effective",
        "positions": [],
        "orders": [
            {
                "transaction_type": "BUY",
                "symbol": symbol,
                "status": "complete",
                "filled_quantity": 65,
                "average_price": price,
                "timestamp": 101.0,
            }
        ],
        "modeled_account": {"net_equity_pnl": net, "fees": 74.0},
        "max_equity_drawdown": 45.0,
    }


def _paired_fidelity():
    return {
        "archive_integrity_verified": True,
        "observed_selected_context_available": True,
        "capture_sha256": "verified_sha",
    }


def test_paired_compression_retest_requires_matching_recorded_policy():
    baseline = {
        **_paired_report(),
        "trend_compression_replay": False,
        "trend_compression_retest_replay": False,
        "captured_portfolio_preserved": True,
        "range_vwap_local_replay": False,
        "vwap_directional_volatile_replay": False,
        "vwap_retest_rebreak_only": False,
        "adaptive_profit_lock_enabled": False,
        "adaptive_policy_source": "captured",
        "slippage_bps_per_side": 25,
        "range_vwap_research_enabled": False,
    }
    candidate = {
        **baseline,
        "trend_compression_replay": True,
        "trend_compression_retest_replay": False,
    }
    kwargs = dict(
        expected_sha="verified_sha",
        slippage_bps=25,
        trend_compression=True,
        trend_compression_retest=True,
    )
    fidelity = {**_paired_fidelity(), "event_count": 12, "snapshot_count": 1}
    rejected = worker.compare_paired_reports(baseline, candidate, fidelity, **kwargs)
    assert rejected["blocker"] == "paired_replay_tcb_policy_or_input_mismatch"
    candidate["trend_compression_retest_replay"] = True
    accepted_policy = worker.compare_paired_reports(
        baseline, candidate, fidelity, **kwargs
    )
    assert (
        accepted_policy.get("blocker") != "paired_replay_tcb_policy_or_input_mismatch"
    )


@pytest.mark.parametrize("counts", [{}, {"VWAPPro": 0}, {"VWAPPro": True}, None])
def test_paired_replay_refuses_unproven_strategy_evaluation(counts):
    baseline = _paired_report()
    candidate = _paired_report(net=260)
    candidate["runner_status"] = {"completed_strategy_evaluations_total": counts}
    comparison = worker.compare_paired_reports(
        baseline,
        candidate,
        _paired_fidelity(),
        expected_sha="verified_sha",
        slippage_bps=25,
    )
    assert comparison["state"] == "UNRESOLVED"
    assert comparison["blocker"] == "paired_replay_strategy_evaluation_unproven"
    assert comparison["net_delta"] is None
    assert comparison["baseline_strategy_evaluations"] == 4


def test_paired_adaptive_runtime_comparison_uses_identical_completed_entries():
    observed = _paired_report(net=200)
    adaptive = _paired_report(net=260)
    comparison = worker.compare_paired_reports(
        observed,
        adaptive,
        _paired_fidelity(),
        expected_sha="verified_sha",
        slippage_bps=25,
    )
    assert comparison["state"] == "MODELED_PAIRED_COMPARISON"
    assert comparison["net_delta"] == 60
    assert comparison["entry_parity"] is True
    assert comparison["promotion_eligible"] is False


def test_paired_adaptive_runtime_blocks_lookahead_and_different_entries():
    observed = _paired_report()
    divergent = _paired_report(symbol="NFO:NIFTY26OCT23000CE")
    comparison = worker.compare_paired_reports(
        observed,
        divergent,
        _paired_fidelity(),
        expected_sha="verified_sha",
        slippage_bps=10,
    )
    assert comparison["state"] == "UNRESOLVED"
    assert comparison["net_delta"] is None
    assert comparison["entry_parity"] is False

    bad_sha = worker.compare_paired_reports(
        observed,
        observed,
        _paired_fidelity(),
        expected_sha="tampered",
        slippage_bps=10,
    )
    assert bad_sha["blocker"] == "paired_replay_input_parity_mismatch"


def test_paired_adaptive_runtime_blocks_missing_depth_and_open_positions():
    row = _paired_report()
    poor_fidelity = {**_paired_fidelity(), "observed_selected_context_available": False}
    invalid = worker.compare_paired_reports(
        row, row, poor_fidelity, expected_sha="verified_sha", slippage_bps=10
    )
    assert invalid["blocker"] == "incomplete_captured_quote_fidelity"
    has_position = {**row, "positions": [{"quantity": 65}]}
    exposed = worker.compare_paired_reports(
        row,
        has_position,
        _paired_fidelity(),
        expected_sha="verified_sha",
        slippage_bps=10,
    )
    assert exposed["blocker"] == "paired_replay_open_position"


def test_paired_adaptive_rejects_unfinished_and_empty_buy_fills():
    row = _paired_report()
    partial = _paired_report()
    partial["orders"][0]["status"] = "open"
    result = worker.compare_paired_reports(
        row,
        partial,
        _paired_fidelity(),
        expected_sha="verified_sha",
        slippage_bps=10,
    )
    assert result["blocker"] == "paired_replay_partial_entry"
    no_entries = _paired_report()
    no_entries["orders"] = []
    result = worker.compare_paired_reports(
        no_entries,
        no_entries,
        _paired_fidelity(),
        expected_sha="verified_sha",
        slippage_bps=10,
    )
    assert result["blocker"] == "paired_replay_entry_divergence_or_no_fills"


@pytest.mark.parametrize("pending_side", ["BUY", "SELL"])
@pytest.mark.parametrize(
    "pending_status", ["open", "trigger pending", "partially filled"]
)
def test_paired_runtime_rejects_unresolved_order_even_when_positions_are_flat(
    pending_side, pending_status
):
    baseline = _paired_report()
    adaptive = _paired_report(net=260)
    adaptive["orders"].append(
        {
            "transaction_type": pending_side,
            "symbol": "NFO:NIFTY26OCT23100CE",
            "status": pending_status,
            "filled_quantity": 0,
            "timestamp": 105.0,
        }
    )
    comparison = worker.compare_paired_reports(
        baseline,
        adaptive,
        _paired_fidelity(),
        expected_sha="verified_sha",
        slippage_bps=25,
    )
    assert comparison["state"] == "UNRESOLVED"
    assert comparison["blocker"] == "paired_replay_unresolved_order"
    assert comparison["net_delta"] is None


def test_paired_replay_allows_cancelled_unfilled_orders():
    baseline = _paired_report()
    baseline["orders"].append(
        {
            "transaction_type": "BUY",
            "symbol": "NFO:NIFTY26OCT23100CE",
            "status": "cancelled",
            "filled_quantity": 0,
            "timestamp": 105.0,
        }
    )
    result = worker.compare_paired_reports(
        baseline,
        baseline,
        _paired_fidelity(),
        expected_sha="verified_sha",
        slippage_bps=25,
    )
    assert result["state"] == "MODELED_PAIRED_COMPARISON"


def test_paired_comparison_labels_legacy_control_not_assumed_live_baseline():
    row = _paired_report()
    result = worker.compare_paired_reports(
        row, row, _paired_fidelity(), expected_sha="verified_sha", slippage_bps=10
    )
    assert result["baseline_policy"] == "adaptive_disabled_research_control"
    assert result["adaptive_policy"] == "adaptive_enabled"
    assert result["net_delta_semantics"] == "adaptive_minus_legacy_control"


def test_paired_run_uses_sanitized_isolated_offline_workers(monkeypatch, tmp_path):
    session = tmp_path / "2026-10-21.jsonl"
    session.write_text("immutable archive")
    monkeypatch.setenv("REAL_BROKER_PASSWORD", "do-not-inherit")
    monkeypatch.setattr(archive, "archive_fingerprint", lambda _path: "verified_sha")
    monkeypatch.setattr(
        worker, "write_capture_preflight", lambda *_: _paired_fidelity()
    )
    calls = []

    def fake_run(command, *, cwd, env, stdout, stderr, timeout, check):
        del cwd, stdout, stderr, timeout, check
        calls.append((env.copy(), command[:]))
        assert env["ALLOW_NETWORK"] == "false"
        assert "REAL_BROKER_PASSWORD" not in env
        output = command[command.index("--output") + 1]
        report = _paired_report(
            net=260 if env["ADAPTIVE_PROFIT_LOCK_ENABLED"] == "true" else 200
        )
        Path(output, "report.json").write_text(json.dumps(report))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(worker.subprocess, "run", fake_run)
    report = worker.run_paired_replays(
        session, tmp_path / "out", stress_bps=(10, 25), regime_profile="captured"
    )
    assert all(
        command[command.index("--regime-profile") + 1] == "captured"
        for _, command in calls
    )
    assert report["state"] == "MODELED_COMPARISON_ONLY"
    assert [x[0]["ADAPTIVE_PROFIT_LOCK_ENABLED"] for x in calls] == [
        "false",
        "true",
        "false",
        "true",
    ]
    assert [r["net_delta"] for r in report["stress"]] == [60, 60]
    assert report["promotion_eligible"] is False


@pytest.mark.parametrize("profile", ["structural_v2", "captured"])
def test_local_range_pair_uses_verified_same_tape_and_preserves_exit_policy(
    monkeypatch, tmp_path, profile
):
    session = tmp_path / "2026-10-21.jsonl"
    session.write_text("immutable archive")
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "false")
    monkeypatch.setattr(archive, "archive_fingerprint", lambda _path: "verified_sha")
    fidelity = {**_paired_fidelity(), "event_count": 12, "snapshot_count": 1}
    monkeypatch.setattr(worker, "write_capture_preflight", lambda *_: fidelity)
    reports = []

    def fake_run(command, *, env, **_kwargs):
        assert env["ALLOW_NETWORK"] == env["ALLOW_REAL_BROKER"] == "false"
        assert "ADAPTIVE_PROFIT_LOCK_ENABLED" not in env
        assert env["REPLAY_PAIRED_CAPTURE_SHA256"] == "verified_sha"
        assert 600 < _kwargs["timeout"] <= 750
        captured = profile == "captured"
        assert ("--range-vwap" in command) is not captured
        assert ("--preserve-captured-portfolio" in command) is captured
        assert command[command.index("--regime-profile") + 1] == profile
        local = "--range-vwap-local" in command
        row = _paired_report(net=260 if local else 200, price=103 if local else 102)
        row.update(
            range_vwap_research_enabled=True,
            range_vwap_local_replay=local,
            captured_portfolio_preserved=captured,
            futures_led_regime_source="captured_policy" if captured else "baseline",
            futures_led_regime_replay=captured,
            futures_structure_v3=captured,
            ofi_recovery_replay=False,
            opening_adx_warmup_replay=False,
            futures_opening_25_replay=False,
            vwap_directional_volatile_replay=False,
            vwap_local_anchor_replay=False,
            vwap_adaptive_continuation_distance_replay=False,
            trend_compression_replay=False,
            runner_status={
                "completed_strategy_evaluations_total": {"RangeVWAPReclaim": 2}
            },
            vwap_retest_rebreak_only=False,
            adaptive_profit_lock_enabled=True,
            adaptive_policy_source="captured_effective",
            slippage_bps_per_side=25,
        )
        reports.append(row)
        output = command[command.index("--output") + 1]
        Path(output, "report.json").write_text(json.dumps(row))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(worker.subprocess, "run", fake_run)
    result = worker.run_paired_replays(
        session,
        tmp_path / "out",
        stress_bps=(25,),
        regime_profile=profile,
        local_range=True,
    )
    assert result["state"] == "MODELED_COMPARISON_ONLY"
    row = result["stress"][0]
    assert row["entry_parity"] is False
    assert row["candidate_net"] == 260
    assert row["net_delta"] == 60
    assert row["promotion_eligible"] is False
    assert row["archive_sha256"] == "verified_sha"

    def compare(control, candidate):
        return worker.compare_paired_reports(
            control,
            candidate,
            fidelity,
            expected_sha="verified_sha",
            slippage_bps=25,
            local_range=True,
            captured_center=profile == "captured",
        )

    unrelated = {"completed_strategy_evaluations_total": {"VWAPPro": 5}}
    assert (
        compare(reports[0], dict(reports[1], runner_status=unrelated))["blocker"]
        == "paired_replay_range_evaluation_unproven"
    )
    if profile == "captured":
        assert row["captured_portfolio_preserved"] is True
        assert row["candidate_net_per_completed_entry"] == 260
        for key in ("futures_structure_v3", "captured_portfolio_preserved"):
            assert (
                compare(reports[0], dict(reports[1], **{key: False}))["state"]
                == "UNRESOLVED"
            )

    assert (
        compare(reports[0], dict(reports[1], adaptive_profit_lock_enabled=False))[
            "state"
        ]
        == "UNRESOLVED"
    )
    assert (
        compare(reports[0], dict(reports[1], events_processed=13))["state"]
        == "UNRESOLVED"
    )
    empty_control = dict(
        reports[0],
        orders=[],
        modeled_account={"net_equity_pnl": 0.0, "fees": 0.0},
        max_equity_drawdown=0.0,
    )
    empty_candidate = dict(empty_control, range_vwap_local_replay=True)
    empty = compare(empty_control, empty_candidate)
    assert empty["state"] == "MODELED_NO_ENTRIES"
    assert empty["net_delta"] is None


@pytest.mark.parametrize("with_range", [False, True])
def test_directional_volatile_pair_preserves_tape_and_exit_policy(
    monkeypatch, tmp_path, with_range
):
    session = tmp_path / "2026-10-21.jsonl"
    session.write_text("immutable archive")
    monkeypatch.setattr(archive, "archive_fingerprint", lambda _path: "verified_sha")
    fidelity = {**_paired_fidelity(), "event_count": 12, "snapshot_count": 1}
    monkeypatch.setattr(worker, "write_capture_preflight", lambda *_: fidelity)
    reports = []

    def fake_run(command, *, env, **_kwargs):
        assert env["ALLOW_NETWORK"] == env["ALLOW_REAL_BROKER"] == "false"
        assert "ADAPTIVE_PROFIT_LOCK_ENABLED" not in env
        assert "--range-vwap" not in command
        assert command[command.index("--regime-profile") + 1] == "captured"
        assert "--preserve-captured-portfolio" in command
        enabled = "--vwap-directional-volatile" in command
        row = _paired_report(net=260 if enabled else 200, price=103 if enabled else 102)
        row.update(
            vwap_directional_volatile_replay=enabled,
            captured_portfolio_preserved=True,
            range_vwap_research_enabled=with_range,
            futures_led_regime_source="captured_policy",
            futures_led_regime_replay=True,
            futures_structure_v3=True,
            trend_compression_replay=False,
            ofi_recovery_replay=False,
            opening_adx_warmup_replay=False,
            futures_opening_25_replay=False,
            vwap_adaptive_continuation_distance_replay=False,
            range_vwap_local_replay=False,
            vwap_retest_rebreak_only=False,
            adaptive_profit_lock_enabled=True,
            adaptive_policy_source="captured_effective",
            slippage_bps_per_side=25,
        )
        reports.append(row)
        output = command[command.index("--output") + 1]
        Path(output, "report.json").write_text(json.dumps(row))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(worker.subprocess, "run", fake_run)
    report = worker.run_paired_replays(
        session,
        tmp_path / "out",
        stress_bps=(25,),
        regime_profile="captured",
        directional_volatile=True,
    )
    assert report["state"] == "MODELED_COMPARISON_ONLY"
    row = report["stress"][0]
    assert row["entry_parity"] is False
    assert row["net_delta"] == 60
    assert row["promotion_eligible"] is False
    assert row["archive_sha256"] == "verified_sha"

    def compare(candidate):
        return worker.compare_paired_reports(
            reports[0],
            candidate,
            fidelity,
            expected_sha="verified_sha",
            slippage_bps=25,
            directional_volatile=True,
        )

    for changes in (
        {"vwap_directional_volatile_replay": False},
        {"adaptive_profit_lock_enabled": False},
        {"events_processed": 13},
        {"archive_sha256": "different"},
        {"range_vwap_research_enabled": not with_range},
        {"captured_portfolio_preserved": False},
        {"futures_structure_v3": False},
        {"ofi_holdoff_policy": "adaptive"},
        {"trend_compression_replay": True},
        {"runner_status": {"completed_strategy_evaluations_total": {"SMC": 3}}},
    ):
        assert compare(dict(reports[1], **changes))["state"] == "UNRESOLVED"


def test_paired_run_missing_capture_refuses_subprocess(monkeypatch, tmp_path):
    monkeypatch.setattr(
        worker,
        "write_capture_preflight",
        lambda *_: {"archive_integrity_verified": False},
    )
    monkeypatch.setattr(
        worker.subprocess,
        "run",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("must not run with invalid archive")
        ),
    )
    report = worker.run_paired_replays(tmp_path / "missing.jsonl", tmp_path / "output")
    assert report["state"] == "BLOCKED"
    assert report["blocker"] == "no_usable_archived_depth_session"


def test_paired_run_reports_sanitized_child_failure_without_false_success(
    monkeypatch, tmp_path
):
    session = tmp_path / "2026-10-21.jsonl"
    session.write_text("immutable archive")
    monkeypatch.setattr(archive, "archive_fingerprint", lambda _path: "verified_sha")
    monkeypatch.setattr(
        worker, "write_capture_preflight", lambda *_: _paired_fidelity()
    )

    def failed_child(command, *, cwd, env, stdout, stderr, timeout, check):
        del cwd, stdout, stderr, timeout, check
        assert env["ALLOW_NETWORK"] == "false"
        destination = Path(command[command.index("--output") + 1])
        (destination / "failure.json").write_text(
            json.dumps({"state": "failed", "error_code": "replay_session_incomplete"})
        )
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(worker.subprocess, "run", failed_child)
    report = worker.run_paired_replays(session, tmp_path / "out", stress_bps=(10,))
    assert report["state"] == "BLOCKED"
    assert report["promotion_eligible"] is False
    assert report["blocker"] == "paired_replay_worker_failed"
    assert report["worker_error_code"] == "replay_session_incomplete"
    assert report["failed_scenario"] == {"policy": "baseline", "slippage_bps": 10}


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (AttributeError("private snapshot detail"), "replay_runtime_attribute_error"),
        (ValueError("replay_secret=private"), "replay_runtime_value_error"),
        (ValueError("replay_session_incomplete"), "replay_session_incomplete"),
    ],
)
def test_runtime_worker_reports_sanitized_exception_category(
    monkeypatch, tmp_path, exc, expected
):
    from nifty_scalper_bot.backtesting import runtime_research

    def fail(*_args, **_kwargs):
        raise exc

    monkeypatch.setattr(worker, "write_capture_preflight", lambda *_: {})
    monkeypatch.setattr(runtime_research, "run_runtime_session", fail)
    monkeypatch.setattr(
        worker.sys,
        "argv",
        [
            "run_runtime_replay.py",
            "--session",
            str(tmp_path / "archive.jsonl"),
            "--output",
            str(tmp_path / "run"),
        ],
    )
    assert worker.main() == 1
    failure = json.loads((tmp_path / "run/failure.json").read_text())
    assert failure["error_code"] == expected
    assert failure["live_equivalent"] is False
    assert "private" not in json.dumps(failure)
    assert failure["source_location"]["module"] == (
        "tests/backtests/test_runtime_research.py"
    )


def test_paired_run_does_not_expose_untrusted_worker_failure_text(
    monkeypatch, tmp_path
):
    session = tmp_path / "2026-10-21.jsonl"
    session.write_text("immutable archive")
    monkeypatch.setattr(archive, "archive_fingerprint", lambda _path: "verified_sha")
    monkeypatch.setattr(
        worker, "write_capture_preflight", lambda *_: _paired_fidelity()
    )

    def failed_child(command, *, cwd, env, stdout, stderr, timeout, check):
        del cwd, env, stdout, stderr, timeout, check
        destination = Path(command[command.index("--output") + 1])
        (destination / "failure.json").write_text(
            json.dumps({"error_code": "replay_secret=private-session-value"})
        )
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(worker.subprocess, "run", failed_child)
    report = worker.run_paired_replays(session, tmp_path / "out", stress_bps=(10,))
    assert report["state"] == "BLOCKED"
    assert report["blocker"] == "paired_replay_worker_failed"
    assert "worker_error_code" not in report


def test_paired_child_reuses_audit_only_on_original_tape(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from nifty_scalper_bot.backtesting import runtime_research

    tape = tmp_path / "archive.jsonl"
    tape.write_text("original")
    digest = archive.archive_fingerprint(tape)
    audit = {**_paired_fidelity(), "capture_sha256": digest}
    (tmp_path / "capture-fidelity.json").write_text(json.dumps(audit))
    monkeypatch.setenv("REPLAY_PAIRED_CAPTURE_SHA256", digest)
    monkeypatch.setattr(
        worker.sys,
        "argv",
        ["replay", "--session", str(tape), "--output", str(tmp_path)],
    )
    replay = Mock()
    monkeypatch.setattr(runtime_research, "run_runtime_session", replay)
    monkeypatch.setattr(
        worker, "write_capture_preflight", lambda *_: pytest.fail("duplicate audit")
    )
    assert worker.main() == 0
    tape.write_text("changed")
    assert worker.main() == 1
    replay.assert_called_once()
    failure = json.loads((tmp_path / "failure.json").read_text())
    assert failure["error_code"] == "replay_archive_changed_before_execution"


@pytest.mark.parametrize(
    ("events", "limit"), [(43993, 939.86), (100000, 2060), (400000, 3600)]
)
@pytest.mark.parametrize("option", ["local_range", "adaptive_continuation_distance"])
def test_paired_timeout_scales_with_verified_events(
    monkeypatch, tmp_path, events, limit, option
):
    session = tmp_path / "session.jsonl"
    session.write_text("immutable")
    monkeypatch.setattr(archive, "archive_fingerprint", lambda _: "verified_sha")
    audit = {**_paired_fidelity(), "event_count": events}
    monkeypatch.setattr(worker, "write_capture_preflight", lambda *_: audit)
    monkeypatch.setattr(worker.time, "monotonic", lambda: 1.0)

    def timeout_worker(command, **kwargs):
        assert kwargs["timeout"] == pytest.approx(limit)
        raise worker.subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(worker.subprocess, "run", timeout_worker)
    result = worker.run_paired_replays(
        session,
        tmp_path / "out",
        stress_bps=(25,),
        budget_seconds=7200,
        regime_profile="captured",
        **{option: True},
    )
    assert result["blocker"] == "paired_replay_worker_timeout"
    assert result["timeout_seconds"] == pytest.approx(limit)
    with pytest.raises(ValueError, match="paired_replay_invalid_budget"):
        worker.run_paired_replays(session, tmp_path, budget_seconds=7200)


def test_paired_budget_includes_preflight(monkeypatch, tmp_path):
    session = tmp_path / "2026-10-21.jsonl"
    session.write_text("immutable archive")
    monkeypatch.setattr(archive, "archive_fingerprint", lambda _path: "verified_sha")
    monkeypatch.setattr(
        worker, "write_capture_preflight", lambda *_: _paired_fidelity()
    )
    clock = iter((100.0, 110.0))
    monkeypatch.setattr(worker.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(
        worker.subprocess,
        "run",
        lambda *_a, **_k: pytest.fail("must not run after budget expires"),
    )
    report = worker.run_paired_replays(session, tmp_path / "out", budget_seconds=5.0)
    assert report["state"] == "BLOCKED"
    assert report["blocker"] == "paired_replay_budget_exhausted"
    assert report["failed_scenario"] == {"policy": "baseline", "slippage_bps": 10}


@pytest.mark.parametrize("budget", [1500, 30])
def test_paired_timeout_identifies_policy_and_stress(monkeypatch, tmp_path, budget):
    session = tmp_path / "2026-10-21.jsonl"
    session.write_text("immutable archive")
    monkeypatch.setattr(archive, "archive_fingerprint", lambda _path: "verified_sha")
    monkeypatch.setattr(
        worker, "write_capture_preflight", lambda *_: _paired_fidelity()
    )

    def timeout_worker(command, **kwargs):
        raise worker.subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(worker.subprocess, "run", timeout_worker)
    report = worker.run_paired_replays(
        session, tmp_path / "out", stress_bps=(25,), budget_seconds=budget
    )
    assert report["state"] == "BLOCKED"
    assert report["timeout_scope"] == (
        "job_budget" if budget == 30 else "scenario_budget"
    )
    assert 0 < report["timeout_seconds"] <= min(600, budget)
    assert report["blocker"] == "paired_replay_worker_timeout"
    assert report["failed_scenario"] == {"policy": "baseline", "slippage_bps": 25}


def test_tcb_pair_requires_candidate_evaluations():
    baseline = _paired_report()
    candidate = _paired_report(net=260)
    for row, enabled in ((baseline, False), (candidate, True)):
        row.update(
            trend_compression_replay=enabled,
            captured_portfolio_preserved=True,
            vwap_directional_volatile_replay=False,
            range_vwap_research_enabled=True,
            range_vwap_local_replay=False,
            vwap_retest_rebreak_only=False,
            adaptive_profit_lock_enabled=True,
            adaptive_policy_source="captured_effective",
            slippage_bps_per_side=25,
        )
    fidelity = {**_paired_fidelity(), "event_count": 12, "snapshot_count": 1}

    def compare():
        return worker.compare_paired_reports(
            baseline,
            candidate,
            fidelity,
            expected_sha="verified_sha",
            slippage_bps=25,
            trend_compression=True,
        )

    candidate["captured_portfolio_preserved"] = False
    assert compare()["blocker"] == "paired_replay_tcb_policy_or_input_mismatch"
    candidate["captured_portfolio_preserved"] = True
    assert compare()["blocker"] == "paired_replay_tcb_evaluation_unproven"
    candidate["runner_status"]["completed_strategy_evaluations_total"][
        "TrendCompressionBreakout"
    ] = 3
    row = compare()
    assert row["state"] == "MODELED_PAIRED_COMPARISON"
    assert row["net_delta"] == 60
    assert row["tcb_completed_strategy_evaluations"] == 3
    assert row["identical_filled_entries"] == 1
    assert row["candidate_only_filled_entries"] == 0
    assert row["promotion_eligible"] is False


def test_vwap_adaptive_distance_pair_requires_matching_policy_and_vwap_evaluations():
    baseline = _paired_report()
    candidate = _paired_report(net=260)
    for row, enabled in ((baseline, False), (candidate, True)):
        row.update(
            vwap_adaptive_continuation_distance_replay=enabled,
            captured_portfolio_preserved=True,
            trend_compression_replay=False,
            vwap_directional_volatile_replay=False,
            range_vwap_research_enabled=True,
            range_vwap_local_replay=False,
            vwap_retest_rebreak_only=False,
            adaptive_profit_lock_enabled=True,
            adaptive_policy_source="captured_effective",
            slippage_bps_per_side=25,
        )
    fidelity = {**_paired_fidelity(), "event_count": 12, "snapshot_count": 1}

    def compare():
        return worker.compare_paired_reports(
            baseline,
            candidate,
            fidelity,
            expected_sha="verified_sha",
            slippage_bps=25,
            adaptive_continuation_distance=True,
        )

    candidate["vwap_adaptive_continuation_distance_replay"] = False
    assert compare()["blocker"] == (
        "paired_replay_vwap_distance_policy_or_input_mismatch"
    )
    candidate["vwap_adaptive_continuation_distance_replay"] = True
    candidate["runner_status"]["completed_strategy_evaluations_total"] = {"SMC": 5}
    assert compare()["blocker"] == "paired_replay_vwap_evaluation_unproven"
    candidate["runner_status"]["completed_strategy_evaluations_total"]["VWAPPro"] = 4
    result = compare()
    assert result["state"] == "MODELED_PAIRED_COMPARISON"
    assert result["net_delta"] == 60
    assert result["promotion_eligible"] is False


def test_captured_tcb_portfolio_roles_reject_missing_or_invalid_catalog():
    from nifty_scalper_bot.backtesting.runtime_research import _captured_strategy_roles

    profile = {
        "strategies": {
            "active": ["VWAPPro", "RangeVWAPReclaim", "OrderFlow"],
            "trigger_capable": ["VWAPPro", "RangeVWAPReclaim"],
            "context_only": ["OrderFlow"],
        }
    }
    assert _captured_strategy_roles(profile) == profile["strategies"]
    with pytest.raises(ValueError, match="replay_captured_strategy_profile_missing"):
        _captured_strategy_roles({})
    profile["strategies"]["context_only"].append("VWAPPro")
    with pytest.raises(ValueError, match="replay_captured_strategy_roles_invalid"):
        _captured_strategy_roles(profile)


def test_ofi_recovery_pair_requires_explicit_captured_policy():
    baseline = _paired_report()
    candidate = _paired_report(net=260)
    for row, enabled in ((baseline, False), (candidate, True)):
        row.update(
            ofi_recovery_replay=enabled,
            ofi_holdoff_policy="evidence_driven" if enabled else "fixed",
            vwap_retest_rebreak_only=False,
            adaptive_profit_lock_enabled=True,
            adaptive_policy_source="captured_effective",
            captured_portfolio_preserved=True,
            trend_compression_replay=False,
            vwap_directional_volatile_replay=False,
            vwap_adaptive_continuation_distance_replay=False,
            range_vwap_research_enabled=True,
            range_vwap_local_replay=False,
            regime_profile_source="captured_effective",
            slippage_bps_per_side=25,
        )
    fidelity = {**_paired_fidelity(), "event_count": 12, "snapshot_count": 1}
    candidate["ofi_recovery_replay"] = False
    result = worker.compare_paired_reports(
        baseline,
        candidate,
        fidelity,
        expected_sha="verified_sha",
        slippage_bps=25,
        ofi_recovery=True,
    )
    assert result["blocker"] == "paired_replay_ofi_policy_or_input_mismatch"
    candidate["ofi_recovery_replay"] = True
    result = worker.compare_paired_reports(
        baseline,
        candidate,
        fidelity,
        expected_sha="verified_sha",
        slippage_bps=25,
        ofi_recovery=True,
    )
    assert result["state"] == "MODELED_PAIRED_COMPARISON"
    assert result["net_delta"] == 60
    assert result["promotion_eligible"] is False


@pytest.mark.parametrize("invalid_adaptive", [False, True])
def test_three_policy_ofi_reuses_one_fixed_baseline(
    monkeypatch, tmp_path, invalid_adaptive
):
    session = tmp_path / "2026-10-21.jsonl"
    session.write_text("immutable archive")
    monkeypatch.setattr(archive, "archive_fingerprint", lambda _path: "verified_sha")
    monkeypatch.setattr(
        worker,
        "write_capture_preflight",
        lambda *_: {**_paired_fidelity(), "event_count": 12, "snapshot_count": 1},
    )
    calls = []

    def fake_run(command, *, env, **_kwargs):
        policy = command[command.index("--ofi-holdoff-policy") + 1]
        calls.append(policy)
        assert "--preserve-captured-portfolio" in command
        assert command[command.index("--slippage-bps") + 1] == "25"
        assert env["ALLOW_NETWORK"] == "false"
        assert env["ALLOW_REAL_BROKER"] == "false"
        row = _paired_report(
            net={"fixed": 200, "adaptive": 240, "evidence_driven": 260}[policy]
        )
        row.update(
            ofi_holdoff_policy=policy,
            ofi_recovery_replay=policy == "evidence_driven",
            vwap_retest_rebreak_only=False,
            adaptive_profit_lock_enabled=True,
            adaptive_policy_source="captured_effective",
            captured_portfolio_preserved=True,
            trend_compression_replay=False,
            vwap_directional_volatile_replay=False,
            vwap_adaptive_continuation_distance_replay=False,
            range_vwap_research_enabled=True,
            range_vwap_local_replay=False,
            slippage_bps_per_side=25,
        )
        if invalid_adaptive and policy == "adaptive":
            row["runner_status"] = {"completed_strategy_evaluations_total": {}}
        output = Path(command[command.index("--output") + 1])
        (output / "report.json").write_text(json.dumps(row))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(worker.subprocess, "run", fake_run)
    report = worker.run_paired_replays(
        session,
        tmp_path / "out",
        stress_bps=(25,),
        regime_profile="captured",
        ofi_recovery=True,
    )
    assert calls == ["fixed", "adaptive", "evidence_driven"]
    row = report["stress"][0]
    assert row["comparison_scope"] == "full_engine_three_ofi_policies"
    assert row["promotion_eligible"] is False
    if invalid_adaptive:
        assert report["state"] == "BLOCKED"
        assert row["failed_policy"] == "adaptive"
        assert row["blocker"] == "paired_replay_strategy_evaluation_unproven"
    else:
        assert report["state"] == "MODELED_COMPARISON_ONLY"
        assert (row["baseline_net"], row["adaptive_net"], row["candidate_net"]) == (
            200,
            240,
            260,
        )
        assert row["adaptive_net_delta"] == 40
        assert row["net_delta"] == 60
        assert row["adaptive_fees"] == 74
        assert row["adaptive_drawdown"] == 45
        assert row["adaptive_strategy_evaluations"] == 4


def test_local_anchor_comparison_requires_isolation_and_vwap_evaluations():
    baseline, candidate = _paired_report(), _paired_report(net=260)
    for row, enabled in ((baseline, False), (candidate, True)):
        row.update(
            vwap_local_anchor_replay=enabled,
            vwap_adaptive_continuation_distance_replay=False,
            captured_portfolio_preserved=True,
            trend_compression_replay=False,
            vwap_directional_volatile_replay=False,
            range_vwap_research_enabled=False,
            range_vwap_local_replay=False,
            vwap_retest_rebreak_only=False,
            ofi_recovery_replay=False,
            opening_adx_warmup_replay=False,
            futures_opening_25_replay=False,
            adaptive_profit_lock_enabled=True,
            adaptive_policy_source="captured_effective",
            slippage_bps_per_side=25,
        )
    fidelity = {**_paired_fidelity(), "event_count": 12, "snapshot_count": 1}

    def compare():
        return worker.compare_paired_reports(
            baseline,
            candidate,
            fidelity,
            expected_sha="verified_sha",
            slippage_bps=25,
            local_anchor=True,
        )

    candidate["vwap_adaptive_continuation_distance_replay"] = True
    assert compare()["blocker"] == (
        "paired_replay_vwap_local_anchor_policy_or_input_mismatch"
    )
    candidate["vwap_adaptive_continuation_distance_replay"] = False
    candidate["runner_status"]["completed_strategy_evaluations_total"] = {"SMC": 5}
    assert compare()["blocker"] == "paired_replay_vwap_evaluation_unproven"
    candidate["runner_status"]["completed_strategy_evaluations_total"]["VWAPPro"] = 4
    result = compare()
    assert result["state"] == "MODELED_PAIRED_COMPARISON"
    assert result["net_delta"] == 60
    assert result["promotion_eligible"] is False


def test_captured_live_tcb_replays_as_retest_without_a_new_research_arm():
    from nifty_scalper_bot.backtesting.runtime_research import (
        _captured_strategy_roles,
        _captured_tcb_live_retest,
    )

    profile = {
        "execution_mode": "LIVE",
        "strategies": {
            "active": ["VWAPPro", "TrendCompressionBreakout"],
            "trigger_capable": ["VWAPPro", "TrendCompressionBreakout"],
            "context_only": [],
        },
    }
    roles = _captured_strategy_roles(profile)
    assert _captured_tcb_live_retest(profile, roles, research_enabled=False)
    with pytest.raises(ValueError, match="replay_captured_tcb_already_enabled"):
        _captured_tcb_live_retest(profile, roles, research_enabled=True)
    with pytest.raises(ValueError, match="replay_captured_tcb_policy_unverified"):
        _captured_tcb_live_retest(
            {**profile, "execution_mode": "SHADOW"}, roles, research_enabled=False
        )
    roles = {"active": ["VWAPPro"], "trigger_capable": ["VWAPPro"], "context_only": []}
    assert not _captured_tcb_live_retest(profile, roles, research_enabled=False)
