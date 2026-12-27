"""Test bounded single-flight research, failure evidence and timeout reporting."""

import json
from datetime import date
from pathlib import Path

import pytest

from nifty_scalper_bot.ops.research_jobs import validate_request


@pytest.mark.parametrize(
    ("profile", "candidate_arm", "policy_key", "job_state"),
    [
        (
            "paired_trend_compression",
            "trend-compression",
            "trend_compression_replay",
            "blocked",
        ),
        (
            "paired_directional_volatile",
            "directional-volatile",
            "vwap_directional_volatile_replay",
            "completed",
        ),
        (
            "paired_vwap_local_anchor",
            "local-anchor",
            "vwap_local_anchor_replay",
            "blocked",
        ),
        (
            "paired_vwap_adaptive_distance",
            "adaptive-continuation-distance",
            "vwap_adaptive_continuation_distance_replay",
            "blocked",
        ),
        (
            "paired_vwap_adaptive_distance",
            "adaptive-continuation-distance",
            "vwap_adaptive_continuation_distance_replay",
            "partial",
        ),
    ],
)
def test_retained_paired_reports_recover_bounded_gate_counts(
    tmp_path, profile, candidate_arm, policy_key, job_state
):
    from nifty_scalper_bot.infra.market_research_report import (
        runtime_research_log_lines,
    )
    from nifty_scalper_bot.ops.research_jobs import read_status, write_json

    blocked = job_state != "completed"
    sha = "a" * 64
    request = {
        "id": "paired-vwap-test",
        "mode": "runtime",
        "state": job_state,
        "profile": profile,
        "runtime_replay": {
            "sessions": [
                {
                    "date": "2026-12-03",
                    "epoch_index": 7,
                    "state": "failed" if blocked else "completed",
                    "stress": [
                        {
                            "state": "MODELED_NO_ENTRIES",
                            "archive_sha256": sha,
                            "events_processed": 100,
                            "slippage_bps_per_side": 25,
                        }
                    ],
                }
            ]
        },
    }
    if job_state == "partial":
        request["runtime_replay"]["sessions"].append(
            {
                **request["runtime_replay"]["sessions"][0],
                "epoch_index": 8,
                "state": "completed",
            }
        )
    root = tmp_path / "data/research"
    write_json(root / "latest.json", request)
    directory = root / request["id"] / "runtime/2026-12-03/result-epoch-07"

    for arm, enabled in (("baseline", False), (candidate_arm, True)):
        write_json(
            directory / f"{arm}-25bps/report.json",
            {
                "archive_sha256": sha,
                "events_processed": 100,
                "slippage_bps_per_side": 25,
                policy_key: enabled,
                "captured_portfolio_preserved": (
                    profile != "paired_directional_volatile"
                ),
                "regime_profile_source": "captured_effective",
                "runner_status": {
                    "completed_strategy_evaluations_total": {"VWAPPro": 4},
                    "no_vote_reason_counts_by_strategy_total": {
                        "VWAPPro": {
                            "strategy_regime_ineligible": 12,
                            "vwap_quality_retest_missing": 3,
                            "/private/SECRET": 100,
                        }
                    },
                    "phase9_evaluation_count": 30,
                    "tick_count": 0,
                    "running": True,
                    "runner_state": "RunnerState.EXECUTION_ENABLED",
                    "active_symbols": ["NFO:PRIVATE_SYMBOL"],
                    "last_tick_age_sec": 0.2,
                    "candidate_generated_count": 0,
                    "approved_candidate_count": 0,
                    "private": "SECRET",
                },
                "replay_path_diagnostics": {
                    "runner_ticks_total": 450,
                    "entry_enqueued_total": 0,
                    "entry_started_total": 0,
                    "entry_completed_total": 0,
                    "readiness_refresh_count": 20,
                    "evaluation_ready": False,
                    "data_hard_ready": True,
                    "readiness_blockers": ["history_cold", "/private/SECRET"],
                },
            },
        )
    status = read_status(tmp_path)
    lines = runtime_research_log_lines(status)
    assert json.loads(lines[0].split(" ", 1)[1])["state"] == job_state
    if job_state == "partial":
        assert json.loads(lines[2].split(" ", 1)[1])["state"] == "completed"
    row = lines[1]
    result = json.loads(row.split(" ", 1)[1])["stress"][0]
    for arm in ("baseline", "candidate"):
        assert result[f"{arm}_gate_diagnostics_state"] == "retained_report"
        diagnostics = result[f"{arm}_gate_diagnostics"]
        assert diagnostics["vwap_evaluations"] == 4
        assert diagnostics["total_strategy_evaluations"] == 4
        assert diagnostics["strategy_evaluation_proven"] is True
        assert diagnostics["runner_ticks_window"] == 0
        assert diagnostics["runner_ticks_total"] == 450
        assert diagnostics["entry_enqueued_total"] == 0
        assert diagnostics["entry_started_total"] == 0
        assert diagnostics["entry_completed_total"] == 0
        assert diagnostics["evaluation_ready"] is False
        assert diagnostics["readiness_blockers"] == ["history_cold"]
        assert diagnostics["runner_state"] == "EXECUTION_ENABLED"
        assert diagnostics["runner_active_symbol_count"] == 1
        assert diagnostics["runner_last_tick_age_sec"] == 0.2
        assert "PRIVATE_SYMBOL" not in row
        assert diagnostics["vwap_regime_ineligible"] == 12
        assert diagnostics["vwap_rejection_reasons"][0] == {
            "reason": "strategy_regime_ineligible",
            "count": 12,
        }
    assert "SECRET" not in row
    assert json.loads((root / "latest.json").read_text()) == request

    candidate = directory / f"{candidate_arm}-25bps/report.json"
    wrong = json.loads(candidate.read_text())
    wrong[policy_key] = False
    write_json(candidate, wrong)
    row = runtime_research_log_lines(read_status(tmp_path))[1]
    result = json.loads(row.split(" ", 1)[1])["stress"][0]
    assert result["candidate_gate_diagnostics_state"] == "unavailable"
    assert "candidate_gate_diagnostics" not in result

    candidate.unlink()
    row = runtime_research_log_lines(read_status(tmp_path))[1]
    result = json.loads(row.split(" ", 1)[1])["stress"][0]
    assert result["candidate_gate_diagnostics_state"] == "unavailable"
    assert "candidate_gate_diagnostics" not in result


def test_research_request_uses_completed_dates_and_no_user_command():
    request = validate_request({"id": "request-1", "days": 30}, today=date(2026, 10, 2))
    assert request["end"] == "2026-10-01"
    assert request["start"] == "2026-09-02"
    for payload in (
        {"id": "../escape", "days": 30},
        {"id": "safe", "days": 366},
        {"id": "safe", "command": "touch /tmp/order"},
        {"id": "safe", "days": True},
    ):
        with pytest.raises(ValueError):
            validate_request(payload, today=date(2026, 10, 2))


def test_launch_is_idempotent_after_terminal_result_and_forces_offline_flags(
    tmp_path, monkeypatch
):
    from nifty_scalper_bot.ops.research_jobs import start_job, write_json

    monkeypatch.delenv("DEPLOYMENT_PLATFORM", raising=False)
    monkeypatch.setenv("BOT_RESEARCH_LAUNCHER", "direct")
    launches = []
    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.subprocess.Popen",
        lambda command, **kwargs: launches.append((command, kwargs)),
    )
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    payload = {"id": "one-job", "days": 30}
    first = start_job(tmp_path, payload)
    terminal = {
        **first,
        "state": "completed",
        "backtest_completed": True,
        "requested_work_completed": True,
    }
    write_json(tmp_path / "data/research/one-job/status.json", terminal)
    write_json(tmp_path / "data/research/latest.json", terminal)

    second = start_job(tmp_path, payload)

    assert second == terminal
    assert len(launches) == 1
    command, options = launches[0]
    assert command[1] == str(tmp_path / "scripts/run_research_job.py")
    assert options["env"]["ENABLE_LIVE"] == "false"
    assert options["env"]["ORDERS__ENABLE_LIVE"] == "false"
    assert options["env"]["EXECUTION_MODE"] == "SHADOW"
    assert options["pass_fds"]
    assert first["launch_attempt"] == 1
    assert first["backtest_completed"] is False
    assert __import__("os").environ["EXECUTION_MODE"] == "LIVE"


def test_lightsail_launcher_defaults_to_systemd_without_bootstrap_env(monkeypatch):
    from nifty_scalper_bot.ops.research_jobs import _launcher_mode

    monkeypatch.delenv("BOT_RESEARCH_LAUNCHER", raising=False)
    monkeypatch.setenv("DEPLOYMENT_PLATFORM", "aws_lightsail")

    assert _launcher_mode() == "systemd"


def test_lightsail_launcher_cannot_regress_to_direct_child(monkeypatch):
    from nifty_scalper_bot.ops.research_jobs import _launcher_mode

    monkeypatch.setenv("BOT_RESEARCH_LAUNCHER", "direct")
    monkeypatch.setenv("DEPLOYMENT_PLATFORM", "aws_lightsail")

    assert _launcher_mode() == "systemd"


def test_non_lightsail_launcher_keeps_direct_default(monkeypatch):
    from nifty_scalper_bot.ops.research_jobs import _launcher_mode

    monkeypatch.delenv("BOT_RESEARCH_LAUNCHER", raising=False)
    monkeypatch.delenv("DEPLOYMENT_PLATFORM", raising=False)

    assert _launcher_mode() == "direct"


def test_systemd_launcher_uses_independent_transient_service(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from nifty_scalper_bot.ops.research_jobs import start_job

    calls = []
    monkeypatch.setenv("BOT_RESEARCH_LAUNCHER", "systemd")
    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs._current_revision",
        lambda _root: "abc123def456",
    )

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if command[0] == "systemctl":
            return SimpleNamespace(
                returncode=0,
                stdout="LoadState=not-found\nActiveState=inactive\n",
                stderr="",
            )
        if command[:3] == ["sudo", "-n", "systemd-run"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(command)

    monkeypatch.setattr("nifty_scalper_bot.ops.research_jobs.subprocess.run", run)
    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.subprocess.Popen",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("systemd mode must not spawn an admin child")
        ),
    )

    result = start_job(
        tmp_path,
        {"id": "systemd-job", "days": 30, "mode": "components"},
    )

    assert result["state"] == "queued"
    assert result["launcher"] == "systemd"
    assert result["worker_unit"] == "niftybot-research-worker.service"
    assert result["launch_revision"] == "abc123def456"
    systemd_prefix = ["sudo", "-n", "systemd-run"]
    launch = next(command for command, _ in calls if command[:3] == systemd_prefix)
    assert "--unit=niftybot-research-worker.service" in launch
    assert "--collect" in launch
    assert "--service-type=exec" in launch
    assert "--property=RuntimeMaxSec=3900s" in launch
    assert "--property=CPUWeight=5" in launch
    assert "--property=IOWeight=10" in launch
    assert "--property=OOMScoreAdjust=500" in launch
    assert "--setenv=ENABLE_LIVE=false" in launch
    assert "--setenv=ORDERS__ENABLE_LIVE=false" in launch
    assert "--setenv=EXECUTION_MODE=SHADOW" in launch
    assert str(tmp_path / "scripts/run_research_job.py") in launch


def test_systemd_active_worker_keeps_same_nonterminal_job_live(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from nifty_scalper_bot.ops.research_jobs import start_job, write_json

    monkeypatch.setenv("BOT_RESEARCH_LAUNCHER", "systemd")
    payload = {"id": "live-job", "days": 30, "mode": "components"}
    existing = {
        "id": "live-job",
        "days": 30,
        "mode": "components",
        "state": "collecting",
        "stage": "history",
        "backtest_completed": False,
        "component_backtest_completed": False,
        "runtime_replay_completed": False,
        "requested_work_completed": False,
        "launch_attempt": 1,
        "launcher": "systemd",
        "worker_unit": "niftybot-research-worker.service",
    }
    write_json(tmp_path / "data/research/live-job/status.json", existing)
    write_json(tmp_path / "data/research/latest.json", existing)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert command[0] == "systemctl"
        return SimpleNamespace(
            returncode=0,
            stdout="LoadState=loaded\nActiveState=active\n",
            stderr="",
        )

    monkeypatch.setattr("nifty_scalper_bot.ops.research_jobs.subprocess.run", run)

    result = start_job(tmp_path, payload)

    assert result == existing
    assert all(command[:3] != ["sudo", "-n", "systemd-run"] for command in calls)


def test_systemd_active_worker_rejects_overlapping_request(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from nifty_scalper_bot.ops.research_jobs import start_job

    monkeypatch.setenv("BOT_RESEARCH_LAUNCHER", "systemd")
    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.subprocess.run",
        lambda command, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="LoadState=loaded\nActiveState=activating\n",
            stderr="",
        ),
    )

    result = start_job(tmp_path, {"id": "second-systemd-job", "mode": "components"})

    assert result["state"] == "busy"
    assert result["worker_unit"] == "niftybot-research-worker.service"
    assert not (tmp_path / "data/research/second-systemd-job").exists()


def test_systemd_launcher_state_failure_fails_closed(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from nifty_scalper_bot.ops.research_jobs import read_status, start_job

    monkeypatch.setenv("BOT_RESEARCH_LAUNCHER", "systemd")
    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.subprocess.run",
        lambda command, **kwargs: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="private host detail",
        ),
    )

    result = start_job(tmp_path, {"id": "systemd-unavailable", "mode": "components"})

    assert result["state"] == "failed"
    assert result["error_code"] == "research_launcher_state_unavailable"
    assert "private host detail" not in json.dumps(result)
    assert read_status(tmp_path) == result


@pytest.mark.parametrize("stale_state", ["queued", "collecting"])
def test_stale_nonterminal_job_fails_closed_without_relaunch(
    tmp_path, monkeypatch, stale_state
):
    from nifty_scalper_bot.ops.research_jobs import start_job, write_json

    monkeypatch.delenv("DEPLOYMENT_PLATFORM", raising=False)
    monkeypatch.setenv("BOT_RESEARCH_LAUNCHER", "direct")
    payload = {"id": "stale-job", "days": 30, "mode": "components"}
    stale = {
        "id": "stale-job",
        "days": 30,
        "mode": "components",
        "start": "2026-09-07",
        "end": "2026-10-06",
        "state": stale_state,
        "stage": "history",
        "backtest_completed": False,
        "component_backtest_completed": False,
        "runtime_replay_completed": False,
        "requested_work_completed": False,
        "launch_attempt": 1,
    }
    status_file = tmp_path / "data/research/stale-job/status.json"
    write_json(status_file, stale)
    write_json(tmp_path / "data/research/latest.json", stale)
    launches = []
    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.subprocess.Popen",
        lambda command, **kwargs: launches.append((command, kwargs)),
    )

    result = start_job(tmp_path, payload)

    assert launches == []
    assert result["state"] == "failed"
    assert result["error_type"] == "WorkerExitedWithoutResult"
    assert result["error_code"] == "stale_research_worker"
    assert result["stale_state"] == stale_state
    assert result["launch_attempt"] == 1
    persisted = json.loads(status_file.read_text())
    assert persisted == result
    assert json.loads((tmp_path / "data/research/latest.json").read_text()) == result


def test_reused_request_id_with_different_definition_is_rejected(tmp_path):
    from nifty_scalper_bot.ops.research_jobs import start_job, write_json

    existing = {
        "id": "immutable-job",
        "days": 30,
        "mode": "components",
        "state": "completed",
        "backtest_completed": True,
    }
    write_json(tmp_path / "data/research/immutable-job/status.json", existing)

    with pytest.raises(ValueError, match="research_request_id_conflict"):
        start_job(
            tmp_path,
            {"id": "immutable-job", "days": 14, "mode": "components"},
        )


def test_overlapping_job_is_rejected(tmp_path):
    import fcntl

    from nifty_scalper_bot.ops.research_jobs import start_job

    directory = tmp_path / "data/research"
    directory.mkdir(parents=True)
    with (directory / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert start_job(tmp_path, {"id": "second"})["state"] == "busy"
    assert not (directory / "second").exists()


def test_failed_launch_is_explicit_without_secret_exception_text(tmp_path, monkeypatch):
    from nifty_scalper_bot.ops.research_jobs import read_status, start_job

    monkeypatch.delenv("DEPLOYMENT_PLATFORM", raising=False)
    monkeypatch.setenv("BOT_RESEARCH_LAUNCHER", "direct")

    def fail(*args, **kwargs):
        raise OSError("SECRET_TOKEN")

    monkeypatch.setattr("nifty_scalper_bot.ops.research_jobs.subprocess.Popen", fail)
    assert start_job(tmp_path, {"id": "failed-job"})["state"] == "failed"
    status = read_status(tmp_path)
    assert status["error_type"] == "OSError"
    assert "SECRET_TOKEN" not in json.dumps(status)
    assert status["backtest_completed"] is False


def test_dashboard_rejects_cross_site_start(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from nifty_scalper_bot import admin_dashboard

    monkeypatch.setattr(admin_dashboard, "APP_DIR", tmp_path)
    app = FastAPI()
    app.include_router(admin_dashboard.router)
    client = TestClient(app)
    response = client.post(
        "/admin/research/start", headers={"origin": "https://attacker.invalid"}
    )
    assert response.status_code == 403
    assert not (tmp_path / "data/research").exists()
    assert client.get("/admin/research/status").json()["state"] == "not_requested"


def test_admin_manifest_poll_launches_exact_fixed_request(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from nifty_scalper_bot import admin_dashboard
    from nifty_scalper_bot.ops import research_jobs

    manifest = tmp_path / "deploy/research_request.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps({"id": "manifest-job", "days": 14, "mode": "components"}),
        encoding="utf-8",
    )
    launched = []

    def launch(root, payload, **kwargs):
        launched.append((root, payload, kwargs))
        return {
            "id": payload["id"],
            "state": "queued",
            "backtest_completed": False,
        }

    monkeypatch.setattr(admin_dashboard, "APP_DIR", tmp_path)
    monkeypatch.setattr(research_jobs, "start_job", launch)
    app = FastAPI()
    app.include_router(admin_dashboard.router)
    client = TestClient(app)

    response = client.post(
        "/admin/research/poll-manifest",
        headers={"origin": "http://testserver"},
    )

    assert response.status_code == 202
    assert launched == [
        (
            tmp_path,
            {"id": "manifest-job", "days": 14, "mode": "components"},
            {},
        )
    ]


def test_admin_research_report_exposes_vwap_comparison(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from nifty_scalper_bot import admin_dashboard
    from nifty_scalper_bot.ops.research_jobs import write_json

    monkeypatch.setattr(admin_dashboard, "APP_DIR", tmp_path)
    status = {
        "id": "report-job",
        "days": 30,
        "mode": "components",
        "state": "completed",
        "backtest_completed": True,
    }
    write_json(tmp_path / "data/research/latest.json", status)
    write_json(
        tmp_path / "data/research/report-job/vwap_comparison.json",
        {
            "scope": "bounded_vwap_active_contract_component_comparison",
            "selection": {"promotion_eligible": False},
        },
    )
    app = FastAPI()
    app.include_router(admin_dashboard.router)
    client = TestClient(app)

    response = client.get("/admin/research/report")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"]["id"] == "report-job"
    assert payload["vwap_comparison"]["selection"]["promotion_eligible"] is False


@pytest.mark.parametrize("ledger_error", [False, True])
@pytest.mark.parametrize("retained_sessions", [0, 5, 7])
def test_worker_completes_component_research_without_claiming_live_parity(
    tmp_path, monkeypatch, ledger_error, retained_sessions
):
    import io
    from types import SimpleNamespace

    from scripts import run_research_job as worker

    class ReadOnlyBroker:
        def instruments(self, exchange):
            return [
                {
                    "exchange": "NFO",
                    "name": "NIFTY",
                    "tradingsymbol": "NIFTY26OCTFUT",
                    "instrument_type": "FUT",
                    "expiry": "2026-10-27",
                }
            ]

        def close(self):
            pass

    captures = []
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(
        worker,
        "urlopen",
        lambda *args, **kwargs: io.StringIO(
            '{"selected":{"ce":"NFO:CE","pe":"NFO:PE"}}'
        ),
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.data.rest.zerodha_client.ZerodhaKiteClient",
        ReadOnlyBroker,
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.instruments.active_contracts.resolve_active_nifty_future_from_instruments",
        lambda rows: SimpleNamespace(symbol="NFO:NIFTY26OCTFUT"),
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.config.paths.get_data_dir", lambda: tmp_path / "no-ledger"
    )

    def collect(client, symbols, start, end, outdir, **kwargs):
        captures.append((symbols, start, end))
        return {"saved_requests": 4, "empty_requests": [], "failed_requests": []}

    monkeypatch.setattr("scripts.archive_kite_history.archive_history", collect)
    if retained_sessions:
        retained_dates = [
            "2026-09-29",
            "2026-09-30",
            "2026-10-01",
            "2026-10-05",
            "2026-10-06",
            "2026-10-07",
            "2026-10-08",
        ][:retained_sessions]
        monkeypatch.setattr(
            "scripts.archive_kite_history.historical_cache_inventory",
            lambda *args, **kwargs: {
                "promotion_eligible": False,
                "valid_cached_files": 14,
                "corrupt_or_untrusted_files": 1,
                "synchronized_contract_minutes": 165978,
                "staged_session_dates": retained_dates,
                "orb_opening_range_ready_staged_session_dates": retained_dates[:1],
                "orb_opening_range_incomplete_staged_session_dates": retained_dates[1:],
                "orb_opening_range_missing_futures_minutes": {
                    day: 0 if index == 0 else 15
                    for index, day in enumerate(retained_dates)
                },
                "staging_rejections": {"2026-09-28": "historical_spot_unavailable"},
            },
        )
    else:
        retained_dates = []
    mock_research_calls = []

    def mock_research(directory):
        mock_research_calls.append(directory)
        return {
            "scope": "active_contract_strategy_components",
            "evidence_label": "RESEARCH_CANDIDATE",
            "coverage": {},
            "scenarios": [
                {
                    "slippage_bps_per_side": 10.0,
                    "strategies": {
                        "ORBPro": {
                            "metrics": {"trade_count": 1, "net_pnl": 12.5},
                            "data_quality": {"unresolved_exit_count": 2},
                            "entry_funnel": {"signals_emitted": 3},
                        }
                    },
                }
            ],
        }

    monkeypatch.setattr(
        "nifty_scalper_bot.backtesting.strategy_research.run_archived_research",
        mock_research,
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.backtesting.strategy_research.run_orb_comparison",
        lambda directory: {
            "candidates": [],
            "selection": {"promotion_eligible": False},
        },
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.backtesting.strategy_research.run_vwap_comparison",
        lambda directory: {
            "candidates": [],
            "selection": {"promotion_eligible": False},
        },
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.backtesting.strategy_research.run_entry_confirmation_comparison",
        lambda directory: {
            "scope": "paired_three_strategy_entry_confirmation_component_ablation",
            "candidate_count": 3,
            "candidates": [],
            "selection": {"promotion_eligible": False},
        },
    )

    def blocked_runtime(root, request):
        in_progress = json.loads(
            (tmp_path / "data/research/real-job/status.json").read_text()
        )
        assert in_progress["state"] == "collecting"
        assert in_progress["stage"] == "runtime_replay"
        assert in_progress["component_backtest_completed"] is True
        assert in_progress["requested_work_completed"] is False
        return {
            "scope": "production_composition_recorded_feed_replay",
            "state": "blocked",
            "completed_sessions": 0,
            "failed_sessions": 0,
            "available_sessions_fully_processed": False,
        }

    monkeypatch.setattr(worker, "run_recorded_replays", blocked_runtime)
    if ledger_error:
        journal = tmp_path / "no-ledger/trades.db"
        journal.parent.mkdir()
        journal.touch()
        monkeypatch.setattr(
            "scripts.reporting.analyze_completed_trades.load_trade_ledger_rows",
            lambda path: [],
        )

        def reject_costs(*args, **kwargs):
            raise ValueError(
                "broker-calculated costs required for canonical research "
                "dataset: private-id"
            )

        monkeypatch.setattr(
            "scripts.reporting.analyze_completed_trades.build_analysis", reject_costs
        )
    request = validate_request({"id": "real-job"}, today=date(2026, 10, 2))
    result = worker.run_worker(request, tmp_path / "empty.env")
    assert captures[0][0] == ["NSE:NIFTY 50", "NFO:NIFTY26OCTFUT", "NFO:CE", "NFO:PE"]
    assert result["historical_contract_selection"] == {
        "scope": "current_master_only_not_past_point_in_time_universe",
        "research_option_cap": 32,
        "option_symbols_requested": 2,
        "expired_contracts_recovered": False,
        "historical_quote_depth_available": False,
        "live_basket_cap_unchanged": True,
    }
    assert result["state"] == "partial"
    assert result["backtest_completed"] is True
    assert result["component_backtest_completed"] is True
    assert result["requested_work_completed"] is False
    assert result["runtime_replay_completed"] is False
    assert result["runtime_replay"]["state"] == "blocked"
    assert result["orb_comparison"]["selection"]["promotion_eligible"] is False
    assert (tmp_path / "data/research/real-job/orb_comparison.json").is_file()
    assert result["vwap_comparison"]["selection"]["promotion_eligible"] is False
    assert (tmp_path / "data/research/real-job/vwap_comparison.json").is_file()
    assert result["entry_confirmation_comparison"]["candidate_count"] == 3
    assert (
        result["entry_confirmation_comparison"]["selection"]["promotion_eligible"]
        is False
    )
    comparison_path = (
        tmp_path / "data/research/real-job/entry_confirmation_comparison.json"
    )
    assert comparison_path.is_file()
    assert result["live_equivalent"] is False
    assert result["historical_synchronized_contract_minutes"] == (
        165978 if retained_sessions else 0
    )
    assert result["retained_cache_coverage"]["staged_session_dates"] == retained_dates
    assert (
        result["retained_cache_coverage"][
            "orb_opening_range_ready_staged_session_dates"
        ]
        == retained_dates[:1]
    )
    assert (
        result["retained_cache_coverage"][
            "orb_opening_range_incomplete_staged_session_dates"
        ]
        == retained_dates[1:]
    )
    assert result["retained_cache_coverage"]["promotion_eligible"] is False
    assert result["retained_cache_coverage"][
        "orb_opening_range_missing_futures_minutes"
    ] == {day: 0 if index == 0 else 15 for index, day in enumerate(retained_dates)}
    assert len(result["retained_session_research"]) == min(5, retained_sessions)
    assert result["retained_session_research_deferred"] == max(0, retained_sessions - 5)
    assert len(mock_research_calls) == 1 + min(5, retained_sessions)
    for session in result["retained_session_research"]:
        assert session["promotion_eligible"] is False
        assert session["orb_opening_range_complete"] is (
            session["session_date"] == retained_dates[0]
        )
        assert session["orb_opening_range_missing_futures_minutes"] == (
            0 if session["orb_opening_range_complete"] else 15
        )
        assert session["scenarios"][0]["strategies"]["ORBPro"] == {
            "signals_emitted": 3,
            "resolved_trades": 1,
            "unresolved_trades": 2,
            "modeled_net_pnl": 12.5,
        }
        saved = tmp_path / "data/research/real-job" / session["report"]
        assert saved.is_file()
        recorded = json.loads(saved.read_text())
        assert recorded["promotion_eligible"] is False
        assert (
            recorded["orb_opening_range_complete"]
            is session["orb_opening_range_complete"]
        )
        assert (
            recorded["orb_opening_range_missing_futures_minutes"]
            == session["orb_opening_range_missing_futures_minutes"]
        )
    inventory_file = tmp_path / "data/research/real-job/historical_cache_inventory.json"
    assert inventory_file.is_file()
    assert json.loads(inventory_file.read_text())["promotion_eligible"] is False
    assert result["backtest_scope"] == "active_contract_strategy_components"
    assert (tmp_path / "data/research/real-job/strategy_bar_research.json").is_file()
    if ledger_error:
        assert result["ledger_analysis_blocker"] == "ledger_requires_verified_costs"
        assert result["coverage"]["saved_requests"] == 4
        assert "private-id" not in json.dumps(result)


@pytest.mark.parametrize(
    ("mode", "expected_timeout"),
    [("all", 5400), ("components", 3900), ("runtime", 1800)],
)
def test_updater_waits_with_mode_aware_budget(
    tmp_path, monkeypatch, mode, expected_timeout
):
    from nifty_scalper_bot.ops.research_jobs import start_job, write_json

    monkeypatch.delenv("DEPLOYMENT_PLATFORM", raising=False)
    monkeypatch.setenv("BOT_RESEARCH_LAUNCHER", "direct")
    waited = []

    class Worker:
        def wait(self, timeout):
            waited.append(timeout)
            status = {
                "id": "oneshot",
                "mode": mode,
                "state": "blocked",
                "backtest_completed": False,
            }
            write_json(tmp_path / "data/research/oneshot/status.json", status)
            write_json(tmp_path / "data/research/latest.json", status)
            return 0

    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.subprocess.Popen",
        lambda *args, **kwargs: Worker(),
    )
    result = start_job(tmp_path, {"id": "oneshot", "mode": mode}, wait=True)
    assert waited == [expected_timeout]
    assert result["state"] == "blocked"


@pytest.mark.parametrize("timeout", [True, False])
def test_updater_records_worker_timeout_or_unexpected_exit(
    tmp_path, monkeypatch, timeout
):
    import subprocess

    from nifty_scalper_bot.ops.research_jobs import start_job, write_json

    monkeypatch.delenv("DEPLOYMENT_PLATFORM", raising=False)
    monkeypatch.setenv("BOT_RESEARCH_LAUNCHER", "direct")
    killed = []

    class Worker:
        def wait(self, timeout=None):
            if timeout is not None and globals_timeout:
                progress = {
                    "id": "dead-worker",
                    "mode": "all",
                    "state": "collecting",
                    "stage": "runtime_replay",
                    "backtest_completed": True,
                    "completed_trade_analysis": "completed_trade_analysis.json",
                }
                write_json(
                    tmp_path / "data/research/dead-worker/status.json",
                    progress,
                )
                write_json(tmp_path / "data/research/latest.json", progress)
                raise subprocess.TimeoutExpired("fixed-worker", timeout)
            return 1

        def kill(self):
            killed.append(True)

    globals_timeout = timeout
    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.subprocess.Popen",
        lambda *args, **kwargs: Worker(),
    )
    result = start_job(tmp_path, {"id": "dead-worker"}, wait=True)
    assert result["state"] == "failed"
    assert result["error_type"] == (
        "WorkerTimeout" if timeout else "WorkerExitedWithoutResult"
    )
    assert bool(killed) is timeout
    if timeout:
        assert result["timed_out_stage"] == "runtime_replay"
        assert result["worker_timeout_seconds"] == 5400
        assert result["completed_trade_analysis"] == "completed_trade_analysis.json"


def test_timeout_terminates_research_process_group(monkeypatch):
    import signal
    import subprocess

    from nifty_scalper_bot.ops.research_jobs import _terminate_worker

    signals = []

    class Worker:
        pid = 4321

        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("research-worker", timeout)
            return 0

        def kill(self):
            raise AssertionError("process-group cleanup should be used")

    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.os.killpg",
        lambda pid, sig: signals.append((pid, sig)),
    )

    _terminate_worker(Worker())

    assert signals == [(4321, signal.SIGTERM), (4321, signal.SIGKILL)]


def test_worker_waits_for_startup_basket_and_redacts_unknown_errors(monkeypatch):
    import io

    from scripts import run_research_job as worker

    responses = iter(
        [OSError("secret auth detail"), {}, {"ce": "NFO:CE", "pe": "NFO:PE"}]
    )
    pauses = []

    def status(*args, **kwargs):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return io.StringIO(json.dumps({"selected": response}))

    monkeypatch.setattr(worker, "urlopen", status)
    monkeypatch.setattr(worker.time, "sleep", pauses.append)
    assert worker.load_active_basket()["ce"] == "NFO:CE"
    assert pauses == [2, 2]
    assert (
        worker.safe_error_code(ValueError("secret auth detail")) == "validation_failed"
    )
    assert (
        worker.safe_error_code(
            ValueError(
                "broker-calculated costs required for canonical research "
                "dataset: private-id"
            )
        )
        == "ledger_requires_verified_costs"
    )
    assert (
        worker.safe_error_code(
            ValueError(
                "Zerodha authentication invalid: Incorrect api_key or access_token"
            )
        )
        == "broker_authentication_invalid"
    )


def test_recorded_replay_budget_exhaustion_is_partial_not_completed(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from nifty_scalper_bot.ops.research_jobs import run_recorded_replays

    archive = tmp_path / "data/replay_archive"
    archive.mkdir(parents=True)
    for day in ("2026-09-30", "2026-10-01"):
        (archive / f"{day}.jsonl").write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(
        "nifty_scalper_bot.config.paths.get_data_dir", lambda: tmp_path / "data"
    )
    # This test targets deadline bookkeeping, not archive parsing.
    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.partition_replay_runs",
        lambda path, destination, **kwargs: [
            ("0123456789abcdef0123456789abcdef", path)
        ],
    )
    clock = iter([0.0, 1.0, 2.0, 3.0, 1501.0])
    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.time.monotonic",
        lambda: next(clock),
    )

    def replay(command, **kwargs):
        assert kwargs["timeout"] == 1497.0
        assert float(command[command.index("--budget-seconds") + 1]) == 1467.0
        output = Path(command[command.index("--output") + 1])
        (output / "paired-comparison.json").write_text(
            json.dumps({"state": "MODELED_COMPARISON_ONLY", "stress": []}),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0)

    from pathlib import Path

    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.subprocess.run",
        replay,
    )
    request = validate_request(
        {"id": "budgeted", "mode": "runtime", "days": 2},
        today=date(2026, 10, 2),
    )

    report = run_recorded_replays(tmp_path, request)

    assert report["state"] == "partial"
    assert report["budget_exhausted"] is True
    assert report["completed_sessions"] == 1
    assert report["failed_sessions"] == 0
    assert report["available_sessions_fully_processed"] is False
    assert report["deferred_from"] == "2026-10-01"


def test_runtime_mode_is_bounded_and_requires_no_operator_login(tmp_path, monkeypatch):
    from scripts import run_research_job as worker

    from nifty_scalper_bot.ops.research_jobs import run_recorded_replays

    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(
        "nifty_scalper_bot.config.paths.get_data_dir", lambda: tmp_path / "data"
    )
    request = validate_request(
        {"id": "offline", "mode": "runtime", "days": 2}, today=date(2026, 10, 2)
    )
    result = worker.run_worker(request, None)
    assert result["state"] == "blocked"
    assert result["runtime_replay"]["blocker"] == "recorded_live_feed_unavailable"
    assert result["backtest_completed"] is False
    assert run_recorded_replays(tmp_path, request)["missing_dates"] == [
        "2026-09-30",
        "2026-10-01",
    ]
    with pytest.raises(ValueError):
        validate_request({"id": "bad", "mode": "shell"})


@pytest.mark.parametrize(
    ("profile", "flag", "error"),
    [
        (
            "paired_local_range",
            "--compare-local-range",
            "local_range_requires_pinned_epoch_selection",
        ),
        (
            "paired_directional_volatile",
            "--compare-directional-volatile",
            "directional_volatile_requires_pinned_epoch_selection",
        ),
        (
            "paired_vwap_adaptive_distance",
            "--compare-vwap-adaptive-distance",
            "vwap_distance_requires_pinned_epoch_selection",
        ),
        (
            "paired_vwap_local_anchor",
            "--compare-vwap-local-anchor",
            "vwap_local_anchor_requires_pinned_epoch_selection",
        ),
        (
            "paired_ofi_recovery",
            "--compare-ofi-recovery",
            "ofi_recovery_requires_pinned_epoch_selection",
        ),
    ],
)
def test_paired_entry_request_reuses_verified_epoch_worker(
    tmp_path, monkeypatch, profile, flag, error
):
    from pathlib import Path
    from types import SimpleNamespace

    from nifty_scalper_bot.infra.market_research_report import (
        runtime_research_log_lines,
    )
    from nifty_scalper_bot.ops.research_jobs import run_recorded_replays

    payload = {
        "id": "local-range-test",
        "mode": "runtime",
        "days": 1,
        "session_date": "2026-09-30",
        "profile": profile,
        "epoch_indexes": [2],
    }
    request = validate_request(payload, today=date(2026, 10, 1))
    with pytest.raises(ValueError, match=error):
        validate_request(
            {key: val for key, val in payload.items() if key != "epoch_indexes"},
            today=date(2026, 10, 1),
        )
    archive = tmp_path / "data/replay_archive"
    archive.mkdir(parents=True)
    session = archive / "2026-09-30.jsonl"
    session.write_text("{}\n")
    monkeypatch.setattr(
        "nifty_scalper_bot.config.paths.get_data_dir", lambda: tmp_path / "data"
    )
    shard = tmp_path / "epoch-02" / session.name

    def partition(path, destination, *, unavailable, epoch_indexes):
        assert path == session and epoch_indexes == [2]
        return [("0123456789abcdef0123456789abcdef", shard)]

    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.partition_replay_runs", partition
    )

    def compare(command, *, env, **_kwargs):
        assert flag in command
        assert command[command.index("--regime-profile") + 1] == "captured"
        assert "--compare-adaptive" not in command
        assert command[command.index("--stress-bps") + 1] == "25"
        assert command[command.index("--session") + 1] == str(shard)
        assert env["ALLOW_NETWORK"] == env["ALLOW_REAL_BROKER"] == "false"
        out = Path(command[command.index("--output") + 1])
        (out / "paired-comparison.json").write_text(
            json.dumps(
                {
                    "state": "MODELED_COMPARISON_ONLY",
                    "archive_sha256": "verified_sha",
                    "stress": [
                        {
                            "state": "MODELED_NO_ENTRIES",
                            "candidate_entry_count": 0,
                            "archive_sha256": "verified_sha",
                            "observed_selected_context_available": True,
                            "net_delta": None,
                            "raw_quote": "must-not-export",
                        }
                    ],
                }
            )
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("nifty_scalper_bot.ops.research_jobs.subprocess.run", compare)
    report = run_recorded_replays(tmp_path, request)
    assert report["requested_epochs_fully_processed"] is True
    header, row = runtime_research_log_lines({**request, "runtime_replay": report})
    assert json.loads(header.split(" ", 1)[1])["profile"] == profile
    exported = json.loads(row.split(" ", 1)[1])
    assert exported["epoch_index"] == 2
    assert exported["archive_sha256"] == "verified_sha"
    assert exported["stress"][0]["candidate_entry_count"] == 0
    assert "raw_quote" not in exported["stress"][0]


@pytest.mark.parametrize("timeout", [False, True])
def test_recorded_replay_exposes_sanitized_child_failure_in_status(
    tmp_path, monkeypatch, timeout
):
    from pathlib import Path
    from types import SimpleNamespace

    from nifty_scalper_bot.infra.market_research_report import (
        runtime_research_log_lines,
    )
    from nifty_scalper_bot.ops.research_jobs import run_recorded_replays

    archive = tmp_path / "data/replay_archive"
    archive.mkdir(parents=True)
    session = archive / "2026-09-30.jsonl"
    session.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(
        "nifty_scalper_bot.config.paths.get_data_dir", lambda: tmp_path / "data"
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.partition_replay_runs",
        lambda path, destination, **kwargs: [
            ("0123456789abcdef0123456789abcdef", path)
        ],
    )

    def failed_replay(command, **kwargs):
        del kwargs
        output = Path(command[command.index("--output") + 1])
        (output / "paired-comparison.json").write_text(
            json.dumps(
                {
                    "state": "BLOCKED",
                    "blocker": (
                        "paired_replay_worker_timeout"
                        if timeout
                        else "paired_replay_worker_failed"
                    ),
                    "timeout_scope": "scenario_budget" if timeout else None,
                    "timeout_seconds": 600 if timeout else None,
                    "worker_error_code": (
                        None if timeout else "replay_session_incomplete"
                    ),
                    "failed_scenario": {
                        "policy": "baseline",
                        "slippage_bps": 10,
                    },
                    "stress": [],
                }
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.subprocess.run", failed_replay
    )
    request = validate_request(
        {"id": "worker-diagnosis", "mode": "runtime", "days": 1},
        today=date(2026, 10, 1),
    )
    report = run_recorded_replays(tmp_path, request)
    assert report["state"] == "blocked"
    assert report["completed_sessions"] == 0
    assert report["failed_sessions"] == 1
    failure = report["sessions"][0]
    _, line = runtime_research_log_lines({**request, "runtime_replay": report})
    exported = json.loads(line.split(" ", 1)[1])
    assert exported["failed_policy"] == "baseline"
    assert exported["failed_stress_bps"] == 10
    if timeout:
        assert exported["error_code"] == "paired_replay_worker_timeout"
        assert exported["timeout_scope"] == "scenario_budget"
        assert exported["timeout_seconds"] == 600
        return
    assert failure["error_code"] == "paired_replay_worker_failed"
    assert failure["worker_error_code"] == "replay_session_incomplete"
    assert failure["failed_scenario"] == {
        "policy": "baseline",
        "slippage_bps": 10,
    }


@pytest.mark.parametrize("portfolio_preserved", [False, True])
def test_strict_recorded_baseline_requires_captured_portfolio(
    tmp_path, monkeypatch, portfolio_preserved
):
    from types import SimpleNamespace

    from nifty_scalper_bot.ops.research_jobs import _run_captured_baseline_stress

    tape = tmp_path / "tape.jsonl"
    tape.write_text("{}\n")
    monkeypatch.setattr(
        "nifty_scalper_bot.storage.replay_archive.archive_fingerprint",
        lambda _: "a" * 64,
    )
    monkeypatch.setattr("nifty_scalper_bot.ops.research_jobs.time.monotonic", lambda: 0)

    def replay(command, **kwargs):
        assert "--preserve-captured-portfolio" in command
        output = Path(command[command.index("--output") + 1])
        (output / "report.json").write_text(
            json.dumps(
                {
                    "archive_sha256": "a" * 64,
                    "slippage_bps_per_side": 25,
                    "captured_portfolio_preserved": portfolio_preserved,
                    "runner_status": {
                        "completed_strategy_evaluations_total": {"VWAPPro": 1}
                    },
                    "orders": [],
                    "positions": [],
                    "modeled_account": {},
                }
            )
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("nifty_scalper_bot.ops.research_jobs.subprocess.run", replay)
    result = _run_captured_baseline_stress(
        tmp_path,
        tape,
        tmp_path / "output",
        {},
        Path("python"),
        100,
        slippage_scenarios=(25,),
        preserve_captured_portfolio=True,
    )
    assert result["state"] == ("completed" if portfolio_preserved else "failed")
    assert bool(result["slippage_stress"]) is portfolio_preserved


@pytest.mark.parametrize(
    "profile", ["paired_local_range", "paired_vwap_adaptive_distance"]
)
def test_paired_budget_reserves_both_epochs_before_market(profile):
    from datetime import datetime

    from nifty_scalper_bot.ops import research_jobs as jobs

    request = {"mode": "runtime", "profile": profile, "epoch_indexes": [3, 4]}
    assert jobs._worker_wait_timeout_seconds(request) == 14700
    late = datetime(2026, 12, 22, 2, 5, tzinfo=jobs.IST)
    with pytest.raises(ValueError, match="insufficient_offmarket_budget"):
        jobs._require_research_offmarket(late, request, label="paired_replay")
    request["epoch_indexes"] = [3]
    assert jobs._worker_wait_timeout_seconds(request) == 7500
    assert jobs._runtime_budget_seconds(request, per_epoch=True) == 7200
    jobs._require_research_offmarket(late, request, label="paired_replay")


def test_retained_epoch_report_recovers_timely_details_and_complete_cost_sums(tmp_path):
    from datetime import datetime, timedelta

    from nifty_scalper_bot.infra.market_research_report import (
        runtime_research_log_lines,
    )
    from nifty_scalper_bot.ops.research_jobs import read_status, write_json

    start = datetime.fromisoformat("2026-12-21T09:15:00+05:30")
    digest = "a" * 64
    request_id = "research-test-market-first"
    folder = tmp_path / "data/research" / request_id
    folder.mkdir(parents=True)

    def opportunity(minute, delayed, net=None):
        decision = start + timedelta(minutes=minute)
        observed = decision + timedelta(seconds=120 if delayed else 5)
        return {
            "decision_at": decision.isoformat(),
            "first_observed_at": observed.isoformat(),
            "capture_delay_seconds": 120 if delayed else 5,
            "discovery_source": "snapshot" if delayed else "ws_minute",
            "families": ["range_reversal"],
            "side": "CE",
            "underlying": {"first_barrier": "stop_first"},
            "journal_family_side_time_match": False,
            "quote_status": (
                "snapshot_discovery_delayed"
                if delayed
                else (
                    "observed_full_lot_markout_not_fill"
                    if net is not None
                    else "selection_rotated"
                )
            ),
            **(
                {"costs": {"25": {"net_rupees": net}, "50": {"net_rupees": net - 10}}}
                if net is not None
                else {}
            ),
            "raw_quote": "PRIVATE",
        }

    def epoch(index, timely, nets):
        rows = [opportunity(i, True) for i in range(40)] + [
            opportunity(40 + index * 50 + i, False, nets[i] if i < len(nets) else None)
            for i in range(timely)
        ]
        counts = {
            "snapshot_discovery_delayed": 40,
            "observed_full_lot_markout_not_fill": len(nets),
            "selection_rotated": timely - len(nets),
        }
        market = {
            "quote_horizon_seconds": 300,
            "ws_minutes_evaluated": 100,
            "ws_discovered": timely,
            "available_snapshots": 1,
            "evaluated_snapshots": 1,
            "max_continuous_opening_minutes": 200,
            "detected": len(rows),
            "timely": timely,
            "journal_matched": 0,
            "target_first": 0,
            "stop_first": len(rows),
            "neither": 0,
            "target_first_without_candidate_match": 0,
            "stop_first_without_candidate_match": len(rows),
            "ambiguous_same_bar": 0,
            "missing_forward_path": 0,
            "full_lot_cost_labelled": len(nets),
            "positive_25bps": sum(n > 0 for n in nets),
            "positive_50bps": sum(n - 10 > 0 for n in nets),
            "quote_status_counts": counts,
            "opportunities": rows,
            "comparison_episodes": [],  # old cap was consumed by delayed rows
        }
        return {
            "run_id": str(index) * 32,
            "archive_sha256": str(index) * 64,
            "event_count": 200,
            "snapshot_count": 1,
            "writer_integrity_verified": True,
            "market_first": market,
        }

    epochs = [epoch(1, 3, [100, -50]), epoch(2, 34, [25] * 33)]
    status_epochs = [
        {
            **e,
            "epoch_index": i,
            "market_first": {
                k: v for k, v in e["market_first"].items() if k != "opportunities"
            },
        }
        for i, e in enumerate(epochs, 1)
    ]
    audit = {
        "session_date_ist": start.date().isoformat(),
        "source_uncompressed_sha256": digest,
        "original_epoch_count": 2,
        "original_writer_integrity_verified": True,
        "epochs": status_epochs,
    }
    status = {
        "mode": "epoch_audit",
        "id": request_id,
        "state": "completed",
        "epoch_audit_completed": True,
        "requested_work_completed": True,
        "expected_uncompressed_sha256": digest,
        "session_date": start.date().isoformat(),
        "epoch_audit_report": "epoch_audit.json",
        "epoch_audit": audit,
    }
    report = {
        **audit,
        "source_hash_pinned": True,
        "epochs": epochs,
        "status": "analysed_research_only",
        "promotion_eligible": False,
        "actual_broker_fills_verified": False,
    }
    latest = folder.parent / "latest.json"
    path = folder / "epoch_audit.json"
    write_json(latest, status)
    write_json(path, report)
    recovered = read_status(tmp_path)
    lines = runtime_research_log_lines(recovered)
    markets = [json.loads(line.split(" ", 1)[1])["market_first"] for line in lines[1:]]
    assert len(markets) == 2
    for market, total, reported, expected_sum in (
        (markets[0], 3, 3, 50.0),
        (markets[1], 34, 32, 825.0),
    ):
        assert market["comparison_episodes_scope"] == "timely_only"
        assert len(market["comparison_episodes"]) == reported
        assert market["comparison_episodes_truncated"] is (total > reported)
        assert market["delayed_discoveries"] == 40
        assert market["net_25bps_sum"] == expected_sum
        assert all(
            e["quote_status"] != "snapshot_discovery_delayed"
            for e in market["comparison_episodes"]
        )
    assert markets[0]["net_50bps_sum"] == 30.0
    assert markets[1]["net_50bps_sum"] == 495.0
    # Full detail must reconcile with the published complete cost sum.
    recovered["epoch_audit"]["epochs"][0]["market_first"]["net_25bps_sum"] = 999.0
    invalid = runtime_research_log_lines(recovered)
    assert (
        "net_25bps_sum" not in json.loads(invalid[1].split(" ", 1)[1])["market_first"]
    )
    assert "PRIVATE" not in str(recovered)
    assert json.loads(latest.read_text()) == status
    assert json.loads(path.read_text()) == report
    # An altered identity or denominator must not authorize recovered evidence.
    for bad_report in (
        {**report, "source_uncompressed_sha256": "b" * 64},
        {**report, "epochs": [{**epochs[0], "run_id": "x" * 32}, epochs[1]]},
        {
            **report,
            "epochs": [
                {
                    **epochs[0],
                    "market_first": {**epochs[0]["market_first"], "timely": 999},
                },
                epochs[1],
            ],
        },
    ):
        write_json(path, bad_report)
        bad = runtime_research_log_lines(read_status(tmp_path))
        first = json.loads(bad[1].split(" ", 1)[1])["market_first"]
        assert "net_25bps_sum" not in first
        assert "comparison_episodes_scope" not in first
