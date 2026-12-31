from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from nifty_scalper_bot.infra.daily_log_archive import DailyLogArchiver

IST = ZoneInfo("Asia/Kolkata")


def test_archive_snapshots_complete_session_and_finalizes_after_close() -> None:
    calls = []

    def read_logs(start, end):
        assert start.hour == 9 and start.minute == 15
        assert end.hour == 15 and end.minute == 30
        return "line one\nline two"

    def transport(url, payload, timeout):
        calls.append((url, payload, timeout))
        return {"ok": True}

    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        transport=transport,
        log_reader=read_logs,
    )
    result = archiver.archive_once(datetime(2026, 9, 24, 16, 0, tzinfo=IST))

    assert result == {"archived": True, "line_count": 2, "finalized": True}
    payload = calls[0][1]
    assert payload["trading_date"] == "2026-09-24"
    assert payload["finalized"] is True
    assert payload["log_text"] == "line one\nline two"


def test_archive_uses_canonical_runtime_build_sha(monkeypatch) -> None:
    calls = []
    monkeypatch.setenv("GIT_COMMIT_SHA", "abc123")

    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        transport=lambda _url, payload, _timeout: calls.append(dict(payload))
        or {"ok": True},
        log_reader=lambda _start, _end: "line one",
    )

    archiver.archive_once(datetime(2026, 9, 24, 16, 0, tzinfo=IST))

    assert calls[0]["build_sha"] == "abc123"


def test_archive_finalized_session_only_once_per_process() -> None:
    calls = []
    reads = []

    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        transport=lambda _url, payload, _timeout: calls.append(dict(payload))
        or {"ok": True},
        log_reader=lambda start, end: reads.append((start, end)) or "line one",
    )

    first = archiver.archive_once(datetime(2026, 9, 24, 16, 0, tzinfo=IST))
    second = archiver.archive_once(datetime(2026, 9, 24, 16, 5, tzinfo=IST))

    assert first["archived"] is True
    assert second == {"archived": False, "reason": "already_finalized"}
    assert len(reads) == 1
    assert len(calls) == 1


def test_archive_skips_before_market_open() -> None:
    def fail_read(*_args):
        raise AssertionError("must not read")

    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        transport=lambda *_args: {"ok": True},
        log_reader=fail_read,
    )

    result = archiver.archive_once(datetime(2026, 9, 24, 9, 0, tzinfo=IST))

    assert result == {"archived": False, "reason": "outside_session"}


def test_archive_includes_bounded_startup_audit_without_protection_claim() -> None:
    calls = []
    journal = (
        "[2026-10-23 09:49:33 IST] STARTUP_PHASE phase=create_context\n"
        "[2026-10-23 09:49:35 IST] STARTUP_WS_START_DONE phase=spot_first\n"
        "[2026-10-23 09:49:36 IST] BROKER_ORDER_RECONCILE_OK seen=2\n"
        "[2026-10-23 09:50:04 IST] RECONCILE_COMPLETE\n"
        "[2026-10-23 09:50:04 IST] STARTUP_MODE_TRANSITION "
        "from=DATA_WARMUP to=LIVE_READY\n"
        "access_token=DO_NOT_REPLICATE_IN_SUMMARY"
    )
    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        transport=lambda _url, payload, _timeout: calls.append(payload) or {"ok": True},
        log_reader=lambda _start, _end: journal,
    )
    assert (
        archiver.archive_once(datetime(2026, 10, 23, 16, 0, tzinfo=IST))["archived"]
        is True
    )
    audit = calls[0]["startup_audit"]
    assert audit["observed_startup_count"] == 1
    assert audit["startups_after_0930_count"] == 1
    assert audit["max_startup_to_ready_seconds"] == 31
    assert audit["protective_stop_verification"] == "not_established_from_log_markers"
    assert "DO_NOT_REPLICATE" not in str(audit)


def test_research_waits_for_settle_and_replicates_summary() -> None:
    calls = []
    research_calls = []

    def research(day, journal):
        research_calls.append((day, journal))
        return {
            "date_ist": day.isoformat(),
            "status": "analysed",
            "blocker": None,
            "replay_sha256": "a" * 64,
            "tradable_ws_quote_ticks": 4,
            "independent_setup_count": 0,
            "range_excursion_opportunities": [],
            "range_excursion_duplicate_observations": 0,
            "range_excursion_horizons": [],
            "sampled_observations": [],
            "sampled_strata": [],
            "structural_strata": [],
            "volume_parity": {
                "observations": 2,
                "positive_volume_matches": 2,
            },
        }

    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        log_reader=lambda _start, _end: "normal journal entry",
        transport=lambda _url, payload, _timeout: calls.append(dict(payload))
        or {"ok": True},
        research_runner=research,
    )
    before = archiver.archive_once(datetime(2026, 11, 3, 15, 31, tzinfo=IST))
    after = archiver.archive_once(datetime(2026, 11, 3, 15, 35, tzinfo=IST))
    assert before["finalized"] is False
    assert after["finalized"] is True
    assert len(research_calls) == 1
    assert "RESEARCH_SESSION_EVIDENCE " not in calls[0]["log_text"]
    assert "RESEARCH_SESSION_EVIDENCE " in calls[1]["log_text"]
    assert '"status":"analysed"' in calls[1]["log_text"]
    assert "postmarket_runner_failed" not in calls[1]["log_text"]
    assert calls[1]["build_sha"] is not None
    assert calls[1]["line_count"] == 2
    assert archiver.archive_once(datetime(2026, 11, 3, 15, 40, tzinfo=IST)) == {
        "archived": False,
        "reason": "already_finalized",
    }


def test_transient_replay_failure_retries_once_then_finalizes() -> None:
    calls = []
    research_calls = []

    def research(day, _journal):
        research_calls.append(day)
        return {
            "date_ist": day.isoformat(),
            "status": "unavailable",
            "blocker": "replay_archive_changed_between_passes",
            "replay_sha256": None,
            "independent_setup_count": 0,
            "range_excursion_opportunities": [],
            "range_excursion_duplicate_observations": 0,
            "range_excursion_horizons": [],
            "sampled_observations": [],
            "sampled_strata": [],
            "structural_strata": [],
            "volume_parity": {},
        }

    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        log_reader=lambda _start, _end: "journal",
        transport=lambda _url, payload, _timeout: calls.append(dict(payload))
        or {"ok": True},
        research_runner=research,
    )
    first = archiver.archive_once(datetime(2026, 11, 3, 15, 35, tzinfo=IST))
    second = archiver.archive_once(datetime(2026, 11, 3, 15, 40, tzinfo=IST))
    third = archiver.archive_once(datetime(2026, 11, 3, 15, 45, tzinfo=IST))
    assert first["finalized"] is False
    assert second["finalized"] is True
    assert third == {"archived": False, "reason": "already_finalized"}
    assert len(research_calls) == 2
    assert len(calls) == 2
    assert all(
        '"blocker":"replay_archive_changed_between_passes"' in call["log_text"]
        for call in calls
    )


def test_exchange_holiday_keeps_logs_without_replay_research(monkeypatch) -> None:
    from nifty_scalper_bot.infra import daily_log_archive

    calls = []
    monkeypatch.setattr(daily_log_archive, "is_exchange_holiday", lambda _day: True)

    def fail_research(*_args):
        pytest.fail("holiday must not require a trading-session tape")

    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        log_reader=lambda _start, _end: "holiday journal",
        transport=lambda _url, payload, _timeout: calls.append(dict(payload))
        or {"ok": True},
        research_runner=fail_research,
    )
    result = archiver.archive_once(datetime(2026, 11, 24, 16, 0, tzinfo=IST))
    assert result["finalized"] is True
    assert calls[0]["log_text"] == "holiday journal"


def test_finalized_archive_refreshes_new_worker_result_without_tape_rescan(
    monkeypatch,
) -> None:
    from nifty_scalper_bot.infra import market_research_report
    from nifty_scalper_bot.ops import research_jobs

    status = {"id": "late-replay", "mode": "runtime", "state": "running"}
    monkeypatch.setattr(research_jobs, "read_status", lambda _root: status)
    monkeypatch.setattr(
        market_research_report, "capture_storage_status", lambda _day: {}
    )
    calls, reads, research_calls = [], [], []
    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        log_reader=lambda *args: reads.append(args) or "journal",
        research_runner=lambda day, text: research_calls.append(day)
        or {"status": "unavailable", "blocker": "missing_tape"},
        transport=lambda _url, payload, _timeout: calls.append(payload) or {"ok": True},
    )
    archiver._capture_storage_probe_enabled = True
    assert archiver.archive_once(datetime(2026, 11, 30, 16, 0, tzinfo=IST))["finalized"]
    assert not archiver.archive_once(datetime(2026, 11, 30, 17, 0, tzinfo=IST))[
        "archived"
    ]
    status["state"] = "completed"
    status["runtime_replay_completed"] = True
    assert archiver.archive_once(datetime(2026, 12, 1, 1, 0, tzinfo=IST))["finalized"]
    assert len(calls) == 2
    assert len(reads) == len(research_calls) == 1
    assert calls[1]["trading_date"] == calls[0]["trading_date"]
    assert calls[1]["last_log_at"] == calls[0]["last_log_at"]
    assert calls[1]["build_sha"] == calls[0]["build_sha"]
    assert calls[1]["log_text"].count("RESEARCH_RUNTIME_STATUS ") == 1
    assert '"state":"completed"' in calls[1]["log_text"]


def test_archive_exports_only_bounded_runtime_replay_metrics(monkeypatch) -> None:
    import json

    from nifty_scalper_bot.infra import market_research_report
    from nifty_scalper_bot.ops import research_jobs

    status = {
        "id": "paired-test",
        "mode": "runtime",
        "state": "completed",
        "runtime_replay_completed": True,
        "operator_token": "SECRET",
        "runtime_replay": {
            "completed_sessions": 1,
            "sessions": [
                {
                    "date": "2026-11-26",
                    "state": "completed",
                    "raw_quotes": ["SECRET"],
                    "stress": [
                        {
                            "state": "MODELED_PAIRED_COMPARISON",
                            "slippage_bps_per_side": 25,
                            "entry_parity": True,
                            "baseline_policy": "fixed_15s",
                            "adaptive_policy": "adaptive",
                            "candidate_policy": "evidence_driven",
                            "baseline_net": -100.0,
                            "adaptive_net": 50.0,
                            "candidate_net": 75.0,
                            "adaptive_net_delta": 150.0,
                            "net_delta": 175.0,
                            "adaptive_net_per_completed_entry": 25.0,
                            "adaptive_entry_parity": False,
                            "private_path": "/private/SECRET",
                        }
                    ],
                }
            ],
        },
    }
    monkeypatch.setattr(research_jobs, "read_status", lambda _root: status)
    monkeypatch.setattr(
        market_research_report, "capture_storage_status", lambda _day: {}
    )
    calls = []
    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        log_reader=lambda _start, _end: "journal",
        transport=lambda _url, payload, _timeout: calls.append(payload) or {"ok": True},
    )
    archiver._capture_storage_probe_enabled = True
    archiver.archive_once(datetime(2026, 11, 30, 10, 0, tzinfo=IST))
    text = calls[0]["log_text"]
    assert "SECRET" not in text
    header = json.loads(text.split("RESEARCH_RUNTIME_STATUS ", 1)[1].splitlines()[0])
    assert header["completed_sessions"] == 1
    assert header["promotion_eligible"] is False
    row = json.loads(text.split("RESEARCH_RUNTIME_SESSION ", 1)[1].splitlines()[0])
    assert row["stress"][0]["net_delta"] == 175.0
    assert row["stress"][0]["entry_parity"] is True
    assert row["stress"][0]["baseline_policy"] == "fixed_15s"
    assert row["stress"][0]["adaptive_policy"] == "adaptive"
    assert row["stress"][0]["candidate_policy"] == "evidence_driven"
    assert row["stress"][0]["adaptive_net_delta"] == 150.0
    assert row["stress"][0]["adaptive_net_per_completed_entry"] == 25.0
    assert row["stress"][0]["adaptive_entry_parity"] is False
    assert row["promotion_eligible"] is False

    # Captured baseline results use a different summary shape than paired runs.
    baseline = {
        "id": "baseline-test",
        "mode": "runtime",
        "runtime_replay": {
            "sessions": [
                {
                    "date": "2026-11-30",
                    "run_id": "a" * 32,
                    "profile": "captured_baseline",
                    "state": "completed",
                    "slippage_stress": [
                        {
                            "slippage_bps_per_side": 25,
                            "adaptive_policy_source": "unrecorded_default",
                            "adaptive_profit_lock_enabled": False,
                            "after_cost_modeled_equity_pnl": -53.0,
                            "modeled_fees": 53.0,
                            "exchange_stop_execution_proven": False,
                            "private_path": "/private/SECRET",
                        }
                    ],
                }
            ]
        },
    }
    _, line = market_research_report.runtime_research_log_lines(baseline)
    assert "SECRET" not in line
    replay = json.loads(line.split(" ", 1)[1])
    assert replay["run_id"] == "a" * 32
    stress = replay["slippage_stress"][0]
    assert stress["after_cost_modeled_equity_pnl"] == -53.0
    assert stress["adaptive_policy_source"] == "unrecorded_default"
    assert replay["promotion_eligible"] is False


def test_preopen_startup_evidence_is_cached_and_excluded_from_research() -> None:
    calls = []
    preopen_reads = []
    research_inputs = []
    preopen = (
        "[2026-10-23 08:56:00 IST] STARTUP_PHASE phase=create_context\n"
        "[2026-10-23 08:56:30 IST] STARTUP_MODE_TRANSITION "
        "from=DATA_WARMUP to=LIVE_READY"
    )

    def read_startup(start, end):
        preopen_reads.append((start, end))
        return preopen

    def research(_day, journal):
        research_inputs.append(journal)
        return {"status": "unavailable", "blocker": "test"}

    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        log_reader=lambda _start, _end: "session journal",
        startup_log_reader=read_startup,
        research_runner=research,
        transport=lambda _url, payload, _timeout: calls.append(payload) or {"ok": True},
    )
    archiver.archive_once(datetime(2026, 10, 23, 9, 20, tzinfo=IST))
    archiver.archive_once(datetime(2026, 10, 23, 16, 0, tzinfo=IST))
    assert preopen_reads == [
        (
            datetime(2026, 10, 23, 8, 45, tzinfo=IST),
            datetime(2026, 10, 23, 9, 15, tzinfo=IST),
        )
    ]
    assert research_inputs == ["session journal"]
    assert calls[0]["log_text"] == preopen + "\nsession journal"
    assert calls[1]["startup_audit"]["first_startup_at_ist"] == "08:56:00"
    assert calls[1]["startup_audit"]["max_startup_to_ready_seconds"] == 30
    assert calls[1]["first_log_at"] == "2026-10-23T03:15:00+00:00"


def test_preopen_journal_reads_only_allowlisted_timestamped_events(monkeypatch) -> None:
    import json
    from types import SimpleNamespace

    from nifty_scalper_bot.infra import daily_log_archive

    start = datetime(2026, 10, 23, 8, 45, tzinfo=IST)
    end = datetime(2026, 10, 23, 9, 15, tzinfo=IST)

    def row(instant, message):
        return json.dumps(
            {
                "MESSAGE": message,
                "__REALTIME_TIMESTAMP": str(int(instant.timestamp() * 1_000_000)),
            }
        )

    stdout = "\n".join(
        [
            row(start, "STARTUP_PHASE phase=create_context secret=DO_NOT_EXPORT"),
            row(start, "unrelated broker credentials DO_NOT_EXPORT"),
            row(
                start,
                "RELEASE_RESTART_PROVENANCE stage=requested previous_sha=abcdef123456 "
                "candidate_sha=123456abcdef auto=true force_restart=false",
            ),
            row(end, "STARTUP_PHASE phase=create_context"),
            "not json",
        ]
    )

    def run(args, **_kwargs):
        assert "niftybot-autodeploy.service" in args
        assert "--grep" in args
        return SimpleNamespace(returncode=0, stdout=stdout)

    monkeypatch.setattr(daily_log_archive.subprocess, "run", run)
    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive", log_reader=lambda *_args: ""
    )
    result = archiver._read_startup_journal(start, end)
    assert result.count("STARTUP_PHASE") == 1
    assert "RELEASE_RESTART_PROVENANCE stage=requested" in result
    assert "DO_NOT_EXPORT" not in result
    assert "09:15:00" not in result


def test_preopen_journal_distinguishes_empty_result_from_failure(monkeypatch) -> None:
    from types import SimpleNamespace

    from nifty_scalper_bot.infra import daily_log_archive

    start = datetime(2026, 10, 23, 8, 45, tzinfo=IST)
    end = datetime(2026, 10, 23, 9, 15, tzinfo=IST)
    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive", log_reader=lambda *_args: ""
    )
    result = SimpleNamespace(returncode=1, stdout="", stderr="")
    monkeypatch.setattr(
        daily_log_archive.subprocess, "run", lambda *_args, **_kwargs: result
    )
    assert archiver._read_startup_journal(start, end) == ""
    result.stderr = "permission denied"
    with pytest.raises(RuntimeError, match="pre-open journal read failed"):
        archiver._read_startup_journal(start, end)


def test_broker_evidence_uses_existing_private_archive_and_no_second_final_read(
    monkeypatch,
):
    calls = []
    reports = []
    monkeypatch.setattr(
        "nifty_scalper_bot.infra.daily_log_archive.is_exchange_holiday", lambda _: False
    )
    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        transport=lambda _url, payload, _timeout: calls.append(payload) or {"ok": True},
        log_reader=lambda _start, _end: "engine log",
        broker_report=lambda: reports.append(True)
        or {"v": 1, "status": "observed", "orders": 0},
    )
    archiver.archive_once(datetime(2026, 9, 24, 9, 0, tzinfo=IST))
    archiver.archive_once(datetime(2026, 9, 24, 11, 0, tzinfo=IST))
    archiver.archive_once(datetime(2026, 9, 24, 16, 0, tzinfo=IST))
    archiver.archive_once(datetime(2026, 9, 24, 16, 5, tzinfo=IST))
    assert len(reports) == len(calls) == 2
    assert (
        'BROKER_RECONCILIATION {"v":1,"status":"observed","orders":0}'
        in calls[-1]["log_text"]
    )


def test_quiet_final_archive_retains_in_session_broker_observation(monkeypatch):
    journal = ["engine log"]
    calls = []
    monkeypatch.setattr(
        "nifty_scalper_bot.infra.daily_log_archive.is_exchange_holiday", lambda _: False
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.infra.daily_log_archive.LOGGER.info",
        lambda message, value: journal.append(message % value),
    )

    def transport(_url, payload, _timeout):
        calls.append(payload)
        return {"ok": True}

    def read_logs(_start, _end):
        return "\n".join(journal)

    observed_at = "2026-09-24T09:55:00+00:00"
    live = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        transport=transport,
        log_reader=read_logs,
        broker_report=lambda: {
            "v": 1,
            "status": "observed",
            "observed_at": observed_at,
            "nonflat_positions": 1,
            "positions_without_exact_broker_stop": 1,
        },
    )
    live.archive_once(datetime(2026, 9, 24, 15, 25, tzinfo=IST))
    quiet = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        transport=transport,
        log_reader=read_logs,
    )
    quiet.archive_once(datetime(2026, 9, 24, 16, 0, tzinfo=IST))
    assert calls[-1]["finalized"] is True
    assert calls[-1]["log_text"].count("BROKER_RECONCILIATION ") == 1
    assert observed_at in calls[-1]["log_text"]
    assert '"positions_without_exact_broker_stop":1' in calls[-1]["log_text"]


def test_offmarket_restart_publishes_only_replay_summary(monkeypatch) -> None:
    from nifty_scalper_bot.ops import research_jobs

    status = {
        "id": "late-replay",
        "mode": "runtime",
        "state": "running",
        "start": "2026-12-04",
        "end": "2026-12-04",
    }
    monkeypatch.setattr(research_jobs, "read_status", lambda _root: status)
    calls = []

    def fail_read(*_args):
        raise AssertionError("off-market research must not rebuild the archive")

    def transport(_url, payload, _timeout):
        calls.append(payload)
        return {"ok": len(calls) > 1}

    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        transport=transport,
        log_reader=fail_read,
        research_runner=fail_read,
    )
    archiver._capture_storage_probe_enabled = True
    weekend = datetime(2026, 12, 5, 18, 0, tzinfo=IST)
    with pytest.raises(RuntimeError, match="runtime research summary rejected"):
        archiver.archive_once(weekend)
    assert archiver.archive_once(weekend) == {
        "archived": True,
        "research_only": True,
    }
    assert archiver.archive_once(weekend)["archived"] is False
    assert calls[0] == calls[1]
    assert set(calls[1]) == {"runtime_research_lines"}
    status["state"] = "completed"
    assert archiver.archive_once(weekend)["archived"] is True
    assert '"state":"completed"' in calls[-1]["runtime_research_lines"][0]
    assert len(calls) == 3


def test_offmarket_queue_relay_preserves_each_report_header(monkeypatch) -> None:
    from nifty_scalper_bot.ops import research_jobs

    def status(job, day):
        return {
            "id": job,
            "mode": "epoch_audit",
            "state": "partial",
            "start": day,
            "end": day,
            "session_date": day,
        }

    first = status("first-audit", "2026-12-14")
    second = status("second-audit", "2026-12-17")
    monkeypatch.setattr(research_jobs, "read_status", lambda _root: second)
    monkeypatch.setattr(
        research_jobs, "read_manifest_epoch_statuses", lambda _root: [first, second]
    )
    calls = []

    def forbidden(*_args):
        raise AssertionError("off-market summary must not read journals")

    def transport(_url, payload, _timeout):
        calls.append(payload)
        return {"ok": True}

    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        transport=transport,
        log_reader=forbidden,
        research_runner=forbidden,
    )
    archiver._capture_storage_probe_enabled = True
    assert archiver.archive_once(datetime(2026, 12, 19, 18, 0, tzinfo=IST))["archived"]
    assert len(calls) == 2
    headers = [
        json.loads(call["runtime_research_lines"][0].split(" ", 1)[1]) for call in calls
    ]
    assert [header["id"] for header in headers] == ["first-audit", "second-audit"]
    assert all(headers[i]["start"] == headers[i]["end"] for i in range(2))
    assert (
        archiver.archive_once(datetime(2026, 12, 19, 18, 1, tzinfo=IST))["archived"]
        is False
    )
    second["state"] = "completed"
    assert archiver.archive_once(datetime(2026, 12, 19, 18, 2, tzinfo=IST))["archived"]
    assert len(calls) == 3
    assert (
        json.loads(calls[-1]["runtime_research_lines"][0].split(" ", 1)[1])["id"]
        == "second-audit"
    )


@pytest.mark.parametrize("finalized", [False, True])
def test_finalized_queue_relays_each_date_and_retries_only_failed_group(
    monkeypatch, finalized
):
    from nifty_scalper_bot.infra import market_research_report
    from nifty_scalper_bot.ops import research_jobs

    statuses = []
    monkeypatch.setattr(
        research_jobs, "read_manifest_epoch_statuses", lambda _root: statuses
    )
    monkeypatch.setattr(research_jobs, "read_status", lambda _root: None)
    monkeypatch.setattr(
        market_research_report, "capture_storage_status", lambda _day: {}
    )
    calls, reads = [], []
    failed = True

    def transport(_url, payload, _timeout):
        calls.append(payload)
        if "runtime_research_lines" in payload:
            header = json.loads(payload["runtime_research_lines"][0].split(" ", 1)[1])
            if header["id"] == "first-audit" and failed:
                raise RuntimeError("runtime_research_archive_missing")
        return {"ok": True}

    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        log_reader=lambda *args: reads.append(args) or "journal",
        transport=transport,
    )
    archiver._capture_storage_probe_enabled = True
    if finalized:
        assert archiver.archive_once(datetime(2026, 12, 28, 16, 0, tzinfo=IST))[
            "finalized"
        ]
    statuses.extend(
        {
            "id": job,
            "mode": "epoch_audit",
            "state": "partial",
            "start": day,
            "end": day,
            "session_date": day,
        }
        for job, day in [("first-audit", "2026-12-14"), ("second-audit", "2026-12-17")]
    )
    overnight = datetime(2026, 12, 29, 1, 0, tzinfo=IST)
    assert archiver.archive_once(overnight)["research_only"]
    offset = int(finalized)
    assert len(calls) == offset + 2
    headers = [
        json.loads(call["runtime_research_lines"][0].split(" ", 1)[1])
        for call in calls[offset:]
    ]
    assert [header["start"] for header in headers] == ["2026-12-14", "2026-12-17"]
    failed = False
    assert archiver.archive_once(overnight)["research_only"]
    assert len(calls) == offset + 3
    assert calls[-1] == calls[offset]
    assert not archiver.archive_once(overnight)["archived"]
    assert len(reads) == offset
    assert len(calls) == offset + 3


def test_preopen_capture_and_failure_diagnostics_are_bounded(monkeypatch):
    import json
    from types import SimpleNamespace

    from nifty_scalper_bot.infra import daily_log_archive

    start = datetime(2026, 12, 29, 8, 45, tzinfo=IST)
    end = datetime(2026, 12, 29, 9, 15, tzinfo=IST)
    gate = (
        "VWAP_EARLY_TREND_CONTEXT_GATE_CONFIG min_conf=0.55 max_age_s=90.00 "
        "trend_momentum_enabled=True live_neutral_slope_enabled=False "
        "strict_continuation=True live_rebreak_quote_required=True "
        "guarded_retest_pilot=False"
    )
    messages = [
        "BROKER_AUTH_INVALID_AT_STARTUP reason=DO_NOT_EXPORT",
        "BROKER_AUTH_INVALID_AT_STARTUP reason_code=http_403 reason=DO_NOT_EXPORT",
        "BROKER_AUTH_INVALID_AT_STARTUP reason_code=DO_NOT_EXPORT",
        "BROKER_BALANCE_UNAVAILABLE_AT_STARTUP reason=DO_NOT_EXPORT",
        "STARTUP_PHASE_FAILED phase=create_context exception=RuntimeError "
        "reason=DO_NOT_EXPORT",
        "candidate deployed; broker authentication unavailable, "
        "trading remains blocked",
        "RAW_WS_CAPTURE_STATUS enabled=True archive_ready=True received=123 "
        "capture_errors=0 written=124 dropped=0 failed=0",
        "RAW_WS_CAPTURE_UNAVAILABLE error_type=OSError DO_NOT_EXPORT",
        gate + " credentials=DO_NOT_EXPORT",
    ]
    stdout = "\n".join(
        json.dumps(
            {
                "MESSAGE": message,
                "__REALTIME_TIMESTAMP": str(int(start.timestamp() * 1_000_000)),
            }
        )
        for message in messages
    )
    monkeypatch.setattr(
        daily_log_archive.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=stdout),
    )
    out = DailyLogArchiver(
        endpoint_url="https://example.test/archive", log_reader=lambda *_a: ""
    )._read_startup_journal(start, end)
    for marker in (
        "BROKER_AUTH_INVALID_AT_STARTUP",
        "BROKER_AUTH_INVALID_AT_STARTUP reason_code=http_403",
        "BROKER_BALANCE_UNAVAILABLE_AT_STARTUP",
        "STARTUP_PHASE_FAILED phase=create_context exception=RuntimeError",
        "candidate deployed; broker authentication unavailable, "
        "trading remains blocked",
        "RAW_WS_CAPTURE_STATUS enabled=True archive_ready=True received=123 "
        "capture_errors=0 written=124 dropped=0 failed=0",
        "RAW_WS_CAPTURE_UNAVAILABLE error_type=OSError",
        gate,
    ):
        assert marker in out
    assert "DO_NOT_EXPORT" not in out


def test_release_restart_file_exports_only_bounded_nonsecret_events(tmp_path) -> None:
    from nifty_scalper_bot.infra.daily_log_archive import _release_restart_lines

    start = datetime(2026, 10, 23, 9, 15, tzinfo=IST)
    end = datetime(2026, 10, 23, 15, 30, tzinfo=IST)
    event = {
        "version": 1,
        "at_ist": "2026-10-23T10:00:00+05:30",
        "stage": "requested",
        "previous_sha": "a" * 40,
        "candidate_sha": "b" * 40,
        "auto": True,
        "force_restart": False,
        "secret": "DO_NOT_EXPORT",
    }
    path = tmp_path / "release_restart_events.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                event,
                {**event, "stage": "untrusted DO_NOT_EXPORT"},
                {**event, "candidate_sha": "b" * 39 + "!"},
                {**event, "at_ist": "2026-10-22T10:00:00+05:30"},
                {**event, "auto": "true"},
            )
        )
        + "\nnot json\n"
    )
    lines = _release_restart_lines(path, start, end)
    assert lines == [
        "[2026-10-23 10:00:00 IST] RELEASE_RESTART_PROVENANCE "
        "stage=requested previous_sha=aaaaaaaaaaaa candidate_sha=bbbbbbbbbbbb "
        "auto=true force_restart=false"
    ]
    assert "DO_NOT_EXPORT" not in str(lines)
    assert _release_restart_lines(tmp_path / "missing", start, end) == []


def test_release_evidence_is_archived_without_polluting_market_research(
    monkeypatch,
) -> None:
    from nifty_scalper_bot.infra import daily_log_archive, market_research_report

    calls = []
    research_inputs = []
    release = (
        "[2026-10-23 10:00:00 IST] RELEASE_RESTART_PROVENANCE "
        "stage=requested previous_sha=aaaaaaaaaaaa candidate_sha=bbbbbbbbbbbb "
        "auto=true force_restart=false"
    )
    monkeypatch.setattr(
        daily_log_archive, "_release_restart_lines", lambda *_args: [release]
    )
    monkeypatch.setattr(market_research_report, "capture_storage_status", lambda _: {})
    monkeypatch.setattr(daily_log_archive, "is_exchange_holiday", lambda _: False)
    archiver = DailyLogArchiver(
        endpoint_url="https://example.test/archive",
        log_reader=lambda *_args: "market journal",
        research_runner=lambda _day, journal: research_inputs.append(journal)
        or {"status": "unavailable", "blocker": "test"},
        transport=lambda _url, payload, _timeout: calls.append(payload) or {"ok": True},
    )
    archiver._capture_storage_probe_enabled = True
    monkeypatch.setattr(archiver, "_runtime_lines", lambda: ())
    archiver.archive_once(datetime(2026, 10, 23, 16, 0, tzinfo=IST))

    assert release in calls[0]["log_text"]
    assert release not in research_inputs[0]
    assert calls[0]["startup_audit"]["schema_version"] == 1
