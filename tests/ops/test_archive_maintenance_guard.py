"""Research tape compaction never races a source-pinned worker."""

import fcntl

import pytest

from nifty_scalper_bot.ops import research_jobs


@pytest.mark.parametrize(
    "unit_state,allowed",
    [
        ("inactive", True),
        ("failed", True),
        ("active", False),
        ("activating", False),
        (None, False),
    ],
)
def test_archive_maintenance_excludes_systemd_worker(
    tmp_path, monkeypatch, unit_state, allowed
):
    monkeypatch.setattr(research_jobs, "_launcher_mode", lambda: "systemd")
    monkeypatch.setattr(research_jobs, "_systemd_unit_state", lambda: unit_state)
    with research_jobs.archive_maintenance_guard(tmp_path) as idle:
        assert idle is allowed
        if idle:
            with (tmp_path / "data/research/worker.lock").open("a") as lock:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with (tmp_path / "data/research/worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_archive_maintenance_defers_direct_worker_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(research_jobs, "_launcher_mode", lambda: "direct")
    directory = tmp_path / "data/research"
    directory.mkdir(parents=True)
    with (directory / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with research_jobs.archive_maintenance_guard(tmp_path) as idle:
            assert not idle
    with research_jobs.archive_maintenance_guard(tmp_path) as idle:
        assert idle
