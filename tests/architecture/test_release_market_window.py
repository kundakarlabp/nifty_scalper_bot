"""Release timing never overrides CI, broker safety or rollback."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "deploy/lightsail_release.sh"


def test_recent_success_never_delays_auto_release_or_requested_wake(tmp_path: Path):
    script = RELEASE.read_text(encoding="utf-8")
    start = script.index('  BEFORE="$(git rev-parse HEAD)"')
    end = script.index("  if auto_release_should_defer; then", start)
    preflight = script[start:end]
    pending = tmp_path / "restart_pending"
    last_success = tmp_path / "last_success_epoch"
    last_success.write_text("1700000000", encoding="utf-8")
    # Exercise the real preflight even with obsolete host cooldown settings
    # and healthy active or QUIET runtime. No broker/network calls occur.
    commands = """
        git() {
          case "$*" in
            'rev-parse HEAD') echo old ;;
            'rev-parse origin/main') echo new ;;
            'fetch --quiet origin main') return 0 ;;
            *) return 1 ;;
          esac
        }
        date() { echo 1700000001; }
        recent_successful_release() { return 0; }
        service_healthy_confirmed() { return 0; }
        quiet_control_plane_unloaded() { return "$QUIET_RC"; }
        write_status() { :; }
        log() { :; }
        poll_research_request() { echo delayed; }
        """ + preflight + "\necho continue_to_safety_checks\n"
    for requested, quiet in (
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    ):
        if requested:
            pending.touch()
        else:
            pending.unlink(missing_ok=True)
        result = subprocess.run(
            ["bash", "-c", commands],
            env={
                **os.environ,
                "FORCE_RESTART": "false",
                "RESTART_PENDING_FILE": str(pending),
                "QUIET_RC": "0" if quiet else "1",
                "AUTO_RELEASE_COOLDOWN_SECONDS": "900",
                "AUTO_RELEASE_LAST_SUCCESS_FILE": str(last_success),
            },
            check=True,
            capture_output=True,
            text=True,
        )
        assert result.stdout.strip() == "continue_to_safety_checks"


def test_no_clock_gate_and_force_preserves_safety_gates() -> None:
    script = RELEASE.read_text(encoding="utf-8")
    lock = script.index("flock -n 9")
    ci = script.index('verify_release_ci.py" "$AFTER"')
    hold = script.index("if ! acquire_release_entry_hold; then")
    guard = script.index("if auto_release_should_defer; then", hold)
    checkout = script.index('git reset --hard --quiet "$AFTER"')
    final_guard = script.index("if auto_release_should_defer; then", checkout)
    restart = script.index('record_release_restart requested "$BEFORE" "$AFTER"')
    assert lock < ci < hold < guard < checkout < final_guard < restart
    assert "routine_market_window_ist" not in script
    assert "TZ=Asia/Kolkata date +%H%M" not in script
    assert "TZ=Asia/Kolkata date +%u" not in script
    assert "recent_successful_release" not in script
    assert "AUTO_RELEASE_COOLDOWN_SECONDS" not in script
    assert "AUTO_RELEASE_LAST_SUCCESS_FILE" not in script
    assert "deferred_release_cooldown" not in script
    assert 'service_healthy_confirmed "$BEFORE"' in script
    assert "intraday_flat_broker_confirmed" in script
    assert 'record_release_restart verified_healthy "$BEFORE" "$AFTER"' in script
    assert 'record_release_restart rolled_back "$AFTER" "$BEFORE"' in script
    assert subprocess.run(["bash", "-n", str(RELEASE)], check=False).returncode == 0
