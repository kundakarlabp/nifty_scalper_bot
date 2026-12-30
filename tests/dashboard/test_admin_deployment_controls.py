"""HTTP control actions report queued vs failed rather than false completion."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from nifty_scalper_bot import admin_dashboard as admin
from nifty_scalper_bot.ops.service_control import ControlResult


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(admin.router)
    return TestClient(app)


def test_restart_returns_queue_evidence_not_immediate_restart(monkeypatch) -> None:
    actions = []
    monkeypatch.setattr(
        admin,
        "queue_validated_restart",
        lambda: actions.append("deployer")
        or ControlResult(True, "restart_bot", "safe restart queued"),
    )
    monkeypatch.setattr(
        admin,
        "_restart_service",
        lambda: (_ for _ in ()).throw(AssertionError("unsafe engine restart called")),
    )
    response = _client().post("/admin/restart", headers={"accept": "application/json"})

    assert response.status_code == 202
    assert response.json() == {
        "ok": True,
        "state": "queued",
        "message": "safe restart queued",
    }
    assert actions == ["deployer"]


def test_restart_reports_failed_dispatch_not_success(monkeypatch) -> None:
    monkeypatch.setattr(
        admin,
        "queue_validated_restart",
        lambda: ControlResult(False, "restart_bot", "systemd rejected"),
    )
    response = _client().post("/admin/restart", headers={"accept": "application/json"})
    assert response.status_code == 503
    assert response.json()["ok"] is False
    assert response.json()["state"] == "failed"


def test_browser_restart_response_is_queued_not_completed(monkeypatch) -> None:
    monkeypatch.setattr(
        admin,
        "queue_validated_restart",
        lambda: ControlResult(True, "restart_bot", "scheduled"),
    )
    response = _client().post("/admin/restart", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/admin?restart=queued"


def test_update_action_does_not_claim_code_was_deployed(monkeypatch) -> None:
    monkeypatch.setattr(
        admin, "_git_update", lambda: (True, "service restart accepted")
    )
    response = _client().post("/admin/update", headers={"accept": "application/json"})
    assert response.status_code == 202
    assert response.json()["state"] == "queued"
    assert "not yet verified" in response.json()["message"]


def test_update_failure_propagates_operator_error(monkeypatch) -> None:
    monkeypatch.setattr(admin, "_git_update", lambda: (False, "systemd rejected"))
    response = _client().post("/admin/update", headers={"accept": "application/json"})
    assert response.status_code == 503
    assert response.json() == {
        "ok": False,
        "state": "failed",
        "message": "systemd rejected",
    }


def test_token_activation_queues_safe_restart_not_direct_systemctl(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("NIFTYBOT_CONFIG_DIR", str(tmp_path))
    writes = []
    queued = []
    monkeypatch.setattr(admin, "_write_env", lambda values: writes.append(values))
    monkeypatch.setattr(
        admin,
        "queue_validated_restart",
        lambda: queued.append(True)
        or ControlResult(True, "restart_bot", "restart queued"),
    )
    result = admin._activate_access_token("verified-token")
    assert result.ok is True
    assert queued == [True]
    assert writes == [
        {
            "KITE_ACCESS_TOKEN": "verified-token",
            "ZERODHA_ACCESS_TOKEN": "verified-token",
            "BROKER_ACCESS_TOKEN": "verified-token",
        }
    ]
    import hashlib
    import json

    marker = tmp_path / "auto_release_verified_token_rotation"
    proof = json.loads(marker.read_text(encoding="utf-8"))
    assert proof["token_sha256"] == hashlib.sha256(b"verified-token").hexdigest()
    assert marker.stat().st_mode & 0o777 == 0o600


def test_verified_token_reports_restart_dispatch_failure(monkeypatch) -> None:
    monkeypatch.setattr(admin, "_read_env", lambda: {"KITE_API_KEY": "key"})
    monkeypatch.setattr(
        admin, "_verify_access_token", lambda *_args: (True, "verified-user")
    )
    monkeypatch.setattr(
        admin,
        "_activate_access_token",
        lambda _token: ControlResult(False, "restart_bot", "systemd rejected"),
    )
    response = _client().post(
        "/admin/token",
        data={"access_token": "new-token"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert "token=saved_not_applied" in response.headers["location"]
    assert "systemd%20rejected" in response.headers["location"]


def test_verified_callback_reports_failed_restart(monkeypatch) -> None:
    monkeypatch.setattr(
        admin,
        "_read_env",
        lambda: {"KITE_API_KEY": "key", "KITE_API_SECRET": "secret"},
    )
    monkeypatch.setattr(
        admin,
        "_exchange_request_token",
        lambda *_args: (True, "new-token"),
    )
    monkeypatch.setattr(
        admin, "_verify_access_token", lambda *_args: (True, "verified-user")
    )
    monkeypatch.setattr(
        admin,
        "_activate_access_token",
        lambda _token: ControlResult(False, "restart_bot", "marker unavailable"),
    )
    response = _client().get(
        "/admin/kite/callback?request_token=valid&status=success",
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert "token=saved_not_applied" in response.headers["location"]
    assert "marker%20unavailable" in response.headers["location"]


def test_mode_change_is_saved_but_not_claimed_running_on_dispatch_failure(
    monkeypatch,
) -> None:
    writes = []
    monkeypatch.setattr(admin, "_write_env", lambda values: writes.append(values))
    monkeypatch.setattr(
        admin,
        "_restart_service",
        lambda: ControlResult(False, "restart_bot", "systemd unavailable"),
    )
    response = _client().post(
        "/admin/mode", data={"mode": "shadow"}, follow_redirects=False
    )
    assert response.status_code == 303
    assert response.headers["location"].startswith("/admin?mode=saved_not_applied&msg=")
    assert writes == [{"ENABLE_LIVE": "false", "EXECUTION_MODE": "SHADOW"}]


def test_mode_change_success_means_queued_not_restarted(monkeypatch) -> None:
    monkeypatch.setattr(admin, "_write_env", lambda _values: None)
    monkeypatch.setattr(
        admin,
        "_restart_service",
        lambda: ControlResult(True, "restart_bot", "queued"),
    )
    response = _client().post(
        "/admin/mode", data={"mode": "shadow"}, follow_redirects=False
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/admin?mode=queued"


def test_live_admin_removes_unverified_restart_and_market_time_claims() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    host = (root / "src/nifty_scalper_bot/superlite_admin.py").read_text()
    service = (root / "src/nifty_scalper_bot/ops/service_control.py").read_text()
    dashboard = (root / "src/nifty_scalper_bot/admin_dashboard.py").read_text()

    assert "dashboard._restart_service =" not in host
    assert "outside the protected market window" not in service
    assert '"sudo", "systemctl", "restart"' not in dashboard
    assert "os._exit(0)" not in dashboard


def test_callback_supports_broker_key_aliases(monkeypatch) -> None:
    monkeypatch.setattr(
        admin,
        "_read_env",
        lambda: {"BROKER_API_KEY": "key", "BROKER_API_SECRET": "secret"},
    )
    calls = []
    monkeypatch.setattr(
        admin,
        "_exchange_request_token",
        lambda api_key, api_secret, _token: calls.append((api_key, api_secret))
        or (True, "issued-token"),
    )
    monkeypatch.setattr(admin, "_verify_access_token", lambda *_args: (True, "user"))
    monkeypatch.setattr(
        admin,
        "_activate_access_token",
        lambda _token: ControlResult(True, "restart_bot", "queued"),
    )
    response = _client().get(
        "/admin/kite/callback?request_token=valid&status=success",
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/admin?token=ok"
    assert calls == [("key", "secret")]


def test_direct_access_token_supports_zerodha_alias(monkeypatch) -> None:
    monkeypatch.setattr(admin, "_read_env", lambda: {"ZERODHA_API_KEY": "key"})
    called = []
    monkeypatch.setattr(
        admin,
        "_verify_access_token",
        lambda key, _token: called.append(key) or (True, "verified"),
    )
    monkeypatch.setattr(
        admin,
        "_activate_access_token",
        lambda _token: ControlResult(True, "restart_bot", "queued"),
    )
    response = _client().post(
        "/admin/token", data={"access_token": "token"}, follow_redirects=False
    )
    assert response.status_code == 303
    assert called == ["key"]


def test_force_restart_revalidates_saved_owner_without_rewriting_credentials(
    monkeypatch, tmp_path
) -> None:
    import hashlib
    import json

    monkeypatch.setenv("NIFTYBOT_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(
        admin,
        "_read_env",
        lambda: {
            "KITE_API_KEY": "key",
            "KITE_ACCESS_TOKEN": "saved-token",
            "ADMIN_ZERODHA_USER_ID": "owner",
        },
    )
    calls = []
    monkeypatch.setattr(
        admin,
        "_verify_access_token",
        lambda key, token: calls.append((key, token)) or (True, "owner"),
    )
    monkeypatch.setattr(
        admin,
        "_write_env",
        lambda *_: (_ for _ in ()).throw(AssertionError("must not rewrite token")),
    )
    monkeypatch.setattr(
        admin,
        "queue_validated_restart",
        lambda: ControlResult(True, "restart_bot", "validated restart queued"),
    )
    response = _client().post(
        "/admin/restart",
        data={"recover_startup": "true"},
        headers={"accept": "application/json"},
    )
    assert response.status_code == 202
    assert response.json()["state"] == "queued"
    assert calls == [("key", "saved-token")]
    proof = tmp_path / "auto_release_verified_token_rotation"
    assert (
        json.loads(proof.read_text())["token_sha256"]
        == hashlib.sha256(b"saved-token").hexdigest()
    )
    assert proof.stat().st_mode & 0o777 == 0o600


def test_force_restart_fails_closed_for_invalid_or_wrong_owner_token(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("NIFTYBOT_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(
        admin,
        "_read_env",
        lambda: {
            "KITE_API_KEY": "key",
            "KITE_ACCESS_TOKEN": "saved-token",
            "ADMIN_ZERODHA_USER_ID": "owner",
        },
    )
    monkeypatch.setattr(
        admin,
        "queue_validated_restart",
        lambda: (_ for _ in ()).throw(AssertionError("must not queue")),
    )
    for verification in [(False, "private detail"), (True, "wrong-owner")]:
        monkeypatch.setattr(admin, "_verify_access_token", lambda *_: verification)
        response = _client().post(
            "/admin/restart",
            data={"recover_startup": "true"},
            headers={"accept": "application/json"},
        )
        assert response.status_code == 503
        assert response.json()["state"] == "failed"
        assert "private detail" not in response.text
        assert "wrong-owner" not in response.text
    assert not (tmp_path / "auto_release_verified_token_rotation").exists()


def test_force_restart_rejects_conflicting_session_aliases(monkeypatch) -> None:
    monkeypatch.setattr(
        admin,
        "_read_env",
        lambda: {
            "KITE_API_KEY": "key",
            "KITE_ACCESS_TOKEN": "current",
            "BROKER_ACCESS_TOKEN": "different",
            "ADMIN_ZERODHA_USER_ID": "owner",
        },
    )
    monkeypatch.setattr(
        admin,
        "_verify_access_token",
        lambda *_: (_ for _ in ()).throw(AssertionError("ambiguous credentials")),
    )
    monkeypatch.setattr(
        admin,
        "queue_validated_restart",
        lambda: (_ for _ in ()).throw(AssertionError("must not queue")),
    )
    response = _client().post(
        "/admin/restart",
        data={"recover_startup": "true"},
        headers={"accept": "application/json"},
    )
    assert response.status_code == 503
    assert response.json()["state"] == "failed"
