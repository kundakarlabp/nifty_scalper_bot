from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_admin_and_review_services_are_independent_and_bounded() -> None:
    admin = (ROOT / "deploy/systemd/niftybot-admin.service").read_text(encoding="utf-8")
    review = (ROOT / "deploy/systemd/niftybot-streamlit.service").read_text(
        encoding="utf-8"
    )

    assert "nifty_scalper_bot.superlite_admin:app" in admin
    assert "--no-access-log" in admin
    assert "MemoryMax=180M" in admin
    assert "dashboard/superlite_console.py" in review
    assert "--server.fileWatcherType=none" in review
    assert "NoNewPrivileges=true" in review
    assert "MemoryMax=320M" in review


def test_installer_preserves_external_environment() -> None:
    installer = (ROOT / "deploy/scripts/install_streamlit_console.sh").read_text(
        encoding="utf-8"
    )
    assert 'touch "$ENV_FILE"' in installer
    assert "ensure_default POST_MARKET_QUIET_MODE true" in installer
    assert "enable --quiet --now niftybot-autodeploy.timer" in installer
    assert "niftybot-admin.service niftybot-streamlit.service" in installer
    assert "rm -rf -- {}" in installer


def test_streamlit_links_to_secure_admin_and_never_queues_controls() -> None:
    console = (ROOT / "dashboard/superlite_console.py").read_text(encoding="utf-8")
    review = (ROOT / "deploy/systemd/niftybot-streamlit.service").read_text(
        encoding="utf-8"
    )
    installer = (ROOT / "deploy/scripts/install_streamlit_console.sh").read_text(
        encoding="utf-8"
    )

    assert 'link_button("Open secure admin", ADMIN_PUBLIC)' in console
    assert 'method="POST"' not in console
    assert '"/admin/update"' not in console
    assert '"/admin/restart"' not in console
    assert "https://65.0.255.84/admin" in installer
    assert "Environment=BOT_ADMIN_PUBLIC_URL=" not in review
    assert "15.206.3.6" not in review
    assert "Engine build" in console and "Locally cached main" in console
