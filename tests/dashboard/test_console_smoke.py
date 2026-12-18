from __future__ import annotations

from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]


def test_streamlit_console_renders_without_script_exception(monkeypatch) -> None:
    monkeypatch.setenv("BOT_ADMIN_API_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("BOT_SERVICE_NAME", "niftybot-test")
    app = AppTest.from_file(str(ROOT / "dashboard" / "superlite_console.py"))
    st.cache_data.clear()
    app.run(timeout=15)
    st.cache_data.clear()
    assert not app.exception
    rendered = "\n".join(str(markdown.value) for markdown in app.markdown)
    assert "ADMIN API UNREACHABLE" in rendered
    assert "UNKNOWN" in " ".join(w.value for w in app.warning)


def test_dashboard_shows_strategy_and_execution_as_different_states(
    monkeypatch,
) -> None:
    import io
    import json
    import subprocess
    import urllib.request
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ce, pe = "NFO:NIFTYXCE", "NFO:NIFTYXPE"
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    payload = {
        "mode": "LIVE",
        "engine_loaded": True,
        "engine_http_responsive": True,
        "live_orders_armed": True,
        "broker_authenticated": "authenticated",
        "reconciled": True,
        "status_checked_at": int(now.timestamp()),
        "selected": {"ce": ce, "pe": pe},
        "selected_source": "health_trading.selected",
        "trade_scorecard": {"available": True, "market_regime": "LOW_ACTIVITY"},
    }
    journal = "\n".join(
        f"[{now:%Y-%m-%d %H:%M:%S} IST] ✅ STRATEGY_BLOCKER_TRACE "
        f"symbol={symbol} stage=regime_gate reason=regime_low_activity"
        for symbol in (ce, pe)
    )

    def status_response(url, **_options):
        if not url.endswith("/admin/api/status"):
            raise AssertionError(f"Unexpected Overview request: {url}")
        return io.BytesIO(json.dumps(payload).encode())

    def journal_response(args, **_options):
        assert args[0] == "journalctl"
        return subprocess.CompletedProcess(args, 0, stdout=journal, stderr="")

    monkeypatch.setattr(urllib.request, "urlopen", status_response)
    monkeypatch.setattr(subprocess, "run", journal_response)
    app = AppTest.from_file(str(ROOT / "dashboard" / "superlite_console.py"))
    st.cache_data.clear()
    app.run(timeout=15)
    st.cache_data.clear()
    assert not app.exception
    overview = "\n".join(str(markdown.value) for markdown in app.markdown)
    assert "Armed · LIVE" in overview
    assert (
        "CE: Low market activity" in overview and "PE: Low market activity" in overview
    )
    assert "Trade events" not in overview and "Log realised" not in overview
    assert not app.button
