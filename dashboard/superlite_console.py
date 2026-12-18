"""Purpose: Render the low-memory read-only Streamlit operations console.

Responsibilities:
- Show readiness and current decision evidence before the bounded journal.
- Separate filtered journal observations from verified execution and release state.
- Display labels distinguish missing evidence from confirmed broker state.

Boundaries: Console does not run strategy, orders or release activation.
Safety: A responsive UI is not proof that the live trading engine is ready.
"""

from __future__ import annotations

import html
import json
import os
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st

from dashboard.superlite_events import (
    DECISION_EVENTS,
    ORDER_JOURNAL_EVENTS,
    csv_bytes,
    deduplicate_events,
    filter_events,
    parse_event,
    recent_entry_blocks,
)
from nifty_scalper_bot.admin_install_proof_display import install_proof_display

IST = ZoneInfo("Asia/Kolkata")
ADMIN_API = os.getenv("BOT_ADMIN_API_URL", "http://127.0.0.1:8081").rstrip("/")
_configured_admin = os.getenv("BOT_ADMIN_PUBLIC_URL", "").strip()
_parsed_admin = urllib.parse.urlsplit(_configured_admin)
_public_ip = os.getenv("BOT_PUBLIC_IP", "65.0.255.84").strip() or "65.0.255.84"
# Never direct a broker token to a legacy plain-HTTP port or retired IP.
# Honor explicit custom HTTPS hostnames.
if (
    not _configured_admin
    or _parsed_admin.scheme != "https"
    or _parsed_admin.hostname in {"15.206.3.6", _public_ip}
):
    ADMIN_PUBLIC = f"https://{_public_ip}/admin#session"
else:
    ADMIN_PUBLIC = _configured_admin
SERVICE = os.getenv("BOT_SERVICE_NAME", "niftybot")
LOW_MEMORY_MODE = os.getenv("BOT_CONSOLE_LOW_MEMORY_MODE", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
STATUS_TTL = max(
    3,
    int(os.getenv("BOT_CONSOLE_STATUS_TTL_SECONDS", "10" if LOW_MEMORY_MODE else "6")),
)
EVENT_TTL = max(
    5, int(os.getenv("BOT_CONSOLE_EVENT_TTL_SECONDS", "15" if LOW_MEMORY_MODE else "8"))
)
MAX_JOURNAL_LINES = max(
    100,
    min(
        int(
            os.getenv(
                "BOT_CONSOLE_MAX_JOURNAL_LINES", "300" if LOW_MEMORY_MODE else "650"
            )
        ),
        1000,
    ),
)

st.set_page_config(page_title="NIFTY Live", page_icon="⚡", layout="wide")
st.markdown(
    """
<style>
.block-container{max-width:76rem;padding-top:1.4rem}
.status-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(9rem,1fr));
gap:.55rem;margin:.6rem 0}
.status-card{border:1px solid #64748b;border-radius:.75rem;
padding:.65rem .8rem;min-width:0}
.status-label{font-size:.79rem;letter-spacing:.025em}
.status-value{font-weight:700;overflow-wrap:anywhere}
.decision{border-left:.3rem solid #e9ae48;padding:.55rem .85rem;margin:.75rem 0}
.decision h2{font-size:1.18rem;margin:0 0 .25rem}
.decision p{margin:.3rem 0}
.journal{border:1px solid #64748b;border-radius:.65rem;max-height:38rem;overflow:auto}
.journal-row{padding:.55rem .7rem;border-bottom:1px solid #64748b;font-size:.875rem}
.journal-row:last-child{border-bottom:0}
.journal-row time{font-variant-numeric:tabular-nums}
.journal-row .message{margin:.25rem 0 0;overflow-wrap:anywhere}
@media(max-width:550px){
.block-container{padding:1.15rem .9rem 1rem}
.status-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
.status-card{padding:.55rem .65rem}.journal-row{font-size:.84rem}}
</style>
""",
    unsafe_allow_html=True,
)


def _get_json(path: str) -> dict:
    try:
        with urllib.request.urlopen(ADMIN_API + path, timeout=1.4) as response:
            value = json.loads(response.read().decode("utf-8"))
            return (
                value
                if isinstance(value, dict)
                else {"engine_http_status": "ADMIN API INVALID RESPONSE"}
            )
    except TimeoutError:
        return {"engine_http_status": "ADMIN API UNREACHABLE"}
    except (OSError, ValueError, urllib.error.URLError):
        return {"engine_http_status": "ADMIN API UNREACHABLE"}


@st.cache_data(ttl=STATUS_TTL, show_spinner=False)
def status_snapshot() -> dict:
    return _get_json("/admin/api/status")


@st.cache_data(ttl=STATUS_TTL, show_spinner=False)
def service_health_snapshot() -> dict:
    """Read only independent host-local HTTP liveness, not trading readiness."""
    return _get_json("/admin/api/service-health")


@st.cache_data(ttl=EVENT_TTL, show_spinner=False)
def recent_events(lines: int = MAX_JOURNAL_LINES) -> tuple[list[dict[str, str]], bool]:
    count = max(100, min(lines, MAX_JOURNAL_LINES))
    try:
        result = subprocess.run(
            ["journalctl", "-u", SERVICE, "-n", str(count), "--no-pager", "-o", "cat"],
            capture_output=True,
            text=True,
            timeout=3 if LOW_MEMORY_MODE else 5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return [], False
    if result.returncode:
        return [], False
    return (
        deduplicate_events(
            event for line in result.stdout.splitlines() if (event := parse_event(line))
        ),
        True,
    )


def _escape(value: object) -> str:
    return html.escape(str(value))


def card(label: str, value: object) -> str:
    return (
        f'<div class="status-card"><div class="status-label">{_escape(label)}</div>'
        f'<div class="status-value">{_escape(value)}</div></div>'
    )


def status_cards(*items: tuple[str, object]) -> None:
    st.markdown(
        '<div class="status-grid">' + "".join(card(*item) for item in items) + "</div>",
        unsafe_allow_html=True,
    )


def _age_label(seconds: object) -> str:
    if (
        isinstance(seconds, (int, float))
        and not isinstance(seconds, bool)
        and 0 <= seconds < 86400
    ):
        return f"{seconds:.0f} s ago"
    return "Unknown"


def _display_reason(reason: str) -> str:
    return {
        "regime_low_activity": "Low market activity",
        "regime_transition_unconfirmed": "Market regime still confirming",
        "regime_unknown": "No confirmed market regime",
        "futures_range_evidence_unverified": "Futures range evidence incomplete",
        "orb_entry_window_expired": "Opening-range entry window closed",
        "no_independent_flow_confirmation": "Order flow did not confirm",
    }.get(reason, reason.replace("_", " ").strip().capitalize() or "Unknown")


def render_overview(status: dict) -> None:
    now = datetime.now(IST)
    recon = status.get("reconciliation") or {}
    broker = {
        "authenticated": "Authenticated",
        "invalid": "Authentication failed",
    }.get(status.get("broker_authenticated"), "Unknown")
    if recon.get("failed"):
        recon_state = "Failed"
    else:
        recon_state = "Reconciled" if status.get("reconciled") is True else "Unknown"
    live = status.get("engine_liveness") or {}
    if status.get("quiet") is True:
        engine = "Quiet mode"
    elif live.get("responsive") is True:
        engine = "Running" if live.get("loaded") is True else "Not loaded"
    elif status.get("engine_loaded") is True:
        engine = "Running"
    else:
        engine = status.get("engine_http_status") or "Engine status unknown"
    armed = (
        status.get("live_orders_armed")
        if status.get("engine_http_responsive") is True
        else None
    )
    entry = "Armed" if armed is True else "Not armed" if armed is False else "Unknown"
    mode = status.get("mode") or "Unknown"
    status_cards(
        ("Engine", engine),
        ("Live entry", f"{entry} · {mode}"),
        ("Broker", broker),
        ("Position check", recon_state),
    )
    seen = status.get("status_checked_at")
    age = now.timestamp() - seen if isinstance(seen, (int, float)) else None
    as_of = (
        datetime.fromtimestamp(seen, IST).strftime("%H:%M:%S IST")
        if isinstance(seen, (int, float)) and age is not None and 0 <= age < 86400
        else "unknown or stale"
    )
    st.caption(f"Engine snapshot: {as_of} · {_age_label(age)}")
    blockers = status.get("blockers") or []
    if blockers:
        st.warning(
            "Engine restrictions: "
            + ", ".join(_display_reason(str(x)) for x in blockers)
        )
    unprotected = recon.get("unprotected_positions")
    if (
        isinstance(unprotected, list)
        and unprotected
        and status.get("engine_http_responsive") is True
    ):
        st.error(f"Reconciliation flagged {len(unprotected)} unprotected position(s).")

    st.subheader("Entry decisions")
    score = status.get("trade_scorecard") or {}
    selected = status.get("selected") or {}
    # Do not promote a historical log-selected contract into a current decision.
    source = status.get("selected_source") or ""
    selected_live = (
        selected if source.startswith(("health_trading.", "trading_status.")) else {}
    )
    want_decisions = bool(
        selected_live and score.get("available") and not blockers and armed is True
    )
    rows, available = recent_events() if want_decisions else ([], True)
    blocks = recent_entry_blocks(rows, selected_live, now)
    if blocks:
        reasons = {_display_reason(x["reason"]) for x in blocks}
        heading = (
            next(iter(reasons))
            if len(reasons) == 1
            else "Selected contracts had different entry blocks"
        )
        latest = max(row["timestamp_ist"] for row in blocks)
        sides = " · ".join(
            f'{x["side"]}: {_display_reason(x["reason"])}' for x in blocks
        )
        st.markdown(
            f'<section class="decision"><h2>{_escape(heading)}</h2>'
            f"<p>{_escape(sides)}</p>"
            f"<p>Recent gate decisions · {_escape(latest)}</p></section>",
            unsafe_allow_html=True,
        )
    elif score.get("available"):
        pipeline = status.get("trade_pipeline") or {}
        state = {
            "NOT_ARMED": "Engine is not armed for live entry",
            "EVALUATION_PENDING": "Waiting for strategy evaluations",
            "SIGNAL_WAITING": "No qualifying trigger reported since engine start",
            "CANDIDATE_NOT_APPROVED": "No candidate approved since engine start",
            "CANDIDATE_SEEN_HISTORICALLY": "Approval logged; see broker orders",
        }.get(pipeline.get("stage"), "Current entry decision unavailable")
        st.info(state)
    else:
        st.warning("Strategy telemetry unavailable (UNKNOWN).")
    if not available:
        st.caption(
            "Journal unavailable; recent gate and event evidence cannot be confirmed."
        )
    if score.get("available"):
        status_cards(
            (
                "Market regime",
                str(score.get("market_regime") or "Unknown").replace("_", " "),
            ),
            ("Last evaluation", _age_label(score.get("runner_last_eval_age_sec"))),
        )
        with st.expander("Strategy evidence and risk"):
            if selected:
                st.write(
                    "Selected contracts",
                    {k: selected.get(k) for k in ("atm", "ce", "pe")},
                )
                st.caption(f"Selection source: {source or 'unknown'}")
            if blocks:
                st.dataframe(blocks, hide_index=True, width="stretch")
            st.caption("Counters reset on restart. Rejections count evaluations.")
            st.json(score)


def render_journal() -> None:
    rows, available = recent_events()
    kind = st.selectbox(
        "Show", ("Decisions", "Orders & fills", "Errors & warnings", "All")
    )
    query = st.text_input("Find in journal", placeholder="Symbol, reason or trace ID")
    limit = st.selectbox("Maximum rows", (25, 50, 100), index=1)
    if kind == "Decisions":
        rows = [
            r
            for r in rows
            if r.get("type") in {"SIGNAL", "RISK"} or r.get("event") in DECISION_EVENTS
        ]
    elif kind == "Orders & fills":
        rows = [
            r
            for r in rows
            if r.get("type") == "TRADE" or r.get("event") in ORDER_JOURNAL_EVENTS
        ]
        st.caption(
            "Journal events are not broker-confirmed fill totals or session P&L."
        )
        st.link_button("Open Zerodha orders", "https://kite.zerodha.com/orders")
    elif kind == "Errors & warnings":
        rows = [r for r in rows if r.get("type") in {"ERROR", "WARNING"}]
    rows = filter_events(rows, "ALL", query)[-limit:]
    if not available:
        st.warning("Journal unavailable. This does not mean there were no events.")
    elif not rows:
        st.info("No matches in the recent journal window.")
    else:
        st.caption(f"{len(rows)} recent rows shown. Not a full-session ledger.")
        body = "".join(
            f'<article class="journal-row"><time>{_escape(r["timestamp_ist"])}</time>'
            f' · <strong>{_escape(r["type"])}</strong>'
            f'<p class="message">{_escape(r["message"])}</p></article>'
            for r in reversed(rows)
        )
        st.markdown(f'<div class="journal">{body}</div>', unsafe_allow_html=True)
        stamp = datetime.now(IST).strftime("%Y%m%d-%H%M")
        st.download_button(
            "Export shown events",
            csv_bytes(rows),
            f"nifty-events-{stamp}.csv",
            "text/csv",
        )


def render_operations(status: dict) -> None:
    release = status.get("updater") or {}
    status_cards(
        ("Engine build", status.get("running") or "Unknown"),
        ("Checked-out build", status.get("checkout_sha") or "Unknown"),
        ("Locally cached main", status.get("remote") or "Unknown"),
        ("Release state", str(release.get("state") or "Unknown").replace("_", " ")),
    )
    if status.get("runtime_checkout_mismatch") is True:
        st.warning("The running build does not match the checkout.")
    if status.get("stale") is True:
        st.info("The running build differs from the locally cached main revision.")
    if release.get("updated_at"):
        st.caption(f'Updater last reported: {release["updated_at"]}')
    st.link_button("Open secure admin", ADMIN_PUBLIC)
    st.link_button("Paste request token", ADMIN_PUBLIC)
    st.caption("Use secure admin to request changes. Queued does not mean deployed.")
    with st.expander("Technical details"):
        proof = status.get("install_proof_display") or install_proof_display(
            status.get("install_proof") or {}
        )
        memory = (status.get("host_memory") or {}).get("mem_used_pct")
        st.write("Host memory (%)", memory if memory is not None else "Unknown")
        st.json(proof)
        st.json(status)
    if st.toggle("Check host service liveness", value=False):
        services = service_health_snapshot()
        if services and not services.get("engine_http_status"):
            st.json(services)
        else:
            st.warning("Host service liveness unavailable.")
        st.caption(
            "Local service health does not prove broker readiness or internet access."
        )


st.title("NIFTY Live")
view = st.radio(
    "View",
    ("Overview", "Journal", "Operations"),
    horizontal=True,
    label_visibility="collapsed",
)
auto = st.toggle("Auto-refresh every 30 seconds", value=False)
st.caption("Read-only review · IST")


def render() -> None:
    if view == "Journal":
        render_journal()
    elif view == "Operations":
        render_operations(status_snapshot())
    else:
        render_overview(status_snapshot())


if auto and hasattr(st, "fragment"):
    st.fragment(run_every="30s")(render)()
else:
    render()
