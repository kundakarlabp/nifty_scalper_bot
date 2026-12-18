"""Purpose: Render the low-memory read-only Streamlit operations console.

Responsibilities:
- Show the live session, selected contracts, strategy evidence and bounded journal
  in one system-themed page. Keep deployment details visible without a view switch.
- Separate journal observations from verified execution and release state.
- Display labels distinguish missing evidence from confirmed broker state.

Boundaries: Console does not run strategy, orders or release activation.
Safety: A responsive UI is not proof that the live trading engine is ready.
"""

from __future__ import annotations

import html
import json
import os
import re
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
.block-container{max-width:80rem;padding-top:1.25rem}
:root{color-scheme:light dark;--nifty-border:#8491a3;--nifty-accent:#824a00}
@media(prefers-color-scheme:dark){
:root{--nifty-border:#526175;--nifty-accent:#e9ae48}}

.status-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(9rem,1fr));
gap:.55rem;margin:.6rem 0}
.status-card{border:1px solid var(--nifty-border);border-radius:.7rem;
background:color-mix(in srgb,currentColor 4%,transparent);
padding:.6rem .7rem;min-width:0}
.status-label{font-size:.79rem;letter-spacing:.025em}
.status-value{font-weight:700;overflow-wrap:anywhere}
.decision{border-left:.3rem solid var(--nifty-accent);
padding:.55rem .85rem;margin:.75rem 0}
.decision h2{font-size:1.18rem;margin:0 0 .25rem}
.decision p{margin:.3rem 0}
.journal{border:1px solid var(--nifty-border);border-radius:.65rem;
max-height:38rem;overflow:auto}
.journal-row{padding:.55rem .7rem;border-bottom:1px solid var(--nifty-border);
font-size:.875rem}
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


def render_session(
    status: dict, rows: list[dict[str, str]], available: bool, now: datetime
) -> None:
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
    selected = status.get("selected") or {}
    source = status.get("selected_source") or ""
    blockers = status.get("blockers") or []
    if status.get("quiet") is True or {
        "market_closed",
        "exchange_holiday",
        "outside_session",
    }.intersection(blockers):
        session = "Closed / quiet"
    elif armed is True:
        session = "Open"
    else:
        session = "Unknown"
    status_cards(
        ("Session", session),
        ("Engine", engine),
        ("Live entry", f"{entry} · {mode}"),
        ("Broker", broker),
        ("Position check", recon_state),
        ("ATM strike", selected.get("atm") or "Unknown"),
        ("Selected CE", selected.get("ce") or "Unknown"),
        ("Selected PE", selected.get("pe") or "Unknown"),
    )
    seen = status.get("status_checked_at")
    age = now.timestamp() - seen if isinstance(seen, (int, float)) else None
    as_of = (
        datetime.fromtimestamp(seen, IST).strftime("%H:%M:%S IST")
        if isinstance(seen, (int, float)) and age is not None and 0 <= age < 86400
        else "unknown or stale"
    )
    st.caption(f"Engine snapshot: {as_of} · {_age_label(age)}")
    if source:
        label = (
            "Latest journal selection"
            if source.startswith("journal:")
            else "Engine selection"
        )
        st.caption(f"{label}: {source}")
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
    # Do not promote a historical log-selected contract into a current decision.
    selected_live = (
        selected if source.startswith(("health_trading.", "trading_status.")) else {}
    )
    want_decisions = bool(
        selected_live and score.get("available") and not blockers and armed is True
    )
    blocks = recent_entry_blocks(rows, selected_live, now) if want_decisions else []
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
        strategy = status.get("strategy_readiness") or {}
        orb = strategy.get("ORBPro") or {}
        smc = strategy.get("SMC") or {}
        vwap = strategy.get("VWAPPro") or {}
        needed = vwap.get("required_bars", "?")
        ce_bars = (vwap.get("ce") or {}).get("usable_bars", "?")
        pe_bars = (vwap.get("pe") or {}).get("usable_bars", "?")
        status_cards(
            (
                "Market regime",
                _display_reason(str(score.get("market_regime") or "Unknown")),
            ),
            ("Last evaluation", _age_label(score.get("runner_last_eval_age_sec"))),
            ("ORB range", _display_reason(str(orb.get("state") or "Unknown"))),
            ("SMC setup", _display_reason(str(smc.get("state") or "Unknown"))),
            ("VWAP history", f"CE {ce_bars}/{needed} · PE {pe_bars}/{needed}"),
            (
                "Candidates since start",
                observed(score.get("candidate_generated_since_start")),
            ),
            (
                "Approved since start",
                observed(score.get("candidate_approved_since_start")),
            ),
            ("Per-trade risk budget", rupees(score.get("per_trade_budget_rupees"))),
            ("Daily loss cap", rupees(score.get("daily_loss_cap_rupees"))),
        )
        reasons = score.get("top_no_vote_reason_by_strategy") or {}
        if reasons:
            st.caption("Recent strategy checks (evaluations, not unique setups)")
            st.write(
                " · ".join(
                    f"{name}: {_display_reason(str(info.get('reason') or 'Unknown'))}"
                    for name, info in reasons.items()
                    if isinstance(info, dict)
                )
            )


def observed(value: object) -> object:
    return value if value is not None else "Unknown"


def rupees(value: object) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"₹{value:,.2f}"
    return "Unknown"


def _recent_close_subtotal(
    rows: list[dict[str, str]], now: datetime
) -> tuple[str, str]:
    # Same-day subset of the bounded journal, not canonical realized P&L.
    closes: dict[str, float] = {}
    date_key = now.strftime("%Y-%m-%d")
    for row in rows:
        if row.get("event") != "BRACKET_CLOSED" or not row["timestamp_ist"].startswith(
            date_key
        ):
            continue
        message = row["message"]
        bracket = re.search(r"\bbracket_id=([^\s,}]+)", message)
        pnl = re.search(r"\bpnl=(-?\d+(?:\.\d+)?)(?:\s|$)", message)
        if bracket and pnl:
            closes[bracket.group(1)] = float(pnl.group(1))
    if not closes:
        return "No close records", "No close records"
    return str(len(closes)), f"{rupees(sum(closes.values()))} (recent logs)"


def render_journal(rows: list[dict[str, str]], available: bool, now: datetime) -> None:
    st.subheader("Recent logs")
    closes, pnl = (
        _recent_close_subtotal(rows, now) if available else ("Unknown", "Unknown")
    )
    status_cards(
        ("Recent journal rows", len(rows) if available else "Unknown"),
        (
            "Recent signal logs",
            sum(r.get("type") == "SIGNAL" for r in rows) if available else "Unknown",
        ),
        (
            "Recent order-related logs",
            sum(r.get("type") == "TRADE" for r in rows) if available else "Unknown",
        ),
        (
            "Recent error logs",
            sum(r.get("type") == "ERROR" for r in rows) if available else "Unknown",
        ),
        ("Recent closed brackets", closes),
        ("Close P&L subtotal", pnl),
    )
    st.caption("Recent log window only. Broker order history is the source for fills.")
    filters = st.columns((1, 2, 1))
    kind = filters[0].selectbox(
        "Show", ("All", "Decisions", "Orders & fills", "Errors & warnings")
    )
    query = filters[1].text_input(
        "Find in journal", placeholder="Symbol, reason, trace ID"
    )
    limit = filters[2].selectbox("Maximum rows", (25, 50, 100), index=1)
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


def render_deployment(status: dict) -> None:
    st.subheader("Build and service status")
    release = status.get("updater") or {}
    proof = status.get("install_proof_display") or install_proof_display(
        status.get("install_proof") or {}
    )
    memory = (status.get("host_memory") or {}).get("mem_used_pct")
    hooks = proof.get("hook_counts") or {}
    missing = proof.get("missing")
    if not isinstance(missing, list):
        missing = None
    status_cards(
        ("Engine build", status.get("running") or "Unknown"),
        ("Checked-out build", status.get("checkout_sha") or "Unknown"),
        ("Locally cached main", status.get("remote") or "Unknown"),
        ("Release state", str(release.get("state") or "Unknown").replace("_", " ")),
        ("Host memory", f"{memory}%" if memory is not None else "Unknown"),
        ("Hardening", proof.get("label") or "Unknown"),
        (
            "Installed hooks",
            f"Core {hooks.get('core_app', '?')} · Data {hooks.get('datahub', '?')}",
        ),
        (
            "Missing hardening",
            (
                ", ".join(str(row) for row in missing)
                if missing
                else (
                    "None"
                    if missing == [] and proof.get("all_installed") is True
                    else "Unknown"
                )
            ),
        ),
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
    st.link_button("Open Zerodha orders", "https://kite.zerodha.com/orders")
    with st.expander("Raw diagnostics (optional)"):
        st.json(status)


st.title("NIFTY Live")
header = st.columns((2, 1))
header[0].caption("Live status, selected contracts and logs · IST")
auto = header[1].toggle("Auto-refresh", value=not LOW_MEMORY_MODE)
refresh = (
    header[1].selectbox("Refresh interval", (20, 30, 60, 120), index=1) if auto else 30
)


def render() -> None:
    status = status_snapshot()
    rows, available = recent_events()
    now = datetime.now(IST)
    render_session(status, rows, available, now)
    render_journal(rows, available, now)
    render_deployment(status)


if auto and hasattr(st, "fragment"):
    st.fragment(run_every=f"{refresh}s")(render)()
else:
    render()
