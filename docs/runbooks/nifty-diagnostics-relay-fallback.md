# NIFTY production diagnostics: Supabase-first, no relay dependency

**Operating rule (20 November 2026):** For routine live logs or runner questions, read the existing private Supabase heartbeat and archive; for public IP reachability, attempt a single bounded direct probe if supported. When direct access is blocked, **stop retrying the same network path** and continue with Supabase. Do not ask for a backend, SSH, additional hosting, or an AppDeploy restart merely to read logs. The canonical network and release policy is [Production HTTP access](../ops/PRODUCTION_HTTP_ACCESS.md).

## Scope and classification

Production engine: `65.0.255.84:8080`; admin: `:8501`.
AppDeploy diagnostic relay (existing v15; preserve deployment):
`https://api-v2.appdeploy.ai/app/nifty-endpoint-probe-qspiq0/api/nifty/`.
On 2026-11-19, `/livez`, `/health`, `/status`, and `/logs` returned HTTP 404
with body `{"error":"Backend not found"}` from AppDeploy. The platform host
also returned its own 404 for an unrelated `/health` path. A relay 404 is a
routing/backend-binding failure, **not proof that the trading engine is down**.
The AppDeploy relay is a historical optional path, **not** a prerequisite for status or log inspection. Its `Backend not found` response does not imply AWS failure. Preserve existing AppDeploy v15 unchanged; if its own operation is ever needed, examine authorization, active backend binding, revision, and route with its owner separately. No replacement relay, SSH, or new paid service is necessary for the documented log workflow.

## Primary read-only evidence source

The Lightsail host reports a heartbeat approximately every 120 seconds and stores periodic, **partial** market-day journald archives in existing Supabase project `dehdptgkqbrkyzyodicd`. Use authenticated Supabase SQL access; do not expose log tables publicly or add a new API. Include heartbeat age and archive age in results, and compare `build_sha` with GitHub main before claiming a release is current. A normal after-hours AUTO quiet mode is not a failure; a stale or missing heartbeat is `UNKNOWN`, not verified downtime.

The current market-day archive can lag behind live execution. Supabase does not prove external public ingress, exchange-side orders, or instantaneous tick-by-tick market data.

### Heartbeat: engine/streamlit health and build identity

```sql
select observed_at, received_at, source, build_sha,
       engine_healthy, http_status, trading_status, blockers,
       release_state, admin_http_responsive, streamlit_http_responsive
from public.nifty_runtime_heartbeat
order by observed_at desc
limit 1;
```

### Archive freshness and candidate suppression

```sql
select trading_date, captured_at, last_log_at, build_sha, finalized,
       line_count, (summary->'startup_audit'->>'observed_startup_count')::integer
           as observed_startups
from public.nifty_daily_market_logs
order by trading_date desc limit 3;
```

### Bounded latest 500 runner lines (archive, not guaranteed to be real-time)

```sql
with archived as (
    select log_text, captured_at
    from public.nifty_daily_market_logs
    order by trading_date desc limit 1
),
lines as (
    select captured_at, line_no, log_line
    from archived
    cross join lateral regexp_split_to_table(log_text, E'\\n')
        with ordinality as l(log_line, line_no)
)
select captured_at, line_no, left(log_line, 1500) as log_line
from lines where log_line like '%RUNNER%'
order by line_no desc limit 500;
```

The archive is a delayed observer; `captured_at` and `last_log_at` must be shown
when claiming freshness. A healthy heartbeat and an old archive do not prove
current live evaluation. Do not infer order-book integrity or broker positions
from an HTTP health code.

## WebSocket 1006 during application shutdown

2026-11-19 10:10:40 IST: `Stopping niftybot.service`.
10:10:41-42: application/runner orderly shutdown.
10:10:43: KiteTicker transport emitted 1006 close-handshake timeout; no independent
evidence of a spontaneous mid-trade market-data outage.
10:10:50: replacement build launched; startup completed.
Classify shutdown callbacks separately from unexpected active-session 1006.
Unexpected active disconnects must still fail closed and reconnect.

## Candle-history diagnostic contract

`RUNNER_HISTORY_CONSISTENCY` must report **both** count-based readiness
and an actual bounded comparison of canonical MDM, runner projection and
indicator projection, aligned by completed UTC minute. Compare open/high/low/
close/volume with a fixed numeric tolerance, not only the number of candles.
If a projection differs, reseed from canonical and inspect again. Never
overwrite canonical CandleEngine with runner-derived values, synthesize a
missing candle, or treat a repaired divergence as a profitable entry.

## Risk calculation versus operator rupee ceiling

As of 2026-11-19, available funds were INR 15,699.00 and source-configured
LIVE per-trade/daily policies were 5%; INR 784.95 is exact arithmetic.
The previously stated INR 773.00 ceiling is **not** equivalent. The existing
`RiskManager._configured_daily_loss_cap` does enforce the smaller of percent
and positive absolute cap, via the `RISK__MAX_DAY_LOSS`/
`RISK_MAX_DAY_LOSS` operator env setting.

If the INR 773.00 absolute ceiling is authoritative, configure
`RISK__MAX_DAY_LOSS=773.0` in the production operator environment after
reconciling live broker positions/pending orders and protective exits.
**Changing a GitHub example file does not modify the running environment**.
Confirm the running risk snapshot and `max_day_loss` before stating that the
ceiling is enforced. On an already-traded day, the risk circuit intentionally
freezes its original daily cap to avoid rebasing against reduced free cash;
a tightened policy requires explicit safe cutover validation.

## Routine Zerodha reconciliation without a browser

The existing market-day archive job reads Kite Connect day orders, day trades
and net positions on Lightsail, using the running bot's existing session. It
includes timestamped `BROKER_RECONCILIATION` observations (aggregate counts
only). In-session observations are retained in the existing service journal so
quiet-mode finalization cannot erase them. Scheduled
GitHub runners neither log into Kite nor receive broker credentials. The
existing Kite Connect session renewal still applies.

Read the latest private archive for the session:

```sql
select trading_date, captured_at, build_sha,
       (select substring(line from 'BROKER_RECONCILIATION ([^\n]+)')
        from regexp_split_to_table(log_text, E'\\n') with ordinality as t(line, n)
        where line like '%BROKER_RECONCILIATION %'
        order by n desc limit 1) as reconciliation
from public.nifty_daily_market_logs
where trading_date = (now() at time zone 'Asia/Kolkata')::date;
```

Use the embedded UTC `observed_at` for evidence freshness, not the archive
timestamp. The latest retained in-session sample need not be a market-close
or current broker read. A missing, unavailable or stale report does not prove a flat
account. The scope is NIFTY options only (not holdings or GTT). A fill without a
matching local entry/exit order ID may be manual/external or a delayed/missing
journal entry. The broker's three reads are not atomic; differing order and
trade quantities are labeled inconsistent and are checked again on the next
existing archive tick. Only a matching resting stop is counted; an OPEN
triggered limit order does not count. With no open position, protection was
not exercised. Nothing in the report authorizes or changes a trade. The
`local_terminal_ledger_links` audit compares exact flagged IDs to the sampled
local journal (up to 1,000 rows), publishing counts only. A link to a complete
closed journal row is not broker identity, accounting, or protection proof.
Missing or ambiguous links remain unresolved; the audit cannot clear the gate.
