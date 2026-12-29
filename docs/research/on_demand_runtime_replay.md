# On-demand historical collection and production replay

The admin dashboard has two actions: **Start research** collects and caches broker
candles, runs component research and attempts recorded-feed replay; **Replay
recorded sessions** runs only the captured production feed, without broker login.
Requests cover 1–90 prior calendar days. Jobs share a single-flight lock. Replay
sessions normally have a ten-minute timeout and a total 25-minute replay budget.
Pinned local range and adaptive VWAP distance pairs at 25 bps reserve up to
two hours per selected epoch (maximum two). Each arm gets 60 seconds plus
20 ms per recorded event, bounded between 750 and 3600 seconds and by the
remaining deadline. The baseline may use at most half the time left after
preflight. These are compute ceilings, independent of the simulated clock.
Both children verify the shared audit digest and still validate epoch
integrity before execution. The off-market gate reserves the full job and grace
periods. Remaining sessions are reported as deferred. No replay worker receives operator credentials.

The live market-data owner records delivered normalized observations under the
persistent data directory (`replay_archive`). Capture is enabled by default;
`REPLAY_CAPTURE_ENABLED=false` disables it. Snapshots preserve contract catalog,
basket identity, finalized warm-up candles, effective decision settings, runner
configuration, initial balance and release identity. Tick records preserve depth,
OI, source and timestamps as delivered. Writer queue and session size are bounded.
Capture failure never stops trading, but invalidates replay evidence. `/status`
exposes pending, written, dropped and failed capture counts. Archive files contain
market data and decision settings, not broker credentials.

Historical collection includes spot, futures, selected options and neighboring
strikes across the nearest two available expiries. A persistent checksum-validated
cache reuses identical requests across jobs. Requests retry transient errors and
report missing candles explicitly. Instrument identity is retained with candles.
This does not recover deleted expired option history or historical quote depth.

Recorded replay initializes the actual application composition and uses its market
normalization, candle, indicator, strategy, readiness, risk, order and bracket
owners. The simulation uses the live strategy mode policy. A virtual clock advances
only after queued decision work drains. Socket access is blocked. Captured baskets
are installed without fetching new contracts; canonical registration establishes
the DataHub-to-runner delivery edge. Recorded-clock 30-second readiness checks
reuse the canonical owner rather than waiting for the next basket snapshot.
The isolated worker runs canonical reconciliation against the simulated broker
before each readiness check and drives the existing idle-candle flush owner
from recorded time, not real asyncio timer time. Captured history is imported
only when its minute has closed; explicit import failures stop the replay.
The history sync includes captured token identities and canonical selected
roles. Missing tape history still blocks readiness.
Delivered WS generation IDs are process-local: translation requires the current
desired symbol/token and matching generation transitions. Unsupported lifecycle
changes or regressing generations fail closed. Original archived records,
timestamps, prices and depth remain unchanged. Missing warm-up stays missing and
continues to block readiness. LIMIT execution respects observed top-level size,
slippage feasibility and cumulative fees. Reports include orders, modeled account
equity, fees, drawdown, open positions, capture SHA and decision diagnostics.

These reports are research candidates, not proof of full live equivalence. Prior
cooldown/risk/decision state is not restored; sessions starting with positions are
rejected. Basket choices are replayed rather than independently selected. Background
recovery and scheduling differ from live operation. Fills remain modeled. Missing
sessions, corrupt or truncated recordings, queue drops and unavailable prerequisites
are reported rather than replaced with invented quotes. Full historical fidelity
starts with data captured after this release; older component tests retain their
separate scope. Changing strategy parameters and demonstrating profitability requires
chronological holdout evaluation after valid session data is available.


## Exact completed-session captured-config baseline

The repository-owner request file may pin one completed IST session (only
`mode=runtime`, `days=1`) with:

```json
{"id":"research-20261104-captured-baseline-1d-01","days":1,"mode":"runtime","session_date":"2026-11-04","profile":"captured_baseline"}
```

The target must be no more than 89 days old and cannot be today before
**16:00 IST**. The actual tape must still pass original run/sequence and
sidecar validation; a finalized journal alone is insufficient. The guarded
production updater polls the existing request manifest and launches the
existing **isolated systemd research worker**, without broker credentials or
restarting the engine solely to run a backtest. Production captured-baseline
launches defer during 05:00–17:00 IST or when the remaining off-market budget
is insufficient. A deferred request is not consumed; a later poll may launch
it. An unpinned request retains its original resolved date window on later
polls of the same ID. A blocked deployment/worker must remain explicitly
blocked rather than reported as completed.

The `captured_baseline` profile **does not toggle the adaptive trailing
controller or any captured strategy settings**. Each isolated execution uses
the original snapshot's configuration, production-composition decision/risk/
bracket owners and next observed executable quote, once at each per-side
adverse-slippage stress of 10, 25 and 50 basis points. The existing paper fill
model applies bid/ask, available depth and modeled taxes/fees. Exact raw
`report.json` files retain orders, fill statuses, costs, positions, equity and
drawdown. The bounded job status summarizes after-cost modeled equity P&L,
fees, order count and unresolved open-position exposure. A source checksum
change or missing scenario fails closed. No recorded/live fill is inferred.

**Do not interpret** 10/25/50 bps scenarios as observed slippage, model
unverified gap-through-stop fills as guarantees, or infer statistically valid
net expectancy from one session. The existing independent rejected-setup
research is labelled separately; minute samples are not distinct trading
opportunities. Only exact-contract decisions with validated ask-to-bid paths
may enter structural outcome comparisons. Multi-day out-of-sample promotion
remains disabled.

## Structural v2 live policy and replay controls

The production composition selects the structural v2 classifier by default.
It uses completed-bar structure for intermediate ADX and directional volatility
through the existing regime manager and strategy taxonomy, preserving the
independent volatility/event veto, confirmed transitions, sizing limits and
all strategy, broker and order gates. This is an authorized live trial,
not an assertion of validated alpha. Set `REGIME_STRUCTURAL_V2_ENABLED=false`
in the existing operator configuration for a baseline rollback at the next
broker-safe release/restart; no order permission is controlled by this flag.

Recorded runtime replay deliberately pins `--regime-profile baseline` (CLI default)
or `--regime-profile structural_v2` for explicit classifier ablations. The existing
host captured-baseline and paired-adaptive jobs use `--regime-profile captured`,
which selects the archived effective regime policy for both exit arms. Older tapes
without a recorded policy retain a labelled `unrecorded_default` baseline, not a
claim of original configuration fidelity. Both use the same isolated owners;
the report records the requested profile, effective profile and provenance.

## Automatic read-only quote-fidelity preflight

Every invocation of `scripts/run_runtime_replay.py` now writes
`capture-fidelity.json` beside the existing modeled replay report **before**
running the unchanged production-composition replay. This is on-demand only;
the live trading loop, broker access, strategy settings and order flow remain
untouched. The preflight reads the already captured session and validates
writer integrity, process epochs, four-stream selected option/futures/spot
coverage, websocket provenance, two-sided bid/ask and five-level depth.

A missing, partial or corrupt archive produces a structured
`replay_capture_fidelity_preflight_unavailable` diagnostic, **not**
fabricated quote or fill data. The runtime replay still applies its original
strict checks and its own success/failure outcome. Even a high-quality
preflight is not broker-executable P&L and does not imply all exchange
messages arrived.

The production status relay only confirms writer counters; it does not expose
the archived JSONL bytes. Therefore the current day's raw depth fidelity
cannot be declared validated based on HTTP status alone. The automatic
preflight gives the existing on-demand replay path a consistent place to
record that evidence whenever a completed session is processed.


## Paired adaptive trailing-stop replay — research only

The same existing offline worker can now compare the current canonical
trailing policy against the optional adaptive profit-lock controller, using
the exact same checksum-verified recorded session and paper fill engine.
No new production service, broker connection, password or paid data
subscription is required.

On the machine holding the real session and its integrity sidecars, run:

```sh
python scripts/run_runtime_replay.py \
  --session /private/replay_archive/2026-10-21.jsonl \
  --output /private/research/paired-2026-10-21 \
  --compare-adaptive \
  --stress-bps 10 25 50
```

This command is strictly **on demand**. Each scenario runs two isolated,
credential-sanitized no-network subprocesses of the production-composition
replay: `ADAPTIVE_PROFIT_LOCK_ENABLED=false` (the disabled *legacy research control*)
versus `true` (the adaptive policy). Actual broker LIVE defaults to adaptive-on
when no explicit operator override is present; the disabled control must **not**
be described as the deployed baseline without effective runtime evidence.
Environment and entry/exit choices remain
under the same captured strategy, risk and session policy. Replaying the
session does **not** activate adaptive trailing in the production engine.

Reports:

- `capture-fidelity.json`: the existing strict archive integrity and
  selected CE/PE/spot/futures quote-fidelity preflight;
- `baseline-10bps/report.json` and `adaptive-10bps/report.json` (and
  corresponding stress settings): modeled full-engine orders, costs and
  equity; and
- `paired-comparison.json`: matched-entry, matched-archive comparison
  with explicit blocker codes.

A numeric adaptive-vs-baseline delta is presented only if both runs use
identical archive SHA, event count, captured revision, **identical completed
BUY entries** (symbol, quantity, price and submission timestamp), have
complete observed selected quote context, and finish broker-simulation
flat. Different entries or open/partially filled positions are **UNRESOLVED**,
not silently dropped. A missing/incomplete replay tape blocks the comparison;
OHLC, MFE or a live-server status screenshot never substitutes for depth.

The actual paper broker model supplies order fees and adverse slippage. The
summary reports matched-entry net P&L, fees, modeled drawdown and sensitivity
to per-side slippage. This is still **not** validated exchange SL-LIMIT
execution, modification latency, queue-position feasibility, or proof of
broker-fill parity. It cannot be promoted automatically, even if all its
scenarios show a positive modeled delta. Require chronological non-overlapping
holdout days, validated costs, stop-limit gaps/partial-fill stress, and
independent live-market observation before considering live activation.


## Automated paired comparison of independently recorded process epochs

The existing `partition_replay_runs` owner first validates the complete
archive and its original writer-integrity sidecars. A single file may then
contain several **contiguous genuine recording process runs** after restarts.
Each epoch is replayed separately, never with inferred position or risk
continuity. Noncontiguous reentry of an earlier run_id is rejected.
Epochs with open positions at startup still fail their own validation.

The existing five-day `mode=runtime` research request now runs the merged
`--compare-adaptive --stress-bps 10 25 50` tool against every eligible
epoch, in isolated subprocesses with no network or live broker credentials.
The report stores the modeled comparison per `date` and `run_id`; a
missing quote tape, corrupt capture, differing entries, partial fills, or
unresolved broker simulation remains a failure, not a positive P&L delta.
The research budget and trading-session deployment guards are unchanged.
Reports are not a live-policy activation or proof of broker-executable alpha.

### Explicit Range VWAP replay trial

The single-session CLI accepts `--range-vwap` inside the dedicated offline
worker (`REPLAY_ISOLATED_PROCESS=true`). It lets Range VWAP submit modeled
entries to the existing simulated broker using the same reversal proofs and
cash-risk checks as the live pilot. It does not turn on real broker or network
access, change live authorizations, or modify the captured regime baseline.
It does not remove other captured strategies; attribute any result to the
verified strategy rather than labeling aggregate P&L as Range VWAP P&L.
Without this switch, the runner leaves Range VWAP context-only. Reports record
the explicit research switch; missing quotes and unfilled orders stay explicit.


### Coordinated local-center Range VWAP trial

Compare the existing session-VWAP control with one joint research candidate:

```sh
python scripts/run_runtime_replay.py --session "$TAPE" --output "$BASELINE" --regime-profile structural_v2 --range-vwap --slippage-bps 25
python scripts/run_runtime_replay.py --session "$TAPE" --output "$LOCAL" --regime-profile structural_v2 --range-vwap --range-vwap-local --slippage-bps 25
```

Use the existing isolated worker, separate empty output directories and the same
validated tape. The candidate tests 3 ATR rather than 1.5 ATR displacement for
intermediate ADX structural RANGE (same efficiency and crossings), and tests a
frozen rolling-center reclaim (payoff capped at any nearer forward session
VWAP) only when the session setup fails the center-gap
gate. It requires aligned confirmed canonical RANGE, completed persistent local
structure, the original exchange session VWAP provenance, same-quote stronger
option flow, the existing 1.75-or-higher net RR buffer and all existing entry,
stop, cost and cash-risk checks. It does not rearm earlier than the session
control or modify real-broker authorization. The baseline ignores inherited
local-replay flags. Compare strategy-attributed outcomes, not aggregate trade
counts; a classifier change can also affect other simulated strategies. Repeat
at 10 and 50 bps and on untouched chronological sessions. Fixture CI is not
profitability evidence, and no live promotion is authorized by this flag.

### Host-local paired range policy access

The existing repository request accepts `profile=paired_local_range` with
`mode=runtime`, one completed pinned date and one or two original epoch indexes.
It reuses the bounded off-market worker, strict upstream/sidecar partitioner and
paired replay at 25 bps per side. Both arms preserve the captured futures V3
policy and portfolio. Only the candidate enables the local center. Require
completed RangeVWAPReclaim evaluations on both arms. The structural V2 joint
trial above remains available from the CLI with an explicit profile.
Captured adaptive settings are identical. Unlike exit ablation, entries may
differ; aggregate results describe the full simulated engine, not isolated
Range VWAP alpha. No-entry pairs are labeled MODELED_NO_ENTRIES with no net
improvement delta. Invalid fidelity, open positions and unresolved orders fail
closed. Existing authenticated daily-log archival exports only bounded scalar
results, including archive digest, event count, candidate metrics and blockers.
Raw quote tapes remain on the production host; no new network service or cloud
credential is required. This is modeled research, not a live-promotion gate.


## Late off-market replay visibility and executable excursions

A quiet process without an in-memory finalized archive publishes only the
bounded `RESEARCH_RUNTIME_STATUS` / `RESEARCH_RUNTIME_SESSION` records through
the existing archive ingest receiver. The receiver updates the newest finalized
archive inside the requested date range, preserving its original journal,
market-session timestamps, startup audit and build SHA. Its existing summary
JSONB retains at most eight job reports (`runtime_research_reports`); each has
a separate observation time and original request ID. Missing archives and
concurrent updates are explicit failures; no replacement log is fabricated.
The receiver must be deployed before relying on this compatible sender path.

```sql
select trading_date, summary->'runtime_research_reports' as runtime_research_reports
from public.nifty_daily_market_logs
where summary ? 'runtime_research_reports'
order by trading_date desc limit 7;
```

Completed-trade research retains the existing LTP/fill-derived excursion metrics
separately from sampled full-quantity bid MFE/MAE. Per-sample quantity and age
proof is preserved in the existing outcome JSON. The shadow comparison excludes
quotes outside the held interval and refuses partial-quantity, out-of-order or
insufficiently covered paths. Observed bid extrema are not guaranteed fills or
complete exchange-stream extrema; historical rows without proof remain unverified.
No live stop, risk or entry policy changes are made.


### Directional VOLATILE VWAP eligibility trial (offline only)

Use the existing isolated worker on one independently verified original epoch,
with separate empty output directories and the same captured configuration:

```sh
python scripts/run_runtime_replay.py --session "$TAPE" --output "$CONTROL" --regime-profile captured --slippage-bps 25
python scripts/run_runtime_replay.py --session "$TAPE" --output "$CANDIDATE" --regime-profile captured --slippage-bps 25 --vwap-directional-volatile
```

Run inside the existing no-network/no-broker research environment. The opt-in
changes only VWAP regime eligibility with raw, stable and effective VOLATILE,
canonical regime permission, no transition, fresh agreeing spot/futures CE/PE,
confidence at least 0.80 and context age at most two seconds. Manager and native
VWAP use the same taxonomy predicate. Strict continuation, finalized-bar,
volume, geometry, direction, net-RR, OFI, affordability, stops and risk remain
binding; the neutral-slope exception stays TREND-only. Default runs override
any inherited flag to false; the candidate cannot change LIVE/PAPER/SHADOW.
Compare strategy-attributed completed orders, after-cost P&L and drawdown, with
unresolved or incomplete epochs excluded explicitly. Repeat at 10 and 50 bps
only when 25 bps evidence merits follow-up; validate on untouched later epochs.
Do not replace the active paired exit research request. No live promotion.

For the existing remote worker, use a new, date-pinned runtime request with
profile `paired_directional_volatile` and one or two original intact
`epoch_indexes` (25 bps per side). The paired CLI option
`--compare-directional-volatile --regime-profile captured --stress-bps 25`
uses the same integrity/fill checks and captures both arms' net equity P&L,
fees, drawdown, entry counts and divergence. These are whole-engine policy
results, not isolated VWAP trade attribution. Zero entries in both arms is
not evidence of a benefit. Leave the existing request unchanged until terminal
results have been preserved. Do not retry whole-day timeouts blindly.

Retained completed directional-VOLATILE paired reports already contain the
canonical runner and strategy-manager counters. The existing status reader
recovers bounded VWAP invocation/rejection counts and final runner counters
from the two original 25-bps arm reports when their digest, event count,
slippage, captured regime provenance and arm flag match. It exports at most
eight reason counts per arm, without raw reports, symbols or quote data.
Missing or mismatched local reports are explicitly unavailable. These are
repeated evaluation counts, not unique opportunities or a chronological trace;
if pre-manager decisions are not captured, the earliest event-level blocker
remains unverified. No tape rerun, manifest change or live admission change.

### Evaluation evidence before economic interpretation

The paired and captured-baseline economic summaries require a positive,
well-formed cumulative completed-strategy invocation count from each arm's
existing runner status. Missing/zero counters are explicitly unproven, even
if all recorded events were read or a report lists zero orders. The runner's
phase9_evaluation_count and tick_count are interval counters reset every 60
seconds; do not treat their final value as a lifetime total. Retained paired
reports can republish bounded runner state, last tick/evaluation age, symbol
count and cumulative completed-strategy totals without rerunning tapes.
Future isolated reports retain final canonical readiness blockers and existing
lifetime tick-delivery/dispatch counters. Final snapshots are not chronological
first-blocker proof. Original archived reports remain unchanged; economic
claims based on missing evaluation proof must be withheld. No replay request,
strategy threshold, live execution or readiness rule is changed.

### Adaptive VWAP continuation-distance trial (isolated only)

The v2 isolated adaptive-distance trial tests a coherent continuation distance
policy. The original v1 candidate extended the inner ATR limit while retaining
the outer percentage band. V2 also challenges that earlier percentage veto for
strict TREND continuation only, bounded by the existing context-adaptive ATR
ceiling. When the percentage veto is challenged, require a completed adjacent
pullback and rebreak, fresh original thesis, causal option volume, bid at or above
the completed candle high, and ask within both the adaptive ATR ceiling and
1.25 ATR of the prior candle high. Baseline, live settings, direction, regime,
OFI, risk and all other strategy subtypes remain unchanged. V2 is a different
candidate policy; do not pool its results with v1.

Use the existing paired worker with `--compare-vwap-adaptive-distance
--regime-profile captured --stress-bps 25` on a verified original epoch. Both
arms preserve the captured strategy portfolio and adaptive exit policy; only the
candidate enables `--vwap-adaptive-continuation-distance`. The existing host
request profile is `paired_vwap_adaptive_distance`, with one completed pinned
date and one or two original epoch indexes. Strict continuation must be enabled.
The flag is ignored outside the isolated no-network/no-broker replay, and baseline
runs explicitly disable inherited flags. The comparison requires completed VWAP
evaluations in both arms, matching tape provenance, resolved orders and flat
end positions. No automatic promotion or profitability claim is authorized.

### OFI reversal recovery research

Use `--compare-ofi-recovery --regime-profile captured --stress-bps 25` on a verified original epoch, or request the existing `paired_ofi_recovery` profile with a pinned completed session date and one or two original epoch indexes. The worker evaluates three arms once each on identical tape: fixed 15 seconds, adaptive 10 seconds when the existing sustained-OFI and strong-depth rules permit (otherwise 15 seconds), and evidence-driven release after at least three seconds with completed sustained same-side OFI, strong same-side depth and fresh eligible aligned context (otherwise 15 seconds). Only isolated replay explicitly pins these OFI settings; live defaults are unchanged. All arms preserve the captured strategy portfolio and exits, including SMC's second-observation proof. Both candidate comparisons share one fixed baseline and the existing integrity, positive evaluation, terminal-order and flat-position checks. The archived stress report distinguishes the adaptive and evidence-driven entry counts, fees, net P&L, net per completed entry and drawdown. No three-arm success is reported when either comparison is unresolved. Unavailable or incomplete recordings cannot establish net profitability; all outputs remain modeled research evidence, not a live policy recommendation.


### Opening ADX warm-up hypothesis (isolated only)

The December 8 opening audit found 21 verified current-session bars at 09:36
and 28 at 09:43. Do not weaken the completed-evidence gate or assume earlier
classification improves profit. Compare two single runs of the **same verified
original epoch**, using `--regime-profile captured --preserve-captured-portfolio
--slippage-bps 25`, adding `--opening-adx-warmup` only to the candidate.
Use separate empty output directories. The candidate can warm spot ADX only
during current-session bars 21–27, with a complete contiguous 28-bar tail ending
at the preceding weekday's 15:29 and aligned current-session displacement and
EMA direction. Missing prior evidence falls back to the baseline; holidays are
not inferred. The real overnight price gap remains in the experimental ADX.
Current-session EMA, ATR, futures volume, freshness, structural features and all
risk/execution gates remain unchanged. A report lists distinct completed bar
timestamps where the candidate actually supplied ADX. An empty list is not an
effective comparison. No live activation is supported by this option.


### Opening 25-bar futures trend ablation (historical control)

Structural V3 is now the owner-authorized LIVE default; captured V3 tapes
restore that policy, and older tapes default to the prior futures policy.
Use the opening-only ablation on a pre-V3 capture; it does not turn on the
adaptive efficiency or neutral-broad nested-range routes.

On one checksum-verified opening epoch, compare two single runs with
`--regime-profile captured --preserve-captured-portfolio --futures-led-regime
--slippage-bps 25`, using separate empty output directories and adding
`--futures-opening-25` only to the candidate. The trial uses a genuine 25-bar
window only while 25–29 contiguous futures bars are available, and permits only
the existing structural TREND test. Two rolling traded-volume VWAP anchors
already require 25 bars. Do not substitute shorter or missing bars; keep 2 ATR,
0.35 efficiency, EMA direction, VWAP corroboration, spot/futures timestamp
alignment, two completed confirmations and independent hazards unchanged.
From 30 bars both runs use the identical 30-bar policy. No prior-day indicator
seed or new live setting is introduced. Report distinct candidate structural
trend bar timestamps, actual strategy evaluations, fills, fees and drawdown;
fixture tests do not establish profitability.

### Source-pinned partial original-epoch audit

The existing `epoch_audit` manifest optionally accepts the boolean
`"allow_partial_epochs": true` for a completed, uncompressed-SHA-pinned day.
The strict default is unchanged. This research-only option uses the existing
gap-aware partitioner to exclude any run with upstream loss or unverified
accounting, while keeping original epoch numbers and explicit exclusion
reasons/time spans. Writer corruption, missing writer sidecars, source changes,
overlapping epochs, or absence of any valid epoch still fail closed. Same-day
decisions in excluded epochs are accounted for separately, not reassigned.
The worker exports a `partial` state, actual analysed and original epoch
counts, and bounded exclusion metadata; full completion and promotion flags
remain false. No missing market observations are reconstructed.

### Fixed queue for original-epoch audit days

The release manifest may contain only `{"epoch_audit_queue": [...]}` with
one to five distinct, explicit `epoch_audit` requests. Every child needs its
own immutable request ID, completed IST date, expected uncompressed SHA-256,
and explicit partial-epoch policy where relevant. All children validate before
the first launch. The existing off-market guard, systemd single-flight lock,
credential-free SHADOW worker and per-job timeout apply independently to each
child. Each poll advances at most one child; terminal partial or failed jobs
remain recorded, never silently restarted or described as complete. A
completed queue with unavailable children remains partial. Do not replace the
manifest until the child reports have been published and checked.

The archive relay retains the existing per-job status/session format and
publishes each child under its original request ID and date. No new data
service, worker, broker call or changed live trading policy is involved.

For a child specifying `"verify_raw_ingress": true`, verify the separate
pre-queue `replay_raw_ingress` recording and receipt sidecars using the
canonical raw ingress verifier. Its separate `raw_ingress` status reports
only verified file digest, wire-event count and run count, or an explicit
unavailable reason. A raw receipt proof is **not** a normalized replay,
exchange stream completeness, tradable fill, or evidence of profitability.
It does not upgrade a partial normalized epoch audit. Raw tick payloads and
contract/receipt identities remain on the host.
