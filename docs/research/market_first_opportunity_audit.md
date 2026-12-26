# Market-first opportunity audit (research only)

This benchmark starts from market observations, **not** generated bot signals.
It is independent of production strategy gates. It is not another live
strategy or an authorized change to any trading rule.

Run on an authorized staged Breeze archive and optional normalized persisted
trace export, in the existing isolated research environment:

```sh
EXECUTION_MODE=SHADOW ALLOW_NETWORK=false ALLOW_REAL_BROKER=false \
python scripts/audit_market_opportunities.py --archive /private/staged.zip \
  --events-json /private/traces.json --start 2026-09-24 --end 2026-11-05 \
  --output /private/market-first.json
```

The trace JSON is an array with trading_date, event_at (timezone-aware),
event_name, signal_id, trace_id, strategy, symbol, side, reason_code and optional
build_sha. Normalize strategy from the persisted research context when present.
Use only actual evidence; absent values remain absent. Keep input/output private.

## Measurement contract

- A completed futures minute, including a rolling causal ATR (14 true ranges),
  15-minute opening range, session VWAP, rolling structure and efficiency, is
  the only detector input. Spot agreement is descriptive; independent futures
  detection is possible without spot. A missing futures minute terminates
  the contiguous opening-session scan; no imputation. Normal IST sessions only.
- Four fixed benchmark hypotheses: opening range break, trend pullback,
  range-edge reversal and sweep/reclaim. One same-side observation per five
  minutes (measurement de-duplication, not a live cooldown). Simultaneous patterns
  are retained in the same opportunity. Not every pattern has positive expectancy.
- Separate 15-minute underlying label starts at the next bar open; target +1.5
  ATR and stop -1 ATR; same-bar ties unresolved, missing path unlabelled. This
  forward outcome cannot influence detection.
- Match each historical trace at most once by side, known strategy-family and
  causal five-minute window. Other same-direction temporal observations are
  separately labeled context; they do not prove an identity match. Manual,
  conflicting, earlier or unlinked traces stay unmatched. An absent trace is
  **not proof of no signal**. Report unmatched bot traces as a separate cohort.
- Exact archived selected-side option and historical lot are used only after
  selection availability. Report a 15-minute one-lot open-to-close proxy,
  canonical estimated costs, 10/25/50 bps adverse per-side stress and gross
  premium notional relative to Rs 15,000. This is **not** an executable trade,
  cash-buffer/risk eligibility assessment, strategy exit model, or portfolio P&L.
- Preserve the archive digest, observed coverage, evidence labels and no-live-
  promotion status. Candle timestamps are archived bar-start convention;
  independent source-clock verification remains outstanding.

Use the existing captured-tape runtime replay and fidelity preflight for actual
decision-path and executable-quote attribution. This command cannot recover
raw capture, missing broker events, recent market candles, historical spread
or depth from a journal. Match full recorded epochs and exact deployed revisions
before treating a missed opportunity as a demonstrated defect. For new data
or changed hypotheses, compare fixed baseline and candidate on chronological
untouched sessions before any live change.

## Current component-code diagnostic

Pass `--component-replay` to evaluate current ORBPro, VWAPPro and SMC code
through the existing causal component replay at each independent opportunity
and the next four completed minutes. It records exact side, option identity,
strategy, decision time, no-vote reasons, modeled intents/fills and selected
post-signal blockers. This optional observation hook does not change the
baseline; a regression compares the complete non-observation result. It uses
the research process configuration, not the original historical LIVE policy.
RangeVWAPReclaim and other flow/depth-dependent paths require intact recorded
market data and are not included in this bar-component diagnostic.

For an isolated local research process without broker settings, supply dummy
configuration only, e.g. `BROKER_API_KEY=offline_research` and
`BROKER_API_SECRET=offline_research`. Never supply LIVE credentials. Missing
configuration or component data leaves the independent analysis intact.

## Free spot-only fallback and journal reconciliation

When recent futures/option candles are unavailable, pass one or more local
`--spot-csv` files with Epoch, Timestamp (IST), Open, High, Low, Close.
The source must be independently assessed. The loader checks epoch/time
agreement, duplicate minutes, OHLC and session bounds; it never uses the
index's published volume as futures traded volume. Spot-only results omit
VWAP and option-component replay, add a simple directional continuation
hypothesis, and label all options execution evidence unavailable.

The public Technovusin NIFTY50 historical CSV archive is a possible
research-only source (https://github.com/technovusin/nifty50-historical-data).
Validate overlapping dates against the authorized Breeze archive and retain
file hashes; agreement does not establish exchange-grade provenance.

For dates lacking structured trade events, independently associate the
existing `nifty_daily_market_logs` journal's `RUNNER_NO_TRADE_DECISION` rows
by date, option suffix CE/PE and the five-minute causal window. Use distinct
(opportunity ID, category, reason), not repeated log-line counts. Keep this
as **temporal runner context**, not proof of a particular signal or cause.
Compare reasons on favorable AND adverse underlying paths. A frequently
observed gate on both groups is not evidence that bypassing it is beneficial.
