# Regime Gate Runbook

## Quick Commands
- **Snapshot:** `/regime` – latest regime, adjustments, and filter stats.
- **Diagnostics:** `/regimediag` – JSON payload covering history and decisions.
- **Bypass:** `/regime_bypass status|on|off|toggle` (alias `/regimebypass`).
- **Dry-run plan:** `/plan SYMBOL SIDE QTY` – includes regime gate outcome.

## Common Block Reasons
- `regime_unavailable` – no snapshots yet; confirm the detector tick feed is active.
- `regime_stale` – latest snapshot is older than `stale_after_seconds`.
- `confidence_below_floor` – detector confidence under `min_confidence`.
- `regime_block_event` / `regime_block_volatile` – confidence above block thresholds.

## Operator Knobs
- **Environment toggles** (set before boot):
  - `REGIME_MIN_CONFIDENCE` (default `0.40`)
  - `REGIME_STALE_AFTER_SEC` (default `300`)
  - `REGIME_BLOCK_EVENT` (default `0.80`)
  - `REGIME_BLOCK_VOLATILE` (default `0.95`)
  - `REGIME_FAIL_CLOSED` (`0` or `1`)
  - `STRATEGY_ENFORCE_BLOCKLIST` (`0` or `1`)
- **Runtime API** (via `ctx.market_regime_manager`):
  - `min_confidence`
  - `stale_after_seconds`
  - `block_thresholds['event'|'volatile']`
  - `set_regime_filter_bypass(True|False)`
  - `toggle_regime_filter_bypass()`

## Forced Snapshot Injection
```python
import time
from nifty_scalper_bot.core.market_regime import RegimeSnapshot
snap = RegimeSnapshot("NIFTY", "event", 0.92, "forced-test", time.time(), {})
ctx.market_regime_manager.ingest_snapshot(snap)
```

## Runbook – Bot Not Trading
1. `/regime` – verify a fresh snapshot and confirm the regime is benign.
2. `/regimediag` – inspect decision history and confirm `last_decision=allow`.
3. `/regime_bypass off` – ensure the central gate is active (no forced bypass).
4. `/plan NIFTY BUY 1` – expect `risk_gate=True`, `regime_gate=True`.
5. Re-enable strategies if needed: `/strategy_enable <name>`.
6. Check `/tail 200` – confirm no repeated `regime_blocklist_veto` or errors.
7. If still blocked, adjust strategy thresholds before loosening regime guards.


## Futures-led live policy

The canonical LIVE classifier defaults to completed, same-minute active NIFTY
futures price, volume, ATR, EMA and ADX, with causal rolling VWAP/structure
preferred for sufficiently proven TREND/RANGE. No spot directional label can
substitute for absent futures evidence. Spot remains the same-minute reference
for independent price hazards and the intrabar shock latch. Missing required
futures evidence stays UNKNOWN. Structural V3 is enabled by default for LIVE: 25–29 verified futures bars can
establish TREND without waiting for ADX; from 30 bars use the full window.
A move of at least 3 ATR can use 0.30 efficiency instead of 0.35; the 2 ATR
minimum, EMA direction and VWAP corroboration remain. V3 also classifies a
fully proven, positively traded quiet RANGE with zero independent spot and
futures volatility reserve without requiring a second relative-volume floor;
the genuine LOW_ACTIVITY classifier and strategy-level activity/quote/risk
checks continue to bind. Zero or missing volume and reserved hazards are not
promoted by this rule. Set `REGIME_FUTURES_QUIET_RANGE_ENABLED=false` to
roll back only the quiet-range adjustment; older captured sessions default to
the old floor when the flag is absent. This is an explicit
owner-authorized live pilot, not demonstrated alpha. Set
`REGIME_FUTURES_STRUCTURE_V3_ENABLED=false` for the prior futures policy.
The existing adjacent completed-bar confirmation,
volatility/event/low-activity vetoes, sizing limits and entry gates remain binding.
Set `REGIME_FUTURES_LED_ENABLED=false` for rollback to the prior spot-led policy
at the next broker-safe release. This is an owner-authorized live policy change,
not a claim of improved net expectancy.

## Stable regime state

The detector publishes raw observations; `MarketRegimeManager` owns the accepted
stable regime used by strategy scoring and gating. Ordinary regime changes require
consecutive confirmations (default `REGIME_TRANSITION_CONFIRMATIONS=2`).
High-confidence regimes that already meet a configured safety block threshold are
accepted immediately so hysteresis can never delay a protective block.

Freshness, confidence-floor, and unknown-regime safety checks use the freshest raw
observation. Diagnostics expose both `current` (stable) and `raw` state plus any
pending transition.

`StrategyRunner` consumes this accepted stable state for its existing strategy-regime
admission rules; it no longer recomputes a second ADX/ATR/VWAP-slope regime. The
runner's coarse ATR low-volatility check remains a separate execution-safety guard,
not a regime classifier or direction authority.


## Completed-bar confirmation and local structure research

Indicator-driven TREND/RANGE transitions require distinct adjacent completed
one-minute evidence. Repeated refreshes of the same candle cannot confirm a
new directional regime. Missing or gapped history cannot manufacture a
confirmation. Raw safety observations retain their immediate veto behavior.
Explicit injected observations retain their existing external snapshot contract.

RangeVWAPReclaim observes local range structure before session-VWAP setup
filters: 25-bar efficiency, ATR-normalised 30-bar width, rolling-center slope,
adjacent-window persistence and two-sided rejection. A continued completed
breakout invalidates the local range immediately. The 60-bar directional
context is absent until sufficient completed history exists. The descriptive
evidence fraction is not a calibrated probability.

The existing journal and post-market report record distinct completed futures
minutes, first-seen session excursions, and observed frozen local/session VWAP
futures target touches. Prior dated reports supply a clock-matched ATR-bps
median only when at least five prior sessions have that exact IST minute.
This is research evidence, not a live override or an option fill simulation.
The existing canonical regime eligibility, risk ceiling, protective
stops and broker reconciliation are unchanged.

The live RANGE route consumes the verified local-breakout veto and, when a
60-bar opposing directional context is proven (efficiency above the existing
range ceiling and displacement at least 1.5 current ATR), requires confirmed
same-side local reclaim and the existing conditional-flow and net-payoff
buffers. Missing 60-bar evidence is not relabeled as RANGE. This conservative
engineering guard is uncalibrated; it does not admit new trades during a
canonical TREND or weaken any cash-risk or broker gate. Clock-matched ATR
and alternative target outcomes remain research-only pending evidence.

## Live evidence integrity and nested-range pilot

Production uses the canonical NIFTY spot instrument and a single completed-bar
indicator snapshot, with finite OHLC, contiguous current-session minutes and an
actual completed-bar timestamp. Active futures volume corroborates only the
same minute and unchanged selected contract; absent index or futures volume
remains unavailable. A missing, stale, conflicting or gapped observation
cannot establish or refresh permission. Startup and gaps require the configured
number of distinct adjacent observations, while raw safety vetoes remain
binding. The live path does not accept quote-driven competing directional
snapshots or permit diagnostic bypasses to waive required evidence.

The runner reuses the current canonical gate immediately before entry submission
and rejects a changed or unavailable decision regime without calling the broker.
Protective exits remain independent of entry regime gating.

ADX is explicitly on its 0–100 scale; legacy trend_score ratios remain a separate
compatibility input. Nonfinite values and boolean numeric impostors do not prove
regimes. Volume corroborates directional evidence, never establishes TREND alone.
Completed ATR in basis points and 60-bar spot displacement/efficiency are carried
through the existing regime context alongside the futures-local assessment.

The additional `ENABLE_RANGE_VWAP_LOCAL_TREND_LIVE` pilot defaults to true
under the existing explicit RangeVWAP LIVE authorization. Set it to false
for rollback. It
also requires the existing live RangeVWAP opt-in, raw/stable TREND agreement,
canonical gate permission, two confirmed local observations, aligned spot and
futures bars, matching broad sides (or both neutral under V3), same-side
local reclaim and all existing session-VWAP,
quote, flow, affordability and broker gates. The minimum 1.75 net R:R (or the
existing stronger configured threshold) survives final order repricing; the
773-rupee ceiling is unchanged. The owner-authorized live trial is not proof
of positive expectancy. ORB may also evaluate a confirmed RANGE in LIVE
(`ORB_LIVE_ALLOW_RANGE_TRANSITION=false` rolls back); it still requires an
actual completed futures breakout, directional alignment, volume, slope and
all existing setup, quote and risk gates. The canonical manager may veto
either route. Existing clock-matched prior-session ATR research is
not a calibrated live threshold; hard volatility thresholds remain binding.

Independent volatility-hazard confidence is gated even when the directional
score wins classification. The ATR point thresholds are additionally scaled
against an explicit 25,000-index reference (equivalent to 4.8/8.8/14 bps),
without reducing the original point-based protection. This is a conservative
normalisation convention, not empirically optimised time-of-day thresholds.

## Intermediate ADX, denied observations and intrabar safety

The selected-contract observation hook records completed futures evidence even
when the canonical gate denies entry, with an explicit decision timestamp and
no synthetic execution quote. One active-basket snapshot binds the selected
option and future; broker-owned lot metadata permits later full-lot tape labels
without inventing model risk. Missing completed history is retried rather than
consuming the current minute's research slot. The ordinary live gate denies
UNKNOWN; only the separately scoped native retest pilot described below may evaluate
exact risk-free efficiency-only evidence. In the ADX interval between the existing chop and trend thresholds,
30 completed spot bars provide descriptive efficiency, ATR-normalised move
and center crossings. Strong two-sided or directional evidence is recorded as
an experimental RANGE/TREND candidate, not as a calibrated permission.

The canonical gate also checks the cached, timestamp-verified NIFTY spot quote
against the completed reference price using the existing event-move threshold
(normalized without weakening it). A confirmed shock vetoes new entries and
remains latched until a completed candle covers the shock. The quote path
cannot publish directional snapshots or affect protective exits. No REST
pull, alternate classifier, or broker call is added.

The post-session report counts UNKNOWN/local RANGE overlap and denied minutes,
shadow transition candidates and clock-matched reference coverage. Fewer than
five prior observed sessions at the same minute is insufficient; no adaptive
threshold is promoted without chronological after-cost evidence.

Weekly NIFTY options (exchange numeric month codes 1–9 and O/N/D) and monthly
options are both accepted by the canonical syntax validator. This does not
infer expiry or authorize execution: the active basket, broker instrument row,
quote and original risk gates remain authoritative. Both canonical and
strategy-level denials reuse the same atomic basket observation and actual lot.


## Legacy shadow structural continuation (ordinary admission unchanged)

For a raw UNKNOWN observation in the intermediate ADX interval, the detector
records a separate shadow status and CE/PE candidate when the existing
30-bar structure has efficiency at least 0.35, displacement at least 3 ATR,
at most two center crossings and matching EMA direction. It requires fresh
completed evidence and valid price/ATR/ADX/EMA inputs below the volatility
threshold. The canonical manager confirms the diagnostic using its existing
bounded history and distinct adjacent same-side candles (at least two, or
the stronger configured transition count). Duplicate timestamps, gaps and
opposite evidence cannot supply another confirmation.

`shadow_continuation_status`, `shadow_continuation_side` and
`shadow_continuation_confirmed` are appended to the existing regime log.
Missing essential inputs, incomplete structural evidence, ambiguous structure
and EMA conflict remain distinct. The original regime and confidence and independent event/volatility veto,
sizing, freshness and strategy/execution checks are unchanged. The native
retest pilot below is a separate scoped evaluation, not general UNKNOWN admission. This is a research hypothesis:
December 3–4 yielded two candidate minutes and one adjacent same-side pair
before verifying EMA values or quote paths. Do not promote without valid
paired executable-cost replay and independent holdout evidence.


## Guarded native VWAP retest pilot (owner-authorized LIVE experiment)

Guarded retests default on in explicitly enabled real-broker LIVE mode.
Set `ENABLE_GUARDED_VWAP_LIVE=false` to roll back. Blank or unrecognized
values also disable the pilot. The structural classifier remains independent.
This does not enable LIVE globally, arm the bot, submit a manual order, remove
broker/risk ownership, or claim positive expectancy. Earlier conditional
bracket evidence was negative. It is an experiment, not an empirically
optimal setting. The authenticated private Telegram operator can inspect
configured versus effective state with `/guarded_vwap` and request a change
with `/guarded_vwap on` or `/guarded_vwap off`, then personally enter the
short-lived `/confirm guarded_vwap <code>` returned by the bot. Only the
scoped flag is persisted; activation is deferred to the existing validated,
broker-flat restart. No confirmation or restart is issued automatically.

- The regime manager grants evaluation only to native VWAPPro and ordinary
  non-trigger context votes when raw TREND is pending over stable RANGE/UNKNOWN,
  or when raw UNKNOWN is exactly the existing adjacent confirmed futures
  efficiency-only continuation with a matching side. V3 classification and
  stable/raw identity remain distinct, no fabricated confirmed-bar count.
- Require the latest exact completed futures-led minute, explicit zero
  independent volatility reserve, positive shock reference/threshold and
  contemporaneous spot quote. Missing or stale spot/futures evidence, pending
  volume alignment, actual volatility/EVENT/LOW_ACTIVITY or latched intrabar
  shock are still hard vetoes. No stable hazardous regime substitution.
- VWAPPro must prove the existing native finalized retest/rebreak (not impulse
  chasing), fresh joint underlying alignment, its session thesis, causal
  volume and executable bid/ask. The live pilot additionally rejects an ask
  above the confirmation high. The independent local-pullback opportunity
  watch is still recorded, but does not reclassify sub-session-VWAP setups
  as VWAPPro. Its separate local thesis is not yet an order-producing strategy.
- Both manager and final runner retain proof subtype and completed-minute
  identity. Pilot entry is exactly one broker-verified lot on the tested
  strike, with no substitution of another strike's setup. The runner and final
  order owner preserve the original rebreak bid floor, executable ask cap,
  full-lot depth on both sides, fresh same-symbol book, limit-only entry and
  no subsequent upward repricing. No widening of stop loss, target or global
  risk budget; ordinary risk, affordability, protection and broker
  reconciliation checks remain mandatory.
- Captured effective pilot policy is serialized explicitly; older captured
  sessions default to no live-pilot replay. Only the fully broker-isolated
  captured replay environment can reproduce the corresponding decision setting.
