# Trend compression breakout — isolated replay hypothesis

The elite TCB strategy participates in the ordinary LIVE directional-scalp
route under the existing global live-mode configuration. There is no TCB-specific
live switch. LIVE always uses the completed compression, breakout, retest and
fresh rebreak sequence below. Existing strategy selection, confirmation,
execution, risk and protective-stop owners remain authoritative.

The explicit ENABLE_TREND_COMPRESSION_REPLAY=true flag remains restricted to
the broker-isolated runtime replay. Paper and ordinary shadow modes do not
inherit LIVE authorization. The thresholds are uncalibrated starting values,
not demonstrated profitable settings. No deployment or runtime activation is
implied by this code change.

## Prespecified initial hypothesis

Use the canonical confirmed TREND and agreeing spot/futures direction.
Use 15 preceding completed futures minutes to freeze 14 true ranges,
then four completed compression minutes and a distinct breakout minute.
Width <= 1.5 ATR; prior five-minute impulse >= 1 ATR; retain at least half
the impulse; breakout penetration 0.10–0.75 ATR; directional body fraction
>= 0.50; traded volume >= 1.20 times prior-window mean.
Require the same completed option/futures bar identity and valid option
depth. No VWAP distance requirement; no incomplete candles. These values
are engineering research priors, not empirically optimized thresholds.

The trigger shares ORB's evidence family to prevent treating two closely
related breakouts as independent confirmation. The ordinary manager
confirmation, option selection, quote, net economics, risk, sizing and
broker simulation gates remain authoritative. The provisional premium stop
is 0.75 option ATR capped at 8% of ask; gross target 2R. This is a testable
risk geometry, not a validated reachable target or guarantee of loss.

## Evidence and acceptance

Gao et al., J Financial Economics 2018 (market intraday momentum) and
Baltussen et al., J Financial Economics 2021 (hedging demand and intraday
momentum) support a general persistence mechanism, not this exact setup.
Compare baseline versus baseline plus TCB on identical intact recorded
epochs, executable ask/bid, actual fees and 25 bps per-side slippage stress.
Measure unique additional setups, overlap/displacement, completed evaluations,
net expectancy, drawdown, costs, and execution rejection stage. Require
chronological holdout and stable parameter sensitivity before any live pilot.
Measure evaluation duration and no-vote attribution; no new data fetches.

The canonical single-session CLI uses `--trend-compression` with the same
`--regime-profile captured`, `--slippage-bps 25` and recorded epoch as the
control. Omit the flag for the control. The runtime explicitly sets the flag
false for baseline (including archived configuration overrides) and records
`trend_compression_replay` in the report. Do not change the active host research
request until focused CI passes and the previous investigation is preserved.


For a matched comparison use the existing paired worker with
`--compare-trend-compression --regime-profile captured --stress-bps 25`.
The host request profile is `paired_trend_compression`, pinned to the
original session date and epoch indexes. Both arms restore the captured active/trigger/context catalog and decision
environment. Range VWAP replay is enabled in both arms if its captured role
is trigger-capable, and the runtime refuses a mismatched portfolio.
TCB is the only intended addition; simulated fills are not live equivalence.
Positive completed TCB invocations and positive total evaluations in both arms
are mandatory. Identical filled-entry overlap is not signal overlap; net P&L
per completed entry is a modeled portfolio statistic, not TCB-attributed
expectancy. Individual profitable additional setups and signal-level overlap
require the retained detailed decisions and matched executable paths.


### Causal entry contract

Use the runner's prepared `depth_available` and fresh `futures_ltp` rather
than requiring an unpopulated depth alias. The breakout must be the most
recent explicitly completed futures minute available at decision time. A
forming option minute cannot authorize a forming futures candle. Stale
option anchors, missing depth, failed breakouts and current quotes beyond
the existing maximum breakout penetration cannot emit a trigger. Final
quote, cost, sizing, reconciliation and protective stops remain with the
existing owners. These are engineering corrections, not calibrated alpha.

## Selective compression retest (isolated comparison)

LIVE requires the retest sequence. The optional `--trend-compression-retest`
replay arm first requires the same
completed compression and breakout as the original TCB hypothesis. The next
completed futures minute must hold the frozen boundary within 0.15 ATR and
close in the breakout direction. A fresh futures quote must then break the
retest extreme without exceeding the original penetration cap. The setup
identity is the original breakout, not the retest minute. No forming bar,
future candle, extra volume vote, or new order path is used.

Compare with the captured portfolio using:

```sh
REPLAY_ISOLATED_PROCESS=true python scripts/run_runtime_replay.py \
  --session /private/session.jsonl.gz --output /private/tcb-retest-comparison \
  --compare-trend-compression --trend-compression-retest \
  --regime-profile captured --stress-bps 25
```

The worker enforces a broker-free environment and requires recorded quote
fidelity. When a LIVE capture already contains TCB, its retest policy is
restored in the baseline without a research flag; comparing TCB against
itself is rejected. Otherwise the research option adds the candidate.
The 0.15 ATR tolerance is an
uncalibrated research prior. Assess distinct additional setups, overlap,
actual bid/ask and lot feasibility, fees, latency, drawdown and chronological
holdout before any live promotion. A modeled comparison is not a broker fill.
