# Evidence-led early trend and option setup watch

**Status:** RESEARCH_CANDIDATE, real-time non-order evaluation. Not a replay-only
configuration or new live strategy. The canonical live regime gate, risk,
entry, order, and exit paths remain authoritative. No market or order activity
is inferred from a watch. No claim of profitability.

## Mechanism and external benchmarks

| Source | Transferable mechanism | Limitation |
|---|---|---|
| [Sundararajan & Balasubramanian, Indian Nifty futures/spot price discovery](https://doi.org/10.1108/IJOEM-07-2022-1097) | Futures can incorporate information ahead of spot. Start looking for a setup at an emerging raw futures trend rather than only after the smoothed regime changes. | Five-minute lead-lag study, not a one-minute option trading rule. [Other Nifty evidence](https://www.inderscience.com/info/inarticle.php?artid=86743) finds stronger spot leadership in a different sample; require contemporaneous agreement. |
| [LEAN Algorithm Framework](https://www.quantconnect.com/docs/v2/writing-algorithms/algorithm-framework/overview), [insight lifecycle](https://www.quantconnect.com/docs/v2/writing-algorithms/algorithm-framework/alpha/key-concepts) | Separate early insight, portfolio/risk decision and execution. Expire an insight when its premise changes. | Architecture, not an out-of-sample alpha study. |
| [Wilder ADX in LEAN](https://www.quantconnect.com/docs/v2/writing-algorithms/indicators/supported-indicators/average-directional-index); [Adams & MacKay, Bayesian online changepoint detection](https://arxiv.org/abs/0710.3742) | ADX is smoothed strength without a direction; detect a change causally. Keep directional confirmation an independent concern. | Do not transplant an arbitrary statistical hazard rate or use ADX alone to buy calls/puts. |
| [Busseti & Boyd, VWAP optimal execution](https://arxiv.org/abs/1509.08503) | VWAP is an execution benchmark. It need not be the sole anchor of a distinct local trend setup. | Does not demonstrate profitability of a local pullback or justify weakening existing VWAPPro. |
| [Cont et al., price impact and order-flow imbalance](https://arxiv.org/abs/1011.6402), [Indian NSE order imbalance](https://doi.org/10.1016/j.frl.2020.101863), [OIC bid/ask and size](https://www.optionseducation.org/news/understanding-the-bid-and-ask-prices-for-options) | Tradeability and order flow at the actual contract matter; use same-quote bid, ask, full-lot depth, and realized prices rather than LTP or raw volume alone. | Relationships are market/horizon dependent; a contemporaneous imbalance is not guaranteed future return. |
| [OIC Greeks](https://www.optionseducation.org/advancedconcepts/understanding-options-greeks) | Underlying trend is not sufficient for premium profitability; delta, gamma, theta and volatility matter. | Greeks are estimates, not substitutes for actual premium/stop/quote path. |

## Adopted initial settings

* **Watch activation:** exact fresh raw TREND during a canonical sole
  `regime_transition_unconfirmed` denial. Explicit completed risk reserve
  zero; stable RANGE or UNKNOWN. No low-activity, volatility, event, data,
  alignment or broker veto override. Keep the existing two completed-bar live
  regime confirmation. The watch is the first selected-contract observation
  in the current minute; its exact raw completed minute must be the most
  recent completed minute. No carrying an expired watch forward.
* **Independent direction:** current canonical spot and active futures
  snapshots, each within 2 seconds, agreement/no pending reversal, futures
  confidence >= 0.80 (existing live context settings); never derive side from
  the option candle or an ADX score. An explicit contradictory raw futures
  structural side blocks the watch.
* **Local option entry geometry:** same contract, same completed minute and
  preceding traded minute; bearish pullback whose low holds as subsequent
  support, then bullish close above the pullback high with close in the upper
  30% of its range. Current low retests the prior close without losing its
  low. At least 5 contiguous traded prior bars, completed option RVOL >= 1
  (existing close location, relative participation and strict rebreak
  conventions adapted to the local anchor). No session-VWAP distance veto
  in this separate evaluation; original VWAPPro unchanged.
* **Entry book:** one available same-contract bid/ask, explicit usable depth,
  fresh <= 1.5 s, sizes at both sides >= one full lot, canonical spread cap.
  Bid must remain strictly above the local breakout and ask must not exceed
  the completed confirmation high. This conservative no-chase initial rule is
  a practical choice, not a published optimum.
* **Risk:** local invalidation is the preceding pullback low, and the
  observed ask-to-invalidation distance is recorded only as geometry. The
  candidate is NOT risk-approved; canonical stop-limit reserve, cost-aware
  reward/risk, affordable quantity, remaining daily risk, intrabar event
  guard, reconciliation and real execution checks are required before any
  separate live policy could be considered. Never adjust the stop or target
  merely to pass risk. No order API or live setup lifecycle invocation.
* **Performance:** canonical live confirmation plus strategy remains
  unchanged. This is an immediate causal evaluation during genuine live data
  receipt, irrespective of recorded replay, and not an alternative order
  route. Record exact first observations, missing evidence and book-quality
  failures. Numerical settings are conservative existing conventions; no
  research establishes universal optimal one-minute NIFTY option values.

## Practical scenarios

A bullish NIFTY futures change arrives before the stable TREND vote, and fresh
spot agrees. The selected CE has a completed bearish pullback
(open 11.0, high 11.2, low 9.5, close 10.0), then a bullish completed rebreak
(open 10.0, high 12.5, low 9.8, close 12.2), at RVOL 1.5 with sufficient
contiguous history. Bid 11.95, ask 12.0 and one lot available on each side,
within the canonical spread: this qualifies a local entry watch. The candidate
has a known local invalidation at 9.5 and is not a trade. A later ask 13.0
above the last completed high, any spot/futures direction conflict, missing
reserve, absent size, stale quote, lost breakout, or unconfirmed option
structure disqualifies it. No forced entry when the trend classifier changes.

The existing journal can observe the watch before the stable TREND gate
permits execution; a later strategy vote/actual fill is distinct. Historical
early-trend markouts and bracket P&L were materially different; the available
literature does not reverse that uncertainty. Do not make the watch an
order-producing strategy on the basis of these examples or generic literature.

## Strategy-quality review and ownership

- Trend VWAP already identifies a completed retest/rebreak or momentum
  continuation, reuses completed-volume evidence and binds the executable
  ask. Its guarded route requires a retest; the ordinary route also permits
  strong momentum. Do not replace that distinction with a blanket live veto
  without a matched after-cost comparison.
- Range VWAP already requires completed local range/reclaim evidence, a
  reachable first barrier and independent same-quote option flow. Its live
  risk preflight must use the current per-trade and remaining-day budget,
  rather than the retired fixed INR 773 limit. Final broker risk checks remain
  mandatory.
- ORB already has a causal retest path and a separately qualified momentum
  path. The existing `retest_only` research arm can measure the trade-off;
  do not silently disable momentum or extend the entry window.
- SMC owns the sweep and displacement. The manager owns independent
  confirmation; option-only structure is not a second independent vote.
  Genuine opposing flow and broker, quote and risk protections still bind.
- The TCB retest is an elite LIVE trigger under the common live-mode
  configuration. Its separate [replay comparison](trend_compression_breakout.md)
  remains broker-isolated; live profitability is unproven.
