# Breeze historical research: one-command recovery and existing runner

**Current evidence:** The 25 original ZIPs in the private Drive folder are intact (107,821,151 bytes, 25/25 outer SHA-256 pass); they contain CMS-encrypted bytes. The original recipient key is not available in the current connected workspace, so the historical 1-minute contents have not been converted or replayed here. The separate validated EOD SQLite catalogue (494 F&O sessions) is available but contains no intraday quotes. No paid NSE data is necessary for the existing EOD archive.

## One command on the trusted owner machine

Keep the matching old RSA private key on the machine, not in ChatGPT, GitHub or Google Drive. The *existing* `scripts.finish_breeze_private_replay` locates it using the public certificate fingerprint and, after successful decryption, validates all inner file checksums, converts the windows into a private intraday SQLite, reconciles the original 1,454,867 1m observations, stages strictly eligible sessions and invokes the existing `strategy_research.run_archived_research` in shadow mode.

```sh
EXECUTION_MODE=SHADOW ENABLE_LIVE=false ALLOW_REAL_BROKER=false \
python -m scripts.finish_breeze_private_replay \
  --archives /private/owner/Breeze-original-25-ZIPs \
  --certificate deploy/breeze_transport_recipient.pem \
  --key-search-dir "$HOME/Documents" \
  --key-search-dir "$HOME/Downloads" \
  --output-root /private/nifty-research-run-20261113 \
  --eod-db /private/nifty_eod_reference.sqlite \
  --permit-partial --run-strategies
```

If the matching private key was lost but **verified plaintext** history was already extracted in a trusted private folder, use this same entrypoint without any CMS key:

```sh
EXECUTION_MODE=SHADOW ENABLE_LIVE=false ALLOW_REAL_BROKER=false \
python -m scripts.finish_breeze_private_replay \
  --extracted-windows /private/owner/extracted-Breeze-25-windows \
  --output-root /private/nifty-research-run-plaintext \
  --eod-db /private/nifty_eod_reference.sqlite \
  --permit-partial --run-strategies
```

The EOD catalogue must be extracted beforehand from the previously verified `NIFTY_EOD_Research_SQLite_20261112.sqlite.gz` file. The source ZIPs must be locally available only once; **do not duplicate the Google Drive download**. The research output root must not exist beforehand. Source archives and extracted data are never overwritten.

## How the existing strategy runner is reused

The bridge creates per-day `candles/*.json` files in the format already accepted by `nifty_scalper_bot.backtesting.strategy_research.load_archive`. It chooses a futures contract and matched CE/PE pair with **previous-session EOD contract evidence** and the previous available index close, never same-day EOD for the 09:15 basket. It keeps only synchronized, contiguous observed Breeze minutes. A partial session is allowed only with `--permit-partial`, and it requires a complete 15-minute opening range before invoking the existing ORB/VWAP/SMC strategy research. All gaps, excluded days and selected symbols are reported in `research_sessions/research_summary.json` and per-day `manifest.json` files.

This is a **bar-proxy research replay**, not an execution-grade NSE L2 fill simulator. The Breeze archives lack historical bid/ask depth, exact broker instrument-token history and observed broker fills. Generated results retain `execution_grade_ready=false` and `live_promotion_eligible=false`, regardless of simulated P&L. Production broker connections and risk controls are unchanged.

**The original key cannot be eliminated from old CMS ciphertext by deleting code or changing Drive sharing.** After a one-time recovery, future private history can be stored as checksum-verified unencrypted compressed datasets in a restricted Drive folder, without generating a new CMS key. This is not yet the output format of the existing GitHub acquisition workflows; do not assume those workflows have been changed.

## Why CMS encryption exists (verified 13 November 2026)

The source GitHub repository is **PUBLIC** (GitHub repository visibility API confirmed). GitHub Actions artifacts must not contain unencrypted private market data or credential-bearing raw files. The historical workflow used the public recipient certificate to encrypt those artifacts before upload for this reason. The user's private Google Drive permissions do not control public GitHub artifact access. Do **not** disable encryption on the public-repository GitHub workflows. Once decrypted on an owner-controlled machine, use access-restricted private Drive or private local disk for any unencrypted, SHA-256-verified working copy; never publish raw option data to the source repository. This is a configuration/security boundary, not an additional NSE data purchase.

## 27 November 2026: lot-transition correction and resumable long-run research

Independent recheck of the **already recovered** private 25-window SQLite identifies 20 historical sessions in 27 December 2024–23 January 2025 that were wrongly excluded because the research stager required the *futures context* lot to equal the *option trade* lot. The prior EOD source legitimately records 25-unit front futures alongside 75-unit weekly CE/PE. The stager now requires CE and PE lots to agree with each other, while keeping the futures lot separately for context. No change to production trade sizing or contract validation was made.

- Historical input dates: 522; eligible paired-option research dates: **487** (previously 467); explicitly excluded: **35**. Of these, **29 are previously verified NSE holidays** (do not request historical data for them), **2025-10-21 is a quarantined Muhurat index-clock anomaly**, and **five are ordinary-date evidence gaps**: 2024-11-06 (prior EOD context), 2025-06-20 and 2025-06-27 (front futures), 2025-07-04 and 2025-07-11 (exact CE/PE). Backfill only the five actionable cases when valid source authentication and point-in-time records exist.
- Each stage manifest now carries the SHA-256 of both original validated SQLite inputs and the selected FUT/CE/PE lot sizes; this makes accidental mixing of source revisions fail closed.
- Index OHLCV has no traded index volume. Futures 1-minute bars are the volume-bearing underlying source for VWAP research; do not manufacture NIFTY spot volume.
- The historical option set includes selected contracts, not the full point-in-time exchange chain. The recorded 09:15 spot bar only becomes available at 09:16; never treat that hindsight-derived option basket as an executable 09:15 order.
- The 2025-10-21 special-session index timestamp anomaly remains quarantined. No gaps or bid/ask quotes are interpolated.

Stage **once**, then invoke the canonical existing strategy engine using the resumable offline batch orchestrator:

```sh
export EXECUTION_MODE=SHADOW ENABLE_LIVE=false ENABLE_LIVE_TRADING=false
export ALLOW_REAL_BROKER=false
python -m scripts.stage_breeze_sqlite_research \
  --breeze-db /private/nifty_breeze_runner_ready.sqlite \
  --eod-db /private/nifty_eod_reference.sqlite \
  --summary /private/NIFTY_Breeze_Canonical_Research_Summary_20261127.json \
  --output-root /private/new-staged-sessions --expected-windows 25 \
  --permit-partial --limit 1000

python -m scripts.run_breeze_offline_batch \
  --breeze-db /private/nifty_breeze_runner_ready.sqlite \
  --eod-db /private/nifty_eod_reference.sqlite \
  --summary /private/NIFTY_Breeze_Canonical_Research_Summary_20261127.json \
  --staged-dir /private/new-staged-sessions \
  --output-dir /private/strategy-research-run --limit 1000
```

The batch defaults to **complete synchronized sessions only**; `--include-partial` is an explicit, separately labeled research-only extension. Use repeated `--day YYYY-MM-DD` flags for small preliminary cohorts. Already completed daily JSONs can be reused **only** if stage data SHA, EOD SHA, bot source-tree SHA and strategy/cost configuration fingerprint match. Failed or stale resumptions stop safely. The output directory may be reused by this batch script, unlike the stage output directory; never rerun staging into an existing directory.

Results include per-strategy 10/25/50-bps modeled slippage scenarios, canonical estimated fees, non-vote funnels, and data provenance. Large cohorts can take substantial CPU time; start with small date batches and use the saved per-session checkpoints rather than triggering repeated full runs. No added broker service, GitHub data-upload workflow, new key or paid data request is required.

**Evidence limitation:** This is component research based on minute OHLCV, not a validated production-order fill backtest. Contract-book depth, spreads, fill/rejection states, asynchronous broker latency and dynamically reconciled risk are absent. Do not tune LIVE thresholds or assume executable profitability from the modeled P&L.

## 27 November 2026: targeted 2024/25 source repair

The **2024-11-06** missing prior-day reference is recoverable without authentication. The original pinned NIFTY F&O public bhavcopy for **2024-11-05** was independently retrieved and SHA-checked (source ZIP SHA-256: `1551aeee0562c5a2cebe5536ade0f9e20a3019c4d71547a6bf8714c49e834d7a`). It contains 1,681 NIFTY F&O rows, including three dated futures; the official NSE 05-11-2024 index close report (SHA-256: `298c29b78252bdacc23257f9d463096155e138de3c9ca0a99809ddfd5a72a92d`) records NIFTY 50 close `24213.30`. The reference is available for 2024-11-06 or later only. Owner-private EOD reconstruction and all-date offline staging verified a complete 375-bar CE/PE/front-future/index basket on 2024-11-06, with source EOD digest `afd9dcf75908306be19e5f1f1d2c12d9b0b6ed5487bb65ef93e6e25d9a41b7f3`. This increases eligible dates to **488/522**, not an executable-fill claim. Original EOD and 25-window minute databases remain immutable.

Four additional ordinary dates require **eight** distinct minute-series requests, not merely four: 20 Jun 2025 (NIFTY June FUT and 24,850 CE/PE), 27 Jun 2025 (NIFTY July FUT and 25,600 CE/PE), 4 Jul 2025 (25,450 PE for 10 Jul expiry), 11 Jul 2025 (25,250 PE for 17 Jul expiry). Each was checked against the **previous trading session's** EOD contract list. CE data for the two July dates is already archived and should not be fetched again. A retry that returns incomplete or unavailable data does **not** count as recovered.

The existing encrypted backfill workflow now reads `deploy/breeze_five_date_recovery_20261127.csv`, leaving the original broad plan untouched. It may be invoked through its existing main-branch trigger or a manual `workflow_dispatch`. Broker API credentials stay in GitHub Actions secrets, all acquired candles remain inside AES-GCM CMS artifacts encrypted for the previously recovered private recipient, and the collector never places orders. **An expired/rejected session requires fresh owner-authorized Breeze sign-in; a new encryption key, replay modification or public EOD fallback cannot fix it.** Do not reuse old live credentials outside the intended read-only collection workflow.

To apply any successful repair, first independently verify the new encrypted transport, inner SHA256SUMS, exact previous-session instrument identities, 1-minute timezone/alignment and non-conflicting overlaps; regenerate a new privately versioned intraday SQLite and source summary, and restage all dates with the new source/EOD digests. Preserve missing dates and abstention while acquisition fails. Do not relax trading risk or call this execution-grade backtesting.

## Unified private research entry point

The existing `scripts.run_breeze_offline_batch` command also accepts
`--recorded-dir /private/replay_archive --recorded-day YYYY-MM-DD`. The day
must be completed. The directory must contain the genuine recorded JSONL
(or JSONL.GZ) plus original integrity sidecars. This invokes the existing
captured-baseline runtime worker, which partitions process epochs and runs
10/25/50 bps modeled execution stress with the archived strategy portfolio
required. Missing portfolio metadata blocks that replay. It does not convert Breeze bars to
quotes or substitute one source for the other. The historical batch retains
its checksum-verified resume; recorded runs have separate result directories
so old worker outputs cannot be mistaken for new ones.

The resulting `research-overview.json` links the independent historical
`aggregate.json` and the captured runtime report. Missing, unavailable or
failed recordings remain explicit; a partial run is not a completed runtime
backtest. All output is private research only, not pooled P&L, verified broker
fills, or live promotion evidence. Run on a separate research workstation,
not the active trading host during the protected market window.
