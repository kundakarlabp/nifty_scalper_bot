# ChatGPT GitHub coding workflow

This repository is optimized for code work performed from ordinary ChatGPT chats using the connected GitHub application. A separate personal access token, local clone, Codex workspace, or desktop IDE is not required for the standard workflow.

## Fast access protocol

At the beginning of a task, do not repeatedly test different repository-access methods. Use the GitHub connector as the authoritative read/write path.

For every NIFTY Scalper Bot **audit, code edit, debugging, architecture-understanding, review, validation, or merge-readiness task**, automatically activate `nifty-scalper-engineering`. When the personal ChatGPT skill and the repository-local skill are both available, treat them as the same orchestration layer; repository-local `AGENTS.md` and the agent manifest remain authoritative.

Read only these files first:

1. `AGENTS.md`
2. `docs/REPO_MAP.md`
3. `.agents/skills/README.md`

Then keep `nifty-scalper-engineering` active and load one primary specialist skill from `docs/AGENT_START_HERE.md`. Use an additional specialist only when the task actually crosses that concern; do not load the entire catalog.

For Python/tooling changes, use `docs/ENGINEERING_FAILURE_PATTERNS.md` as the repository's institutional memory. Read only matching pattern IDs. Prefer the automated prevention/detector described there over adding more prompt text.

For a non-trivial error or enhancement, create one GitHub issue with a title beginning:

```text
[Agent Context] exact error, symbol, module, or requested enhancement
```

The `Agent Context Builder` workflow comments on the issue with:

- ranked source files
- matching classes and function signatures
- related regression tests
- risk classification
- suggested focused validation

Use that report to fetch only the highest-ranked files. Avoid broad searches and repeated full-file reads unless the ranked context is insufficient.

## Documentation in every code change

Start from the file's opening summary; after edits, update that header
when its responsibilities, interfaces or safety contract changed. Review the
[documentation policy](MODULE_DOCUMENTATION.md) and
[trading lifecycle](TRADING_LIFECYCLE.md) for corresponding higher-level
documentation. Include an explicit documentation-impact decision in the PR.
Run `python scripts/module_doc_guard.py --base-ref origin/main` locally,
or rely on the same mandatory guard in both draft and final GitHub CI.
Syntax/API checks cannot replace semantic review.

## Implementation sequence

```text
GitHub connector available
→ automatically activate nifty-scalper-engineering
→ read repository contract and map once
→ obtain compact context report for non-trivial work
→ reproduce the exact symptom
→ establish root cause and ownership
→ search open/draft PRs by outcome and Task-Key; reuse an existing task PR/head branch if found
→ otherwise create one branch from current main
→ make the smallest architecture-consistent change
→ add regression coverage
→ complete the coherent branch patch before opening the PR when practical
→ open one focused PR as **draft** only if no task PR exists; otherwise update the same PR
→ iterate only against the focused draft CI gate
→ inspect the final diff
→ mark ready for review once
→ require the full final-validation gate on that exact head
→ squash merge when explicitly requested
```

## Prompt format for efficient tasks

A useful request contains:

```text
Repository: kundakarlabp/nifty_scalper_bot
Observed: exact symptom or sanitized log
Expected: intended behavior
Mode: paper/shadow/live, if relevant
Likely area: optional
Required action: diagnose, implement, validate, open PR, squash merge
Untouched areas: optional
```

Exact error text, event names, class names, function names, Telegram messages, and CI failures are more useful than broad requests such as “optimize everything.”

For recurring specialist work, prefer these repository procedures instead of restating a large prompt:

- `market-data-path-audit` — end-to-end WebSocket FULL/depth/freshness/fallback integrity
- `strategy-research-validation` — strategy logic, evidence, realistic backtesting, and walk-forward validation
- `live-runtime-diagnosis` — read-only production health/status/snapshot/log diagnosis
- `architecture-cleanup` — proven-safe removal of retired or duplicate architecture

## Repository-side commands

Generate a compact context report:

```bash
python scripts/agent_task.py context \
  --query "websocket pong timeout reconnect alerts" \
  --output /tmp/agent-context.md
```

Generate a changed-file validation plan:

```bash
python scripts/agent_task.py plan --files src/nifty_scalper_bot/streaming/websocket_manager.py \
  --output /tmp/agent-check.md
```

Execute the focused ring before publishing Python changes:

```bash
python scripts/agent_task.py check \
  --files src/nifty_scalper_bot/streaming/websocket_manager.py
```

The public façade delegates to the risk-aware focused ring: it runs delta-aware Ruff, Black, and mypy checks first, adds architecture ownership validation for production code, and adds deterministic broker-free E2E for high-risk paths. These tools never place orders or start the trading runtime.

## Validation and merge rule

**No market-hours merge restriction:** Code edits, CI, and GitHub PR merges are allowed before, during, and after NSE trading hours. Do not schedule or defer the merge solely until after market close. A user's instruction to **validate and merge** authorizes the agent to complete the merge immediately after required review, successful exact-head validation, and base/head verification; no separate manual merge step is needed. A merge is distinct from production activation: the existing deployer may defer a restart for non-flat positions, pending orders, unacknowledged entry hold, CI, or health failures. Never bypass those safeguards.

`python scripts/agent_task.py check --files ...` is the single fast pre-push command for hosts with a working tree. It performs safe style fixing plus the risk-aware focused validation ring.

When a repository worktree and development tools are available, run `agent_task.py check` on the exact changed files **before the first commit**. For GitHub-connector-only work, complete and review the patch before committing, and explicitly distinguish remote from local validation. Draft CI runs the same debt-safe style preflight and focused checks inside its disposable checkout. If any tracked file changes, the draft gate fails even when all subsequent checks pass, and prints the Python correction diff. Apply the reviewed diff and any independently reported type/test fixes together on the same branch, then validate the exact committed head. CI never pushes automatic edits; the full final gate remains read-only and unchanged.

For GitHub-connector-only work, use the staged remote equivalent:

1. finish the coherent branch patch before opening the PR when practical;
2. open the PR as **draft**;
3. let draft CI run the focused gate only;
4. apply the generated style diff and other reported defects in one coherent correction while the PR remains draft; do not hand-reformat or open another PR;
5. mark it ready for review only when the draft gate and final diff are clean;
6. ready-for-review triggers the full quality + four normal-test shards + deterministic E2E suite;
7. if another commit becomes necessary, convert the PR back to draft first and repeat the focused cycle.

Focused validation never replaces the full suite. A PR may be squash-merged only when:

- the root cause is documented;
- the diff is narrow;
- regression coverage exists where practical;
- no trading-safety invariant is weakened;
- all valid review threads are resolved;
- the stable `final-validation` gate passes on the exact final PR head.

When the task explicitly asks ChatGPT to merge after validation, verify the exact validated base/head immediately before squash merge. Use `scripts/agent_task.py merge-check` when a local/worktree host is available; otherwise verify the same lease from repository metadata. If the base or head moved, refresh and rerun final-head CI.

## Access and confidentiality

Do not paste repository credentials or broker session material into chats or issues. The connected GitHub application already supplies repository authorization for supported operations. Repository context reports exclude environment files, runtime data, logs, databases, and key material.
