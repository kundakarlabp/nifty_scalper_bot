# Agent tooling design

## Objective

Reduce repeated GitHub searches, file-by-file retrieval, duplicated architecture discovery, and unnecessary model context while retaining independent CI validation and trading-safety controls.

## Evidence adapted

### Aider repository maps

Aider describes the central problem in larger codebases as finding the correct code and understanding how it relates to the rest of the repository. Its repository map uses parsed symbols and signatures to provide concise whole-repository context and ranks the most relevant portions to fit a token budget.

Adaptation in this repository:

- `scripts/agent_context.py` parses Python syntax without importing runtime modules.
- It ranks matching paths and symbol signatures.
- It links likely regression tests.
- It emits a compact reading order rather than packing complete source files.

Source: `Aider-AI/aider`, repository-map documentation.

### SWE-agent Agent-Computer Interface

SWE-agent reports that simple, model-oriented commands and feedback formats make it easier for an agent to browse, view, edit, and execute repository work. The important principle is a constrained, repeatable interface rather than ad hoc browsing.

Adaptation in this repository:

- one issue title triggers one standardized context report
- one repository workflow defines investigation, editing, validation, PR, and merge stages
- `scripts/agent_check.py` provides a deterministic changed-file-to-test plan

Source: `SWE-agent/SWE-agent`, architecture documentation.

### Repomix code compression

Repomix uses syntax parsing to preserve imports, function signatures, class structures, and interfaces while removing implementation detail, reducing context size for architecture and code analysis.

Adaptation in this repository:

- context reports show paths and signatures, not full implementations
- implementation files are retrieved only after ranking
- runtime-data and environment paths are excluded

Source: `yamadashy/repomix`, code-compression documentation.

### Serena semantic retrieval

Serena emphasizes symbol-oriented code navigation using language-server-style operations rather than treating the repository as undifferentiated text.

Adaptation in this repository:

- classes, methods, functions, line numbers, and related tests are surfaced directly
- exact symbols and log event names are preferred in task requests
- broad repository reads are a fallback, not the first action

Source: `oraios/serena`.

## Architecture for the available environment

The user currently has ordinary ChatGPT chats and the GitHub connector, but no persistent local clone or dedicated coding VM. The implemented path therefore uses GitHub itself as the durable workspace:

```text
ChatGPT request
→ GitHub connector authorization
→ compact repository contract and map
→ optional owner-created Agent Context issue
→ GitHub Actions context report
→ targeted GitHub file retrieval
→ branch and narrow code changes
→ pull request
→ independent GitHub Actions validation
→ squash merge after final-head evidence
```

## Why a personal access token is not the primary optimization

A token changes authorization, not code understanding. It does not automatically provide:

- repository structure
- symbol relationships
- test ownership
- root-cause isolation
- executable validation
- durable context between chats

The connected GitHub application already supports authorized repository reads and writes in ChatGPT. The principal efficiency gains come from reducing discovery and context volume, not from changing the credential mechanism.

## Executable guardrails

- `scripts/agent_task.py` is the public façade; other agent scripts are focused internal components.
- `docs/architecture/agent_manifest.json` is the SSOT for ownership, risk markers, validation routing, and architecture rules.

- `scripts/agent_check.py` classifies change risk and selects exact importing/co-located tests first, with SSOT area-suite fallback when no direct test is found.
- `scripts/architecture_lint.py` enforces mechanically provable ownership boundaries.
- `scripts/agent_task.py merge-check` rejects stale validated base/head combinations before merge.
- `scripts/agent_failure_learn.py` classifies repeated CI failures without mutating repository memory.
- Failed CI logs can be classified with the existing `scripts/agent_failure_learn.py` when needed, without a separate workflow for every CI completion.

These tools turn recurring reasoning into deterministic repository feedback.

## CI execution model

- The existing draft job runs the canonical debt-safe style preflight, then focused checks. A tracked working-tree change always fails the draft with an exact Python correction diff, even if the normalized checkout passed tests. No automatic commit/push, additional workflow, or change to final validation is permitted.
- Changed-code quality and deterministic broker-free E2E remain independent jobs.
- The normal non-slow pytest surface is partitioned by `scripts/ci_test_shard.py` into deterministic file-level shards.
- Every discovered pytest-style file belongs to exactly one normal shard.
- Final CI uses source-file size as a stable low-cost runtime proxy and greedily balances shard weight; the plain API keeps round-robin behavior for callers without weights.
- Shard coordinates come from GitHub's matrix strategy context, not a second routing table.
- Each job uses one dependency resolver/install pass with pip caching; no virtualenv artifact/cache layer is added.
- `final-validation` depends directly on the matrix result instead of launching an intermediate aggregate runner.
- The quality job resolves the diff before Python setup, skips Python installation for non-Python changes, and runs architecture lint only when production Python changed.
- Global `pytest --collect-only` is not repeated in final CI because the normal shards collectively collect every discovered test file.
- The Black delta checker first batch-checks the current changed set in one process and falls back to debt-aware per-file comparison only when needed.
- Marker exclusions remain identical to the previous monolithic normal-suite command, so E2E/slow tests are not duplicated.

Sharding changes elapsed CI time only; it does not replace full-suite coverage.

## Validation assets

- `docs/contracts/contract_manifest.json` indexes machine-readable boundary contracts and executable samples.
- `tests/fixtures/replay/golden_market_path.csv` is the canonical sanitized market-path replay fixture.
- `tests/properties/` uses generated inputs to test deterministic invariants rather than only hand-picked examples.
- `benchmarks/agent/historical_regressions.json` is the historical coding-agent regression set.
- `scripts/agent_benchmark.py` validates or runs selected historical regression cases without starting the live runtime.

These assets extend existing runtime owners and replay infrastructure; they are not parallel production systems.

## Safety boundaries

- Generated context never imports or executes bot source.
- Known environment, database, log, runtime-data, backup, and key paths are excluded.
- Live execution is never needed for context generation or automated tests.
- Context ranking does not override `AGENTS.md` ownership or trading invariants.
- Focused validation is advisory; the complete CI suite remains mandatory before merge.

## Institutional engineering memory

Recurring coding-agent failures are captured in `docs/ENGINEERING_FAILURE_PATTERNS.md`. Add a pattern only after the root mechanism is understood and the failure is repeated, costly, safety-relevant, or easy to reintroduce.

Prefer prevention in this order:

```text
formatter/linter/type checker
→ focused regression or architecture test
→ agent tooling
→ concise failure-pattern note
```

The document should shrink when automation makes a prose warning unnecessary. It is not a chronological incident log.

## Maintenance

When architecture changes:

1. Update `docs/architecture/agent_manifest.json` once; human docs should reference it rather than restating ownership/routing tables.
2. Add a tooling regression test if ranking, impact selection, classification, or quality-preflight behavior changes.
3. Record a durable failure pattern only when it meets the institutional-memory criteria above.
4. Keep the global repository contract compact; detailed procedures belong in skill files and these tooling documents.
