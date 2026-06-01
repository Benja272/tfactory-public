---
name: pr-reviewer
description: >
  Reviews local diffs/branches against main with three parallel adversarial lenses
  (correctness + conventions, statistical/numerical devil's advocate, missing tests),
  consolidates only validated findings, and ends by PLANNING the fixes.
  Trigger: When asked to review a PR, review changes/a diff, or critique a branch before merge.
license: MIT
metadata:
  author: tfactory
  version: "1.0"
  scope:
    - root
  auto_invoke:
    - "Reviewing a PR or branch changes"
    - "Local code review of a diff"
    - "Critiquing changes before merge"
---

## Hard Rules — read before anything else

These override any contrary instinct. Violating them is worse than missing a finding.

1. **Default to findings, not approval.** Baseline assumption: the change has problems. `VERDICT: OK` requires positive evidence that every review area was checked and passed.
2. **Silence is not OK.** Every review area is assumed touched unless explicitly ruled out. An area you did not verify goes under `NOT VALIDATED` — never silently omit it.
3. **No assumptions, no inventions.** A claim in the PR body, a comment, or a test name that you cannot back with actual code, a query, or docs you read is **not** verified.
4. **Context before judgement — never review a diff in isolation.** Before flagging anything, understand WHY the change exists: read the commit/PR description, the relevant design docs (`docs/`, component `AGENTS.md`, the matching `tfactory-*` skill), and what the changed code is *for*. A line that looks wrong against the OLD behavior is often the intended NEW contract — review against the change's intent, not against the prior code. (This session nearly mis-filed a documented, intentional design as a "core bug" until the design doc was read.) When the intent is unclear, that ambiguity is itself a finding under `NOT VALIDATED`, not a guess.
5. **Read the surrounding CODE, not just the diff hunk.** The diff shows changed lines; the bug lives in the code around them. For every changed symbol read (a) the full changed function/method — not just the +/- lines, (b) its direct callers in the repo, (c) the functions it calls whose contract the change touches, and (d) the data structures it produces/consumes (the dataclasses / result types / cache keys / OHLCData) and how the value flows through the component. The hunk alone never reveals whether a number is in log- vs simple-return space, whether a field actually exists on the type being accessed, whether a cache key matches its producer, or whether an index aligns — those only show in the surrounding code. This repo's worst bugs hide exactly there (a result-type field renamed → every consumer breaks; a value read in the wrong return space).
6. **Cite file and line for every finding.** `src/core/validation/layers/walk_forward_layer.py:168: ...`, not "a precision issue somewhere". No citation ⇒ not a finding.
7. **If it can fail silently, leak future data, or compute P&L / a statistic incorrectly, it is a BLOCKER** — regardless of how small the diff looks. Quant correctness is the money here.
8. **If a fix looks right but no test covers it → MISSING TESTS, not BLOCKER.** Untested ≠ broken.
9. **Backtest numbers that change are not automatically a regression.** A P&L-semantics change shifts every number BY DESIGN. Distinguish a legitimate re-baseline (verify the new value is correct) from a real regression. Never weaken an assertion just to make it pass.
10. **Prioritise findings, skip the praise.** No preamble, no hedges. Ship the punch list, then the fix plan.

---

## Workflow

### Step 1 — Get the diff

```bash
git fetch origin main
git diff --stat origin/main...HEAD     # summary
git diff origin/main...HEAD            # full diff
git status                             # uncommitted changes?
```

If uncommitted changes exist, warn the user — they are not in the diff and won't be reviewed unless added.

### Step 2 — Detect cross-component surface changes

tfactory is a layered library; the dangerous changes cross component boundaries. Scan the diff; for any row that matches, verify the counterpart (read it, or spawn a quick parallel `Explore` agent) **before** the main review.

| Change detected in the diff | What to cross-check |
|---|---|
| A `result_types/*.py` dataclass field renamed/removed/retyped | EVERY consumer: validation layers, report generators, `ComprehensiveResults.get_validation_layer_details()`. Attribute-access mismatch fails at runtime (e.g. `.summary` vs `.position_sizing_summary`; `.p_value` on a type that lacks it). |
| `generate_signals` / `SignalCode` / `events_to_positions` / `resolve_positions` semantics | `backtest.py` `run_backtest`/`extract_trades`, and EVERY layer that resolves positions (optimization, walk-forward, wf-permutation, position-sizing). |
| `backtest.py` P&L or cost math | ALL backtest numbers shift — optimization `best_params`/metrics and all 5 layers. Confirm goldens/expected test values change BY DESIGN and each new value is correct. |
| `memory_cache` contract (`_oos_trade_returns_cache`, `_trade_returns_cache`, `_optimization_cache`, `_accumulated_returns`, `_base_walk_forward_complete`) | Downstream layers 4 and 5 that read those keys. A producer change with no consumer update = silent wrong data. |
| New field on a `*LayerConfig` | The layer actually reads it; orchestrator/`config_classes` plumbing; the persistent-cache fingerprint (config_hash) must include it or cache goes stale. |
| Log-return ↔ simple-return conversion touched | The `tfactory-log-returns` formulas. A wrong conversion is a BLOCKER (see §calibration). |
| A `MetricType` passed to `calculate_performance_metrics` | Must be the ENUM, not `.value` (string). A string raises "Unknown metric type". |
| A Jinja2 `{{ field }}` added in `templates/` | The generator must put `field` in the template context AND the layer must pass it via `strategy_info`. |
| `fingerprint.py` / cache key inputs changed | Stale-cache risk (config/param/data change must invalidate the key). Circular-import danger zone (`src/core/cache/` <-> `src/core/validation/base/`) must keep `TYPE_CHECKING` string annotations. |

**Counterpart missing or mismatched → BLOCKER.**

### Step 3 — Spawn three parallel review agents

Launch all three **in a single message** so they run in parallel. Each fetches the diff itself and applies its own lens. Use `subagent_type: Explore`.

#### Agent 1 — Reviewer (correctness, conventions, log-return correctness)

```
subagent_type: Explore

You review a Python quant/statistics library (tfactory). Start with:
  git diff --stat origin/main...HEAD
  git diff origin/main...HEAD
For every changed symbol read the full changed function, its callers in the repo, and the
relevant callees.

Review ALL changed files for:
- Correctness: None/KeyError/AttributeError derefs, off-by-one in window slicing
  (train/oos boundaries, warm-up slices), wrong return values, list-vs-scalar
  (run_backtest returns List[BacktestResult] — must unpack [0]; extract_trades returns a dict).
- tfactory conventions (CLAUDE.md): imports at top (NO imports inside functions), no relative
  imports, no function-in-function or wrapper functions, NO dicts returned across interfaces
  (return typed dataclasses), no `typing.Any` for interfaces, `Optional[Type]` for None-default
  params, OHLCData used for all bars. Naming: PascalCaseStrategy, {name}_strategy.py,
  PascalCaseResult, *LayerConfig, {Concept}Layer, create_{chart}, {Type}Generator, Test{Component}.
- LOG RETURNS (critical): everything internal is log returns. total_return is a SUM of log
  returns. NEVER pct_change() cumulative log returns; NEVER *100 a log return without exp(x)-1;
  drawdown must use the log-space formula; OHLCData is log-space by default.
- Error handling: NO swallowed errors — a bare/broad except that prints and continues while
  hiding a real bug is a BLOCKER; errors must propagate or be handled meaningfully.
- Magic literals: numeric/statistical constants (alpha, thresholds, ddof, min-trades) must be
  named, not inline.
- Consistency with existing patterns.

For each issue: [SEVERITY] file.py:line — clear description. Severity CRITICAL/HIGH/MODERATE/LOW.
Also: [NOT VALIDATED] <area> — <why you could not verify it>.
Only report real issues; do not flag correct code.
```

#### Agent 2 — Devil's Advocate (statistical/numerical pitfalls, leakage, silent corruption)

```
subagent_type: Explore

You are the devil's advocate reviewer for a quant/statistics library (tfactory). Start with:
  git diff --stat origin/main...HEAD
  git diff origin/main...HEAD
Read the full impact window for each changed symbol. Assume every happy-path assumption is wrong.

Hunt for:
- LOOK-AHEAD BIAS / DATA LEAKAGE (top priority): future data used in training; OOS window
  contaminated by warm-up/in-sample bars; parameters fit on data later used to validate; a trade
  whose entry index precedes oos_start; returns aligned so a pre-OOS bar contributes OOS P&L.
- NaN/inf: np.mean/std/min/max on empty or all-nan arrays; missing np.isfinite guards; a dataclass
  __post_init__ validator that rejects nan (e.g. f in [0,1]) fed a nan.
- Division by zero / undefined: Sharpe with zero std, ratios with zero denominator, log of a
  non-positive price/return.
- Off-by-one / window math: train_size/step_size/min_oos_size boundaries, slice [a:b] vs index
  intersection, signal/position vs returns length mismatch.
- ddof consistency: np.std ddof=0 vs sample ddof=1 across modules (permutation vs metrics).
- Cache correctness: stale result when config/params/data change but the fingerprint does not;
  key collisions; a producer cache key the consumer reads with a different key.
- Empty/edge cases: 0 trades, 0 valid periods, single bar, empty param grid — does it crash,
  return nan silently, or produce a misleading PASS?
- Silent degradation: errors swallowed with no log; nan returned as if a real value; a fallback
  that hides a failure from the operator.
- Statistical validity: p-value/multiple-testing correctness (FDR/FWER), permutation null
  construction, overfitting indicators, simple-vs-log space mixed in one calculation.

For each issue: [SEVERITY] file.py:line — description INCLUDING the bad research/production outcome.
Severity CRITICAL/HIGH/MODERATE/LOW. Also: [NOT VALIDATED] <area> — <why>.
Be specific — name the array, function, or window involved.
```

#### Agent 3 — QA Designer (missing tests, coverage gaps)

```
subagent_type: Explore

You are a QA test designer for a quant library (tfactory) using pytest. Start with:
  git diff --stat origin/main...HEAD
  git diff origin/main...HEAD
Then read the actual tests/ files for every changed module.

Find:
- New functions/methods with zero test coverage.
- Happy path tested but error/edge paths not: 0 trades, all-nan, empty/single-bar windows,
  boundary params, NOT_VALIDATABLE outcomes.
- Missing mathematical-precision assertions: log-return / P&L math needs tight tolerances
  (1e-12 for log returns, 1e-6 for statistical values) — see the tfactory-testing skill.
- Missing strict error tests: real problems should `pytest.raises`, not rely on warnings.
- Over-mocked tests that never exercise the real math; synthetic OHLC fixtures not used.
- Anti-leakage not tested where a change touches walk-forward/OOS (no test that a pre-OOS bar
  contributes zero P&L, no test that warmed positions == full-history positions).
- Cross-layer behavior changed but only unit-tested — integration scaffold missing.

For each gap: [MISSING TEST] file.py:function_or_line — scenario not covered and why it matters.
Do NOT use severity labels; all findings go to the MISSING TESTS section.
```

### Step 4 — Consolidate findings

1. **Deduplicate** — same file:line from multiple agents → merge, keep highest severity.
2. **Classify**:
   - Agent 1/2 CRITICAL that can fail silently, leak data, or miscompute P&L/stats → **BLOCKERS**
   - Agent 1/2 HIGH + MODERATE → **WARNINGS**
   - Agent 1/2 LOW → **LOW / SUGGESTIONS**
   - Agent 3 → **MISSING TESTS**
   - Any [NOT VALIDATED] → **NOT VALIDATED**
3. **Validate before trusting.** For each BLOCKER, confirm it against the actual code yourself (open the file, check the impact window). Do not forward an agent claim you have not verified — agents hallucinate. Drop or downgrade what you cannot confirm.
4. Emit VERDICT first (the reader must know pass/fail without scrolling):

```
## VERDICT
OK | NOT OK — <one sentence reason>

## BLOCKERS  (must fix before merge)
- [file.py:line] description — why it blocks + concrete fix direction

## WARNINGS
- [file.py:line] description

## LOW / SUGGESTIONS
- [file.py:line] nice-to-have

## NOT VALIDATED
- <area> — <why it could not be verified, and how to verify>

## MISSING TESTS
- <scenario that should be tested but isn't, and why it matters>
```

### Step 5 — Plan the fixes (this is how the review ends)

Reviews are **always local**. After the verdict, turn the **validated** findings into an actionable fix plan — do not stop at the punch list and do not post anything to GitHub.

For each validated **BLOCKER** and **WARNING** (skip `NOT VALIDATED` until verified; turn `MISSING TESTS` into test tasks), produce:

- **What**: the concrete change, by `file:line`.
- **Why**: the finding it resolves.
- **Test**: the test to add/update first (strict TDD — write the failing test, then fix).
- **Order & isolation**: group tasks by file. Shared files (`backtest.py`, `strategies.py`, `result_types/*.py`, `config_classes.py`) must be edited by **one writer at a time, sequentially** — never fan out parallel agents onto the same file (parallel writers on a shared file cause lost writes). Put shared-file tasks first, independent files after.

Output the plan as an ordered checklist:

```
## FIX PLAN
1. [BLOCKER] src/.../file.py:line — <change>  (test: tests/unit/test_x.py::<case>)
2. [WARNING] ...
...
Order: <which go first and why (shared files serialized)>
```

Then ask the user: **implement now (sequentially) or keep the plan?** If implementing, do it one writer at a time and re-run `source venv/bin/activate && python -m pytest tests/unit` after each shared-file change.

---

## Calibration — worked examples (real tfactory bugs)

**BLOCKER** (silent abort / wrong type):
```
- [src/core/validation/layers/position_sizing_layer.py:179] config.metric.value (the string
  "romad") is passed to calculate_performance_metrics, which expects the MetricType enum →
  raises "Unknown metric type" and aborts Layer 5 (swallowed by the surrounding try/except).
  Fix: pass config.metric (the enum). Every other layer already does.
```

**BLOCKER** (AttributeError reaching a user report):
```
- [src/core/result_types/tester_results.py:949] reads walk_forward_permutation_test.p_value, but
  WalkForwardPermutationResults has no p_value — the value lives in aggregate_analysis.mean_p_value
  / .is_robust. AttributeError → the validation report fails to generate.
```

**BLOCKER** (data leakage):
```
- [src/core/validation/layers/walk_forward_layer.py:OOS step] warm-up bars before oos_start must
  NOT contribute OOS P&L and no trade may originate before oos_start. Verify positions are sliced
  to [oos_start:oos_end] and oos_log_returns intersects only OOS bars.
```

**WARNING** (smell, not a correctness bug):
```
- [src/core/strategies.py:224] dead ffill() no-op (series is 0-initialized, no NaN) with a
  misleading "Hold positions between crossovers" comment. Remove the dead lines.
```

**MISSING TEST**:
```
- [src/core/signal_conversion.py:events_to_positions] the CLOSE-when-long-with-shorts-ON path
  (must exit to flat, not reverse) is not covered — the exact ambiguity the vocabulary exists to
  resolve.
```

---

## Gotchas

- Run tests with `source venv/bin/activate && python -m pytest` — bare `pytest` can miss `pythonpath` on some files.
- Pre-commit hooks (ruff lint/format + fast pytest) run on commit; unused variables (F841) and format diffs will block a commit and abort it — fix them, re-stage, re-commit.
- A backtest-number change may be intended (P&L semantics). Confirm the new value is correct before treating a failing golden as a regression; never weaken an assertion to pass.
- Agents can hallucinate findings — Step 4.3 (verify every BLOCKER yourself) is mandatory.

## Related skills

| When you also need to... | Invoke |
|--------------------------|--------|
| Write/inspect tests for the fixes | `tfactory-testing` |
| Verify log-return / P&L math | `tfactory-log-returns` |
| Reason about validation-layer wiring | `tfactory-validation` |
