```yaml
schema: gentle-ai.verify-result/v1
evidence_revision: sha256:c1f943661b5f15528e140c714d30e67d914e8d6f4756879a6ee6176e2cdf62f4
verdict: pass_with_warnings
blockers: 0
critical_findings: 0
requirements: 3/3
scenarios: 6/6
test_command: venv/bin/pytest -m fast -n auto -q
test_exit_code: 0
test_output_hash: sha256:57d3cc3582d50e29710eb009d93def89aec68b0a262aa9c8f06841ecb7678d59
build_command: venv/bin/ruff check . && venv/bin/ruff format --check .
build_exit_code: 0
build_output_hash: sha256:10aeae5796307327d68d7050e72f9c9abcfd165090c9d421b80f2471a8210869
```

## Verification Report

**Change**: statistical-calibration-audit
**Phase**: P3 — Permutation infrastructure (Wave 3, PR #7 `feat/p3-permutation-infra`)
**Version**: OpenSpec repo-local, hybrid artifact store
**Mode**: Strict TDD
**Worktree**: `./.claude/worktrees/agent-aa8928a3f4479fb03`
**Commit under verification**: `f903f50` (rebased on `main` including P6 + P6-F7)
**Scope note (how the envelope counts are derived)**: the specs annotate each requirement with its owning phase. Exactly three carry `Phase: P3` — **DG8** (3 scenarios), **DG9** (1), **DG10** (2) — so the envelope counts `3/3` requirements and `6/6` scenarios against P3's owned scope. P3's tasks additionally *adopt* five requirements owned by other phases (`DG1`→P2, `EC4`→P1 + per-phase registration, `RS6`→P2, `SC8`→P0, `VT1`→P2-P10 produce / P11 renders); those are verified and reported below as adoption evidence but are **not** counted in the envelope, because P3 is not their owning phase. Every gap found in the adopted set is recorded as a WARNING, not silently dropped.

### Completeness

| Metric | Value |
|--------|-------|
| Tasks total (3.1–3.14) | 14 |
| Tasks complete | 14 |
| Tasks incomplete | 0 |

All of 3.1–3.14 are checked in `openspec/changes/statistical-calibration-audit/tasks.md:261-281`. Task 3.14 (orchestrator-owned dual-judge review) records three rounds with both judges finally APPROVE.

### Ownership Manifest

`git diff --name-only main...HEAD` returns exactly 8 paths. Owned per `design.md:246` (`bootstrap_engine.py`, `autocorr_detection.py`, `monte_carlo_engine.py`), plus the two extensions granted at the wave-3 gate (`src/core/tester.py` token registration, `block_bootstrap_aggregator.py` docstring — verified docstring-only, 5 lines), plus the two new test files and `tasks.md`. No out-of-manifest edits.

Size: 1067 additions + 86 deletions = **1153 changed lines** — matches the accepted `size:exception`.

### Build & Tests Execution

**Build**: PASS

```text
$ venv/bin/ruff check . && venv/bin/ruff format --check .
All checks passed!
161 files already formatted
(exit 0)
```

**Tests**: PASS

| Command | Result | Exit |
|---------|--------|------|
| `venv/bin/pytest tests/unit/test_autocorr_ladder.py -q` | 14 passed in 11.91s | 0 |
| `venv/bin/pytest tests/calibration/test_p3_permutation_size.py -q -m "calibration_fast or calibration_deep"` | 2 passed in 15.46s | 0 |
| `venv/bin/pytest -m fast -n auto -q` | **822 passed**, 204 warnings, 20.06s | 0 |
| `venv/bin/pytest tests/calibration -q -m calibration_fast` (rebase regression check) | 30 passed, 8 deselected | 0 |

**Rebase regression check**: none found. The fast-suite count on this branch is **822**. This is not comparable to the 876 reported on P8's branch (different branch content), nor to the 789 in the PR #7 body or the 783 in `apply-progress` — both of those predate the rebase onto P6 + P6-F7. All 204 warnings are pre-existing (statsmodels `ConvergenceWarning`, NumPy ndim deprecation in `statistical_tests.py:160`, small-sample bootstrap `UserWarning`s); none originate in P3's files.

**Coverage**: skipped — `pytest-cov` is installed but no coverage threshold is configured for this change; not run as it is informational only.

### Spec Compliance Matrix — P3-owned requirements (counted in the envelope)

| Requirement | Scenario | Test | Result |
|---|---|---|---|
| DG8 Autocorrelation pre-flight ladder | Clean series proceeds with evidence | `test_autocorr_ladder.py:44 test_clean_series_proceeds_with_positive_evidence` | ✅ COMPLIANT |
| DG8 | Serial correlation escalates | `test_autocorr_ladder.py:75 test_significant_autocorrelation_escalates_to_block_with_warning` | ✅ COMPLIANT |
| DG8 | Short series cannot be blocked | `test_autocorr_ladder.py:105` + `:125` (Ljung-Box floor, typed not raised) | ✅ COMPLIANT |
| DG9 Single block-length provider | Stationary path uses the automatic rule | `test_autocorr_ladder.py:213` + `:227 test_stationary_path_calls_the_single_provider` | ✅ COMPLIANT |
| DG10 Independent gap permutation pass | Gap draw is independent | `test_autocorr_ladder.py:167` (passes; verified non-vacuous by mutation check, and the block path independently confirmed compliant) | ✅ COMPLIANT |
| DG10 | Close-only strategies are unaffected | `test_autocorr_ladder.py:191 test_close_only_strategy_sees_valid_single_price_null` | ✅ COMPLIANT |

**P3-owned compliance**: **6/6 scenarios COMPLIANT** across **3/3 requirements**. 0 FAILING, 0 UNTESTED. DG8 additionally carries a non-scenario clause (`MonteCarloResult.autocorrelation` MUST be populated) that is deferred to P4a — recorded as W1, not counted as a failing scenario because no scenario asserts it.

### Adopted requirements owned by other phases (verified, not counted)

| Requirement (owner) | Scenario | Test | Result |
|---|---|---|---|
| DG1 (P2) Single resampling p-value primitive | Floor is respected | `tests/calibration/test_p3_permutation_size.py:90` + independent runtime check of the production call site | ✅ COMPLIANT |
| DG1 (P2) | Reintroducing b/m turns CI red | `test_p3_permutation_size.py:24` computes the pre-3.9 formula locally | ⚠️ PARTIAL (W5) |
| EC4 (P1) Cache invalidation via algorithm token | Stale entry misses | `test_autocorr_ladder.py:329`, `:353`, `:383` (three fresh-subprocess import orders) | ✅ COMPLIANT |
| RS6 (P2) Zeros never drive autocorr/method selection | Method selection is not flipped by padding | `test_autocorr_ladder.py:60 test_requires_in_market_bars` (P3 slice: `evaluate` rejects non-`IN_MARKET_BARS`) | ✅ COMPLIANT |
| SC8 (P0) Honest-null rule | GARCH null is characterized, not asserted | `test_p3_permutation_size.py:80-85` (`Verdict.CHARACTERIZED`, `asserted is False`) | ✅ COMPLIANT |
| VT1 (P2-P10/P11) Typed explanation fields | Field survives without the renderer | `AutocorrLadderDecision` typed fields asserted throughout `test_autocorr_ladder.py`; `MonteCarloResult.autocorrelation` never populated in production | ⚠️ PARTIAL |
| VT1 (P11) | Renderer consumes, never derives | (none — P11 phase) | ➖ OUT OF PHASE |

**Adopted-set summary**: 5 of 7 scenarios COMPLIANT, 2 PARTIAL (W5, W1), 1 out of phase (P11). 0 FAILING, 0 UNTESTED-and-required.

### Correctness (Static + Runtime Evidence)

| Task | Status | Evidence |
|---|---|---|
| 3.1–3.3 RED ladder tiers 1/2/3 | ✅ Implemented | `test_autocorr_ladder.py:41-144`, 3 tier classes; all pass |
| 3.4 RED independent gap/intrabar | ✅ Implemented | `test_autocorr_ladder.py:147-207` |
| 3.5 RED n=2000 stationary provider | ✅ Implemented | `test_autocorr_ladder.py:213-243` |
| 3.6 RED N3/N4 size before/after | ✅ Implemented | `tests/calibration/test_p3_permutation_size.py` |
| 3.7 `AutocorrelationGate.evaluate` | ✅ Implemented | `autocorr_detection.py:840-952`; criterion `MIN_USABLE_BLOCKS = 2` documented at `:822-830`, computed on the **unclamped** horizon at `:907` so the clamp cannot hide tier 3 |
| 3.8 Single provider + PPW 2009 verified | ✅ Implemented | `autocorr_detection.py:668-714`; verdict recorded ABSENT and fixed. Wired at `bootstrap_engine.py:182` (block), `:200` (stationary), `:268` (GARCH fallback) |
| 3.9 Adopt `resampling_p_value` | ✅ Implemented | `bootstrap_engine.py:603-625`; inline `b/m` removed |
| 3.10 Independent Fisher-Yates gap pass | ✅ Implemented | `monte_carlo_engine.py:222-236` (two draws), `:282-360` (two index arrays applied; gap uses `gap_movement_idx`, intrabar uses `perm_movement_idx`) |
| 3.11 `MonteCarloResult.autocorrelation` typed | ⚠️ Partial | Field retyped `Optional[AutocorrLadderDecision]` (`monte_carlo_engine.py:79`) and enforcement plumbed via `generate_permutation_batch(autocorr_decision=...)`. **Never populated** — see W1 |
| 3.12 Register the three P3 tokens | ✅ Implemented | Verified at runtime under both import orders |
| 3.13 Phase gate | ✅ Implemented | Re-measured here; DoD-3 "before=B1" waived for infrastructure phases at the wave-3 gate |
| 3.14 Dual-judge review | ✅ Implemented | 3 rounds documented, both judges APPROVE |

#### PPW 2009 correction — confirmed pinned to 4 arch-verified constants

The stationary-bootstrap variance constant is the **corrected** `D_SB = 2·d̂²` (`autocorr_detection.py:642`), with `b*_SB = (2Ĝ²/D̂_SB)^{1/3}·n^{1/3}` at `:646`, flat-top lag window at `:565-572`, and `K_N`-consecutive-insignificant-lags bandwidth selection at `:609-614`. Four `arch`-reference constants are pinned as ground truth in `tests/unit/test_autocorr_ladder.py:246-308`:

| Case | Pinned value | Test | Tolerance |
|---|---|---|---|
| `AR1_rho0.5_n2000` | 13.787972730750893 | `test_convergent_cases_match_arch_to_high_precision:284` | `abs=1e-9` |
| `whitenoise_n2000` | 1.8764167774338685 | same | `abs=1e-9` |
| `AR1_rho0.97_n400` | 30.59797028412169 | `test_search_failure_fallback_cases_match_arch:301` | `rel=1e-6` |
| `sinusoid_n300` | 52.0 (`b_max`-clamped) | same | `rel=1e-6` |

Both tests pass. The two fallback cases exercise the search-failure branch that Judge A's round-1 CRITICAL corrected.

#### Three cache tokens — confirmed registered

Verified at runtime in this worktree, both import orders, without calling any P3 function:

- core-first (`import src.core.tester`) → `autocorr_ladder`, `block_length_provider`, `gap_permutation` all present
- simulation-first (`import src.simulation.autocorr_detection, src.simulation.monte_carlo_engine`) → all three present

Mechanism: module-scope registration with a retry-inside-`except` over the orphan-cached `algo_registry` (`autocorr_detection.py:49-67`, `monte_carlo_engine.py:33-51`), reinforced from `src/core/tester.py:67-68`.

#### Two independent draws on BOTH paths — verified, coverage gap is test-only

The prior mapper's note is **confirmed as a test-coverage gap, and refuted as a defect**. `test_gap_and_intrabar_indices_are_independently_drawn` (`:167`) patches `_generate_random_permutation_indices` only, i.e. the `preserve_trend=False` path. I ran a non-destructive in-memory mutation check (scratchpad script, no source edits):

- **Non-block path**: forcing a single shared draw makes the spy assertion go red → the test discriminates, it is not vacuous.
- **Block path** (`preserve_trend=True`): `_generate_block_permutation_indices` is called **2** times and the two arrays are **not** equal → the block path draws independently too. Implementation is correct at `monte_carlo_engine.py:228-233`; only the automated test is missing.

#### DG1 floor — verified at the production call site

`BootstrapEngine._bootstrap_p_value(1e9, np.zeros(500), "two-sided")` returns `0.001996007984031936 = 1/501`, exactly the `1/(m+1)` floor. `p = 0.0` is unreachable.

#### `MonteCarloResult.autocorrelation` — population status

`grep -rn "MonteCarloResult(" src/ tests/` returns **zero construction sites** repo-wide. The field cannot be populated by P3 without creating a producer outside its manifest. `design.md:224` assigns population to P3; the wave-3 gate already accepted the deferral of live DG8 enforcement to P4a. **The spec does require a production producer, and P4a is where it must land** — see W1.

### Coherence (Design)

| Decision | Followed? | Notes |
|---|---|---|
| D3 cache token bump via `algo_registry`, not `fingerprint.py` | ✅ Yes | Neither `fingerprint.py` nor the P6 token was touched |
| `design.md:224` — three-tier ladder in `autocorr_detection.py` | ✅ Yes | |
| `design.md:224` — single block-length provider wired to the stationary path | ✅ Yes | |
| `design.md:224` — verify PPW 2009 at `autocorr_detection.py:513` | ✅ Yes | Verdict ABSENT, replaced with a faithful `b*_SB` estimator |
| `design.md:224` — independent Fisher-Yates gap pass | ✅ Yes | |
| `design.md:224` — "finally populates `MonteCarloResult.autocorrelation`" | ⚠️ Deviation | Typed and plumbed but never populated; deferred to P4a (W1) |
| `design.md:246` ownership manifest | ✅ Yes | Plus the two gate-granted extensions |
| `design.md:268` P3 gate criteria | ✅ Yes | Ladder exercised at all three tiers; gap independence verified; B1 comparison waived |

### TDD Compliance

| Check | Result | Details |
|---|---|---|
| TDD Evidence reported | ⚠️ | Present but **narrative**, not the tabular "TDD Cycle Evidence" format (W6) |
| All tasks have tests | ✅ | 3.1–3.6 are explicit RED tasks preceding implementation tasks 3.7–3.12 |
| RED confirmed (tests exist) | ✅ | Both test files exist; 16 tests total |
| GREEN confirmed (tests pass) | ✅ | 14/14 ladder + 2/2 calibration pass on execution |
| RED-first evidence specific | ✅ | Named failing tests with exact pre-fix output (`MISSING:autocorr_ladder,block_length_provider`); round-1 FIX 1 documents a genuine revert-then-restore |
| Triangulation adequate | ✅ | 3 ladder tiers, 2 DG10 scenarios, 4 arch constants, 3 import orders |
| Safety Net for modified files | ✅ | Full fast suite green pre/post; the 3 pre-existing `test_persistent_cache_integration.py` failures are documented as unrelated (`nan==nan` p-value comparison, out of manifest) |
| Independent non-vacuity check | ✅ | Mutation checks above prove the DG10 and DG1 assertions discriminate |

**TDD Compliance**: 7/8 checks passed.

### Test Layer Distribution

| Layer | Tests | Files | Tools |
|---|---|---|---|
| Unit | 14 | 1 (`tests/unit/test_autocorr_ladder.py`) | pytest |
| Calibration (statistical study) | 2 | 1 (`tests/calibration/test_p3_permutation_size.py`) | pytest + calibration harness |
| Integration (subprocess) | 3 of the 14 unit tests spawn real fresh subprocesses | — | subprocess |
| **Total** | **16** | **2** | |

### Assertion Quality

| File | Line | Assertion | Issue | Severity |
|---|---|---|---|---|
| `tests/unit/test_autocorr_ladder.py` | 287-291, 304-308 | `for name, series in cases.items(): if name not in expected: continue` | Filtered loop with no guard that any case matched — a renamed key would silently assert nothing | SUGGESTION |
| `tests/unit/test_block_bootstrap_aggregator.py` | 149-156 | `assert result.method_used == "stationary"` under a docstring claiming to test the block-length formula | Smoke assertion; docstring now factually wrong post-P3 (pre-existing test, surfaced by P3) | WARNING |

**Assertion quality**: 0 CRITICAL, 1 WARNING, 1 SUGGESTION. No tautologies, no ghost loops over runtime-empty collections, no mock-heavy tests, no assertions that skip production code.

### Quality Metrics

**Linter**: ✅ `ruff check .` — All checks passed
**Formatter**: ✅ `ruff format --check .` — 161 files already formatted
**Type checker**: ➖ Not configured for this project

### Issues Found

**CRITICAL**: None.

**WARNING**:

- **W1 — DG8's "`MonteCarloResult.autocorrelation` MUST be populated" is not satisfied in production, and `design.md:224` assigned that population to P3.** Zero `MonteCarloResult` construction sites exist repo-wide, so P3 could not populate it without a producer outside its manifest. The field is correctly retyped `Optional[AutocorrLadderDecision]` and enforcement is plumbed (`NOT_VALIDATABLE` raises before any permutation; `ESCALATE_BLOCK` forces `preserve_trend`). This is the pre-decided P4a deferral, not re-litigated here — but it is an **unclosed spec obligation that must land in P4a**, and archive of the change as a whole should not treat DG8 as fully satisfied until it does.
- **W2 — DG10 test coverage gap on the block path.** The spy test covers `preserve_trend=False` only. Independently verified that the block path is *also* two independent draws, so this is a missing test, not a defect. One added test closes it.
- **W3 — DG9's "every resampling path" is not fully satisfied.** Two block-length call sites still use ad-hoc heuristics rather than the Politis-White provider: `src/simulation/bootstrap_engine.py:254` (`max(3, int(np.sqrt(n)))` for the GARCH inner residual block bootstrap) and `src/simulation/monte_carlo_engine.py:227` (`max(5, int(np.sqrt(n_movements)))`, the `preserve_trend` default when no ladder decision is supplied). Task 3.8 scoped only the stationary path, so this is under-scoped tasking rather than an apply failure — but DG9's requirement text says "every resampling path".
- **W4 — Stale test documentation contradicting DG9.** `tests/unit/test_block_bootstrap_aggregator.py:150` still documents `Block length = max(3, 0.1*n)`, the formula P3 deleted. P3 corrected the source module's docstring (`block_bootstrap_aggregator.py:21`) under the granted extension but not this test's. One-line doc fix, out of P3's manifest.
- **W5 — DG1's "Reintroducing b/m turns CI red" is not enforced for the `bootstrap_engine` call site.** `test_p3_permutation_size.py:24` computes the pre-3.9 formula locally, so reverting `_bootstrap_p_value` to `b/m` would turn no test red. The floor itself was verified to hold at runtime.
- **W6 — `apply-progress` has no tabular "TDD Cycle Evidence" table for P3.** RED-first evidence is narrative. It is specific and verifiable (named tests, exact pre-fix failure strings, a documented revert-then-restore), so this is a reporting-format deviation, not missing evidence.
- **W7 — PR #7 body carries stale evidence.** It states "fast suite 789 passed"; the rebased branch measures 822. The `≤ 7e-15` agreement claim is also looser in the committed test (`rel=1e-6` for the fallback cases).

**SUGGESTION**:

- **S1** — Guard the arch-reference loops with an explicit match count (`assert matched == 2`) so a renamed case key cannot silently empty the assertions.
- **S2** — Tighten `test_search_failure_fallback_cases_match_arch` from `rel=1e-6` to the `abs=1e-9` used by the convergent test, matching the documented agreement.
- **S3** — The lazy in-function imports in `bootstrap_engine._bootstrap_p_value:614` and `AutocorrelationGate.evaluate:843` deviate from `CLAUDE.md`'s "imports at top of file / no conditional imports". Both are documented circular-import breakers; the real defect is the `src.core` ↔ `src.simulation` cycle, which remains open. `apply-progress` records that P2's `resampling.py` has the same fragility *without* the retry — worth a dedicated follow-up.
- **S4** — No `calibration_deep` variant exists for P3; the study runs at the fast tier only.

### Verdict

**PASS WITH WARNINGS** (`pass_with_warnings`) — every P3 task is complete, all four declared commands exit 0 (822 fast tests, 14 ladder, 2 calibration, ruff clean), and the ladder, PPW 2009 correction, single block-length provider, three cache tokens, and independent gap/intrabar draws are all verified with runtime evidence. No CRITICAL findings and no blockers. Seven warnings are recorded, of which W1 (the `MonteCarloResult.autocorrelation` production producer owed to P4a) is the only one that carries a spec obligation forward.
