---
name: tfactory-strategy-research
description: >
  Research loop that turns a trading idea into a validated or honestly rejected strategy:
  framing, detector fidelity, predictive content, pre-registration, one measurement,
  trade forensics, iteration on the same idea, held-out look, and auditing the validation itself.
  Trigger: When turning a trading idea into a strategy, iterating on a strategy hypothesis,
  diagnosing why a strategy fails, or preparing a held-out look.
license: MIT
metadata:
  author: tfactory
  version: "1.0"
  scope:
    - root
    - strategies
  auto_invoke:
    - "Turning a trading idea into a strategy"
    - "Iterating on a strategy hypothesis"
    - "Diagnosing why a strategy fails validation"
    - "Preparing a held-out look"
---

## When to Use

- Turning a trading idea (the owner's or a published one) into a strategy
- Iterating on a strategy hypothesis after a failed or partial result
- Diagnosing why a strategy fails, down to the individual trades
- Preparing, deciding or recording a held-out look
- Checking whether the validation itself is too strict or wrong

This skill decides WHAT to test, in what order, and how to read it. Siblings:
[tfactory-strategy](../tfactory-strategy/SKILL.md) (how to code the class) and
[tfactory-validation](../tfactory-validation/SKILL.md) (how to run the layers).

---

## Principles

1. **One idea at a time.** Iterate on the same idea until its stopping rule fires. A new family is a new S0, never a reaction to a failure.
2. **A reason before a test.** Every rule, filter and parameter has an economic or microstructure reason written before it is measured.
3. **Development for design, held-out for verdict.** Held-out symbols are never fetched, plotted or scored during design.
4. **Measure once.** One outcome run per pre-registration. Whatever comes to mind afterwards is a lead for the next one.
5. **Beat the benchmark or it is exposure.** A profit that does not beat the same-universe benchmark on the same bars is market exposure, not skill.
6. **A negative result is "not detected at this power".** State the power next to it.

---

## The Loop

"Outcome" = any return, P&L, win rate or p-value. Counts, geometry and timing are outcome-free.
The campaign log calls S3 "stage A" (counts only) and S6 "stage B" (outcomes once).

### S0 Frame
- **Purpose**: decide whether the idea deserves a test, and fix where it will be judged.
- **Produce**: the idea in the owner's own words; the economic or microstructure reason; who is on the other side and why a large player has not already removed it; the universe, with a development / held-out split made by a rule written before any price is loaded (at least 6-8 development names); the benchmark; price series and vendor, window, cost model; the stopping rule for the idea (see S8).
- **Universe**: prefer capacity-constrained or neglected universes over the most-watched large caps and majors, and state the cost of going there (spreads, thin data, survivorship and delisting bias).
- **Exit**: the owner confirms the wording; split rule, benchmark and stopping rule are in the research log.
- **Forbidden**: loading a price before the split rule is written; choosing a universe because an earlier result looked good there.

### S1 Detector fidelity
- **Purpose**: prove the code detects what the owner means, using only what is known at the signal bar. No return is computed.
- **Produce**: the detector; a truncation test (recompute on data cut at each signal bar: zero mismatches, and a deliberately leaky control must be caught); a seeded random snapshot gallery with the pattern drawn as known at the signal bar and any later extension dashed; the share of bars where the filter is on, for real and for shuffled data.
- **Exit**: the owner says "this is what I meant"; zero truncation mismatches. A filter that is on for almost all bars, real and shuffled alike, detects nothing: redesign or drop it.
- **Forbidden**: any return, P&L or win rate; hand-picked examples; lines drawn with later bars.

### S2 Predictive content
- **Purpose**: test whether the pattern state says anything about the future, stripped of any trading rule.
- **Produce**: forward returns at pre-stated horizons conditional on the pattern state, against matched baselines (same asset, same period, pattern absent); the same statistic on shuffled returns, to separate mechanical artefacts from real structure. Measure outside the window the pattern was fitted on. This is outcome-bearing: register it.
- **Exit**: content with the sign the reason predicts, distinguishable from both baselines. No content means the idea stops here or returns to S1 with a new reason: a trading rule cannot create content that is not there.
- **Forbidden**: in-window statistics (a fit manufactures reversion inside its own window); scanning horizons until one works.

### S3 Trading rule and grid
- **Purpose**: turn the content into entry, exit and a small trainable grid without seeing an outcome.
- **Produce**: the exact entry, exit and position rule; a small grid where every parameter and value has a reason; fixed constants named as fixed; pooled trade COUNTS per combo against the panel gate, on the full window and on the in-sample prefix; the frozen grid.
- **Exit**: the grid clears the pooled gate with the margin stated in advance and is frozen on counts only; batch positions equal single-run positions; the truncation test passes on final positions.
- **Forbidden**: returns, equity curves or exit reasons with P&L; relaxing `MIN_TRADES_PER_YEAR` or the gate; widening the grid later.

### S4 Power
- **Purpose**: know what a pass and a fail can mean before seeing either.
- **Produce**: the smallest effect detectable at the decision alphas for this universe and sample (analytic); when possible a planted-edge positive control through the real pipeline; the size of any new null on a known-null panel.
- **Exit**: the detectable effect is recorded next to the effect the reason predicts.
- **Forbidden**: relaxing the gate or alpha. If under-powered, enlarge the development universe by a pre-stated rule or record the low power explicitly.

### S5 Pre-registration
- **Purpose**: fix everything that could bend after the numbers.
- **Produce**: a research-log entry from [assets/PREREG_TEMPLATE.md](assets/PREREG_TEMPLATE.md): hypothesis, reason, exact rule, frozen grid, null, falsifiers, how each number is computed, reading rule, and what would count as a deviation.
- **Exit**: written and dated before any outcome exists.
- **Forbidden**: any change afterwards. A needed change is a dated amendment written before the affected number is computed.

### S6 Measure once
- **Purpose**: obtain the outcome exactly as registered.
- **Produce**: a scratch `Strategy` subclass under `.work/<topic>/`, run through the real panel pipeline without touching the repo; each falsifier judged by the letter; the benchmark on the same bars (drift); the p-value of a correctly sized null next to any letter-of-the-law pass; register rows.
- **Exit**: every falsifier is PASS or FAIL with its number, recorded whatever it is.
- **Forbidden**: a second run with a variation; dropping an asset, period or combo after the numbers.

### S7 Forensics
- **Purpose**: learn from the individual trades, whatever the outcome.
- **Produce** (see [assets/FORENSICS_CHECKLIST.md](assets/FORENSICS_CHECKLIST.md)): a trade ledger with MAE/MFE and context features; the failure taxonomy (immediate break / went right then came back / slow bleed / stopped then reached the target anyway); entry-timing counterfactuals as diagnostics; winners versus losers with n and a multiple-comparison caveat; seeded random entry snapshots with indicators for the owner.
- **Exit**: at most three leads, each with a reason, ranked.
- **Forbidden**: calling a lead a finding. A lead is a hypothesis for the next pre-registration.

### S8 Iterate
- **Purpose**: improve the SAME idea.
- **Produce**: one lead taken back to S3 (or S1 if fidelity failed) and a new registered iteration with its number.
- **Exit**: all falsifiers pass (go to S9), or the stopping rule written at S0 fires (go to S10). Example rule: no content at S2, or N registered iterations without a falsifier pass.
- **Forbidden**: unregistered iterations; switching family after a failure. Development p-values lose meaning as iterations accumulate; that is the price of iterating and the reason the held-out exists.

### S9 Held-out look
- **Purpose**: one verdict on untouched data.
- **Produce**: a decision entry written before any held-out bar is loaded (frozen grid, look number out of the counted budget, alpha, the development value of every gating layer, reading limits); one run with the design symbols declared; a look-log row.
- **Exit**: PASS or FAIL at the budget's alpha on every gating layer, exact p-values reported.
- **Forbidden**: a look before all falsifiers pass; re-cutting the budget or alpha after seeing development numbers; opening per-asset or per-window held-out results to motivate a change; changing anything after the numbers.

### S10 Record
- **Purpose**: make the result durable and reviewable.
- **Produce**: a decision-log entry with the alternative rejected; the evidence committed; the research-log register row.
- **Exit**: another person can trace every reported number to committed evidence.
- **Forbidden**: recording only passes; writing "does not work" without the power.

---

## Auditing the Mechanism

Ask "are we too strict, or wrong?" with measurements, not opinion.

- **Positive control**: plant an edge of known size and confirm the pipeline detects it at the expected rate.
- **Size check**: on panels that satisfy the null by construction, the rejection rate at the nominal alpha must fall inside its binomial interval.

| Mechanical check | Question |
|---|---|
| Fill convention | Is a position decided at bar t held from t+1, at a price the rule can really get? |
| Intrabar stop / target | When both fall inside one bar's range, which one is assumed to be hit? |
| Cost | Charged per position change, and equally in the benchmark and in every null replicate? |
| Price series | Adjusted or raw? Which vendor does the fetch actually fall back to? |
| Short leg | Scored as a real short in log space (`ln(1 - R)`), not as `-r`? |
| Non-OHLC columns | Do volume and derived columns travel with their bar under the permutation null? |
| Grid pick | Is the grid search redone inside every null replicate? |

| Finding | Owner | Action |
|---|---|---|
| Real defect (wrong arithmetic, look-ahead, a null that does not preserve what it claims) | implementer | Failing test first, fix on a named branch, re-run affected results as pre-declared sensitivity runs |
| Strict but defensible choice (gate, alpha, cost model, objective, canonical price series) | maintainer | Measure the effect and report it; never change it unilaterally |

---

## Anti-patterns

| Symptom | Why it misleads | Do instead |
|---|---|---|
| Rotating to a new family after a failure | Each family gets one shallow test; nothing is learned about any | S7 forensics, then S8 on the same idea until the stopping rule fires |
| Picking the assets where it worked | Selection after the fact always finds winners | Fix the universe by rule at S0; report every asset |
| Hindsight lines in charts | The pattern looks cleaner than what was known at the signal | Draw as known at the signal bar; later extension dashed |
| Trusting in-window mean reversion | A fitted line or band reverts inside its own window by construction | Test out of window and against shuffled returns (S2) |
| Net profit without the benchmark | A long-only rule in a rising universe earns drift | Compare with the same-universe benchmark on the same bars |
| Raw unadjusted prices | Dividends and splits become fake negative bars and move falsifiers | Fix and verify the price series at S0 |
| Letter-of-the-law pass from an anti-conservative null | The null rejects too often, so the pass is not evidence | Size-check the null; require the correctly sized test to agree |
| A 4-name development panel | Starves the trade gate and yields passes that do not replicate | At least 6-8 development names, added by a pre-stated rule |

---

## Working Conventions

- Scratch, evidence and backups live under `<repo>/.work/<topic>/` (git-excluded). Never `/tmp`.
- One research log per topic at `.work/<topic>/RESEARCH_LOG.md`: standing rules, pre-registrations, decisions, append-only test register (date, track, what was measured, outcome-bearing yes/no, result).
- Every delegated worker receives the hard-rules block in [assets/WORKER_BRIEF_TEMPLATE.md](assets/WORKER_BRIEF_TEMPLATE.md): development symbols only, no tracked-file edits, no state-changing git, pre-register before outcomes, artifacts in English.
- Report what was run versus what was inferred.
- Owner-facing pages are written in the owner's language, with every term defined on first use.

---

## Commands

```python
# .work/<topic>/run_dev.py: scratch run through the real panel pipeline (S6)
from pathlib import Path
from scratch_strategy import MyIdeaStrategy  # Strategy subclass kept under .work/<topic>/
from src.scripts.panel_validation import run_panel_validation

run_panel_validation(
    markets=dev_markets,          # aligned log-space OHLCData, development symbols only
    strategy_class=MyIdeaStrategy,
    strategy_name="MyIdea",
    param_grid=FROZEN_GRID,
    output_dir=Path(".work/<topic>/panel_dev"),
    random_state=SEED,            # the panel CLI's seed
)
```

```bash
# Run a scratch script from the repo root so `src` resolves
PYTHONPATH=.:.work/<topic> venv/bin/python .work/<topic>/run_dev.py

# Held-out look (S9) for a strategy that lives in strategies/: design symbols declared and checked disjoint
python src/scripts/strategy_validation_analysis.py --symbols {HELD_OUT} --design-symbols {DEV} \
  --strategy custom --custom-strategy {name} --days {N} --non-interactive
```

## Resources

- **Templates**: [assets/PREREG_TEMPLATE.md](assets/PREREG_TEMPLATE.md), [assets/FORENSICS_CHECKLIST.md](assets/FORENSICS_CHECKLIST.md), [assets/WORKER_BRIEF_TEMPLATE.md](assets/WORKER_BRIEF_TEMPLATE.md)
- **Panel entry points**: `src/scripts/panel_validation.py` (`run_panel_validation`, `PanelLayerConfigs`), `src/scripts/strategy_validation_analysis.py` (`--symbols`, `--design-symbols`)
- **Gate**: `MIN_TRADES_PER_YEAR` and `compute_portfolio_min_trades` in `src/core/optimization.py`; scoring kernel in `src/core/panel_kernel.py`
- **Binding decisions**: `openspec/changes/portfolio-optimization-layers/decision-log.md` (D-004 split, D-010 grid by counts, D-011 honest fail, D-012 look budget and alpha)
- **Lived example**: the research log (local, not tracked)
