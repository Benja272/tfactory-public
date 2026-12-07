---
name: tfactory-strategy-research
description: >
  Research loop that turns a trading idea into a validated or honestly rejected strategy:
  framing, detector fidelity, predictive content, pre-registration, one measurement,
  trade forensics, iteration on the same idea, the closing gate, held-out look, and auditing the validation itself.
  Trigger: When turning a trading idea into a strategy, iterating on a strategy hypothesis,
  diagnosing why a strategy fails, deciding whether to close or retire an idea, or preparing a held-out look.
license: MIT
metadata:
  author: tfactory
  version: "1.2"
  scope:
    - root
    - strategies
  auto_invoke:
    - "Turning a trading idea into a strategy"
    - "Iterating on a strategy hypothesis"
    - "Diagnosing why a strategy fails validation"
    - "Deciding whether to close or retire a strategy idea"
    - "Preparing a held-out look"
---

## When to Use

- Turning a trading idea (the owner's or a published one) into a strategy
- Iterating on a strategy hypothesis after a failed or partial result
- Diagnosing why a strategy fails, down to the individual trades
- Preparing, deciding or recording a held-out look
- Checking whether the validation itself is too strict or wrong

This skill decides what to test, in what order, and how to read it. Siblings:
[tfactory-strategy](../tfactory-strategy/SKILL.md) (how to code the class) and
[tfactory-validation](../tfactory-validation/SKILL.md) (how to run the layers).

---

## Principles

1. **One variant at a time per idea; distinct ideas may run in parallel.** Iterate on the same idea until its stopping rule fires; its variants run in sequence, because each one comes from the forensics of the previous one. A distinct idea (a different edge source, not a variant of the active one) may be researched at the same time, in its own session and track folder. A new family is a new S0, never a reaction to a failure: a track with variant budget left and a verdict other than "dead" (see Closing an Idea) is not abandoned for a new one.
2. **A reason before a test.** Prefer a hypothesis with an economic or microstructure reason over a pattern found by scanning. Every rule, filter and parameter has its reason written before it is measured.
3. **Development explores, held-out confirms.** Held-out symbols are never fetched, plotted or scored during design. The development half exists to iterate: confirmatory strictness (one shot, close on fail) belongs to the held-out look, not to development.
4. **Measure once per variant; ceremony scales with the stakes.** One outcome run per registered variant. Whatever comes to mind afterwards is a lead for the next variant. A development variant needs a short register entry; the full pre-registration is for the first measurement of an idea, the last development run before a held-out look, and the look itself.
5. **Beat the benchmark or it is exposure.** A profit that does not beat exposure-matched buy-and-hold of the same universe on the same bars is market exposure, not skill.
6. **Power before data.** The detectable edge is computed before every measurement (S4). A fail is reported as "not detected at X% detectable edge", never as "no edge".
7. **No per-trade mean alone.** Quote the observed value minus the mean of the same rule on shuffled bars; the rule's geometry earns part of the raw mean on any series.
8. **Entry before exit.** The entry is tested without exits (S2) before any exit is chosen, and a failed rule is not closed until its result is split into what the entry carries and what the exits do (S7). Exits cannot create information the entry lacks; they can only keep or waste it.
9. **A fail is a diagnosis, not a verdict.** An idea closes only when it is "dead" by the closing gate: no entry information, with an interval that excludes a tradeable edge, after its variant budget is spent. "Underpowered" and "fixable" results are iterated, not closed.
10. **Standing rules (the maintainer's).** Never relax `MIN_TRADES_PER_YEAR = 10` or the pooled panel gate; never shrink the grid searched inside the null replicates; never tune a parameter per asset.

---

## The Loop

"Outcome" = any return, P&L, win rate or p-value. Counts, geometry and timing are outcome-free.
The campaign log calls S3 "stage A" (counts only) and S6 "stage B" (outcomes once).

### S0 Frame
- **Purpose**: decide whether the idea deserves a test, and fix where it will be judged.
- **Produce**: the idea in the owner's own words; the economic or microstructure reason; who is on the other side and why a large player has not already removed it; the universe; the benchmark (equal-weight and exposure-matched buy-and-hold of the same universe); window and cost model.
- **Fix up front**: the price series (adjusted or raw, the vendor, and a check of what the fetch path really returns); the development / held-out split by a deterministic rule written before any price is loaded (for a new universe, for example parity of sha256 of the ticker, computed on the raw list before exclusions); the look budget and alpha, validated by the maintainer; survivorship exposure (how many constituents leave the list per year, and which tail of this rule that censors).
- **Stopping rule**, written here and before any number: the variant budget for the idea on development (default 5-8 registered variants), the three-way verdict of the closing gate, and what closes the whole family; what "predictive but not profitable" means (significant, but below the round-trip cost), which is a "fixable" verdict (cheaper execution, lower-cost venue) and not a closure by itself.
- **Universe**: prefer capacity-constrained or neglected universes over the most-watched large caps and majors, and state the cost of going there (spreads, thin data, survivorship and delisting bias). Its size is set by S4, with an enlargement rule stated now.
- **Exit**: the owner confirms the wording; price series, split rule, benchmark, look budget and stopping rule are in the research log.
- **Forbidden**: loading a price before the split rule is written; choosing a universe because an earlier result looked good there; a provisional look budget or alpha; a campaign with no stopping rule.

### S1 Detector fidelity
- **Purpose**: prove the code detects what the owner means, using only what is known at the signal bar. No return is computed.
- **Produce**: the detector; a truncation test (recompute on data cut at each signal bar: zero mismatches, and a deliberately leaky control must be caught); a seeded random snapshot gallery with the pattern drawn as known at the signal bar and any later extension dashed; the share of bars where the filter is on, for real and for shuffled data.
- **Feature definitions**: every feature that counts events (touches, tests, pivots) is causal and non-overlapping: events confirmed strictly before the signal bar, with a minimum separation so one event is not counted twice. Run the truncation test on each feature, and count how many signals qualify only through the current event or through a double count.
- **Exit**: the owner says "this is what I meant"; zero truncation mismatches on the detector and on every feature. A filter that is on for almost all bars, real and shuffled alike, detects nothing: redesign or drop it.
- **Forbidden**: any return, P&L or win rate; hand-picked examples; lines drawn with later bars; choosing between feature definitions after an outcome exists.

### S2 Predictive content (the entry test)
- **Purpose**: test whether the pattern state, and the exact entry the rule will use, say anything about the future, stripped of any exit.
- **Produce**: forward returns at pre-stated horizons conditional on the pattern state, against matched baselines (same asset, same period, pattern absent); the same statistic on shuffled returns, to separate mechanical artefacts from real structure, quoted as observed minus the shuffled mean. Then the same on the exact entry signal (same bar, same price): hedged forward return at the pre-stated horizons (for example 1, 5, 10, 20 bars) and MFE/MAE in ATR over each horizon, against names of the same universe drawn at random on the same entry date and against the shuffled bars. Measure outside the window the pattern was fitted on. This is outcome-bearing: register it.
- **Exit**: content with the sign the reason predicts, distinguishable from both baselines, at the entry the rule will use. No content means the idea stops here or returns to S1 with a new reason: a trading rule cannot create content that is not there. An iteration that changes the entry (S8) repeats this test on the new entry before any exit is touched.
- **Forbidden**: in-window statistics (a fit manufactures reversion inside its own window); scanning horizons until one works; choosing or tuning an exit before the entry has passed this test.

### S3 Trading rule and grid
- **Purpose**: turn the content into entry, exit and a small trainable grid without seeing an outcome.
- **Produce**: the exact entry, exit and position rule; a small grid where every parameter and value has a reason; fixed constants named as fixed; pooled trade counts per combo against the panel gate, on the full window and on the in-sample prefix; the frozen grid.
- **Clustering** (outcome-free, feeds S4): the share of entries that share their entry day with another name, the overlap between holding windows across names, and the mean pairwise correlation of bar returns, raw and after subtracting the equal-weight universe return.
- **Exit**: the grid clears the pooled gate with the margin stated in advance and is frozen on counts only; batch positions equal single-run positions; the truncation test passes on final positions.
- **Forbidden**: returns, equity curves or exit reasons with P&L; relaxing `MIN_TRADES_PER_YEAR` or the gate; a different rule or grid per asset; widening the grid later; reading a cleared gate as sufficient power.

### S4 Power
- **Purpose**: know what a pass and a fail can mean before seeing either. Run it for every iteration, not only the last one.
- **Produce**: the detectable edge per trade at each decision alpha: `(z_alpha + z_beta) * sd_per_trade / sqrt(n_effective)`, with `n_effective = n / DEFF` and `DEFF = 1 + rho * overlap` from the S3 clustering numbers (Layer 2 behaves like this z-test on the in-sample trades; see Calibration Facts). Next to it, the edge the reason predicts, net of the shuffled-bar baseline.
- **Size the universe from this formula**, never from the trade gate. When trades cluster, more correlated names stop helping: register a market-hedged statistic (trade log return minus the equal-weight universe log return over the same bars) with joint time-aligned shuffles (one date permutation applied to every name), which keeps the cross-sectional dependence in the null.
- **Controls**: before trusting a verdict in a new setting (universe, bar frequency, rule class), know what the validator does there on a rule known to have worked and on a placebo: a planted edge through the real pipeline, a documented historical rule, a negative control; and the size of any new null on a known-null panel.
- **Exit**: the detectable edge is recorded next to the predicted edge. If the predicted edge is not detectable, the choice is written down before S5: enlarge by the pre-stated rule, switch to a direct hedged test, or run at low power with the reading "not detected at X%".
- **Forbidden**: relaxing the gate or alpha; assuming independent trades without the clustering numbers; a per-trade sd taken from another universe without labelling it an assumption.

### S5 Pre-registration
- **Purpose**: fix everything that could bend after the numbers.
- **Produce**: a research-log entry from [assets/PREREG_TEMPLATE.md](assets/PREREG_TEMPLATE.md): hypothesis, reason, exact rule, frozen grid, clustering and power, null, the shuffled-bar baseline of every quoted mean, falsifiers, how each number is computed, the decision and family stopping rule, the run plan (progress and resume), and what would count as a deviation.
- **Variants (S8)**: a development variant does not need a new full entry. It needs a five-line register entry written before its run: variant number of N, the S7 diagnosis it answers, the one change, the metric and threshold, and the running comparison count. Everything else inherits from the idea's full pre-registration.
- **Exit**: written and dated before any outcome exists.
- **Forbidden**: any change afterwards. A needed change is a dated amendment written before the affected number is computed.

### S6 Measure once
- **Purpose**: obtain the outcome exactly as registered.
- **Produce**: a `Strategy` subclass under `research/<topic>/`, run through the real panel pipeline without touching `src/` (or the registered direct test); each falsifier judged by the letter; every per-trade mean as observed minus the shuffled-bar mean; the excess over exposure-matched buy-and-hold of the same universe; the p-value of a correctly sized null next to any letter-of-the-law pass; register rows.
- **Long runs**: write a RESUME note first (command, seeds, what is on disk, how to continue); write each replicate's result or a progress counter to disk as it completes, so a suspend or reboot loses nothing and the state is visible.
- **Exit**: every falsifier is PASS or FAIL with its number, recorded whatever it is; a FAIL carries its detectable edge.
- **Forbidden**: a second run with a variation; dropping a name, period or combo, or changing a parameter, after the numbers.

### S7 Forensics
- **Purpose**: learn from the individual trades, whatever the outcome. A failed rule gets its autopsy before any new family is opened.
- **Produce** (see [assets/FORENSICS_CHECKLIST.md](assets/FORENSICS_CHECKLIST.md)): a trade ledger with MAE/MFE and context features; the failure taxonomy (immediate break / went right then came back / slow bleed / stopped then reached the target anyway); entry-timing counterfactuals as diagnostics; the same rule on shuffled bars as the reference for every statistic; intervals from a bootstrap over calendar quarters; feature comparisons with n and a Bonferroni threshold across all of them; seeded random entry snapshots with indicators, shown to the maintainer.
- **Entry versus exit split**: before any verdict closes a rule, split its result: the exit-free entry test of S2 on the trades as taken, the decomposition by exit type, what happens after stops and after targets, and a short list of counterfactual exits fixed before computing them. Classify the rule as "no entry information", "entry information wasted by the exits" or "undetermined at this power", with the detectable difference. This classification feeds the three-way verdict of the closing gate. The autopsy is a precondition for closing, never a post-mortem done after the idea was closed.
- **Chart review with the maintainer**: the snapshot gallery is reviewed with the maintainer; each critique becomes at most one variant with its reason, entry filters before exit changes, and every variant counts toward the comparisons made on this data.
- **Exit**: at most three leads, each with a reason, ranked, each quoted net of the shuffled-bar baseline and built on a causal feature definition (S1).
- **Forbidden**: calling a lead a finding. A post-hoc lead is a hypothesis for a fresh pre-registered test, on data the forensics did not see where possible.

### S8 Iterate
- **Purpose**: improve the same idea.
- **Produce**: one lead taken back to S3 (or S1 if fidelity failed), a new S4, and a new registered iteration with its number.
- **Exit**: all falsifiers pass (go to S9), or the closing gate returns "dead" (go to S10). Each variant is one diagnosis turned into one change; read each development p-value against alpha divided by the number of variants run so far, and state that count. A family is closed only when its last variant has both the S2 entry test and the S7 entry versus exit split, and the gate says "dead".
- **Forbidden**: unregistered iterations; switching family after a failure; moving to another universe after an outcome to rescue an idea (a lead may be registered on fresh data before any outcome exists there). Development p-values lose meaning as iterations accumulate; that is the price of iterating and the reason the held-out exists.

### S9 Held-out look
- **Purpose**: one verdict on untouched data.
- **Produce**: a decision entry written before any held-out bar is loaded (frozen grid, look number out of the counted budget, alpha, the development value of every gating layer, the detectable edge of the held-out panel at that alpha, reading limits); one run with the design symbols declared; a look-log row.
- **Exit**: PASS or FAIL at the budget's alpha on every gating layer, exact p-values reported.
- **Forbidden**: a look before all falsifiers pass; a look while a layer that gates the verdict misses its development threshold (every gating layer has a development falsifier; two looks were spent with development Layer 4 at 0.16 and 0.11, and both failed); a look on a budget the maintainer has not validated; re-cutting the budget or alpha after seeing development numbers; opening per-asset or per-window held-out results to motivate a change; changing anything after the numbers.

### S10 Record
- **Purpose**: make the result durable and reviewable.
- **Produce**: a decision-log entry with the alternative rejected; the evidence committed; the research-log register row; next to any verdict, the excess over exposure-matched buy-and-hold and the validator's known blind spots that apply (Calibration Facts).
- **Exit**: another person can trace every reported number to committed evidence.
- **Forbidden**: recording only passes; writing "does not work" or "no edge" instead of "not detected at X% detectable edge".

---

## Closing an Idea

The gate that decides whether a failed development result closes an idea. Run it before writing "closed" anywhere, including when the maintainer proposes to close.

| Verdict | Criteria | Action |
|---|---|---|
| **Dead** | S2/S7 show no entry information (exit-free entry test indistinguishable from the baseline) and the interval excludes the smallest edge that would pay the cost; or the variant budget is spent with no variant improving the diagnosed failure | Close (S10). Record the detectable edge and the untested leads |
| **Underpowered** | The interval still contains a tradeable edge; power at the observed effect below 50% | Do not close. Raise `n_effective` (more names by the pre-stated rule, shorter holds, hedged statistic) or lower the variance, then re-measure |
| **Fixable** | The entry carries information, but the result is killed by exits, a few tail events, costs or execution | Do not close. Test the remedy that matches the failure before anything else (table below) |

| Failure mode | Remedy to test before closing |
|---|---|
| A few tail events dominate (squeezes, gaps, delistings) while the median trade wins | Bounded loss: hard stop, isolated margin, position cap, option-like hedge; report median and trimmed mean next to the mean |
| Edge positive but below taker cost | Maker execution, lower-cost venue or fee tier, fewer and larger trades; ask the maintainer for his real costs |
| Entry right, exits give it back | Exit decomposition and the pre-stated counterfactual exits (FORENSICS_CHECKLIST section 7) |
| Edge decays by year | Split by regime and by crowding proxy before calling it arbitraged; a decayed edge with a structural reason may live in a less crowded venue or universe |

Rules:

- The variant budget is spent before the gate may return "dead" on a result that is not a clear "no entry information".
- The autopsy (S7) runs before the gate, and lists every candidate variant it implies; a closure with untested candidates must say why each one was not worth a variant.
- When the maintainer proposes closing, show in one short block: the verdict with its numbers, the remaining variant budget, and the untested remedy that matches the failure. Then follow his decision and record it as his.
- Closing on development never spends or forfeits the held-out data: write the successor that would use it.

Ideas closed too early by these rules leave a record in the research log.

| Track | What happened | Correct verdict |
|---|---|---|

## Viability Gate (before any forward or live)

Maintainer's rule (2026-12-07), binding: no forward test, live stage or further variant work on a strategy whose operating configuration cannot beat holding SPY. A significant edge that fails this gate is closed; the "Underpowered" and "Fixable" verdicts above do not override it.

- **Operating configuration, not an ideal one and not the planned test size**: the exact way the strategy would be run at scale, written down before the numbers: size within capacity (the notional at which the book cost per fill still leaves the edge), the collateral layout that will actually be used (margin mode, venues pre-funded, idle capital and reserve counted as capital) and the leverage that will actually be run, net of every cost: fees, book cost, funding, collateral transfers and idle capital. No idealizations: no leverage fitted on the scored path, no free or instant rebalancing, no cost the operation cannot avoid left out. The forward and any live stage test this same configuration.
- **Passive exposure is not edge** (maintainer, 2026-12-07): "no es un edge real si compramos un activo que subió con el tiempo y lo mantenemos en cartera; es una inversión, no trading". The hurdle is judged on the strategy's ACTIVE return: its operating-configuration net return minus the buy-and-hold of the passive exposure it carries, on the same capital and calendar. Name the carrier before the numbers: the asset held while flat for an overlay or rotation (for example the Global in a Bonar/Global rotation); exposure-matched buy-and-hold of the same universe for a directional rule (average exposure times the universe buy-and-hold); none (cash) for a market-neutral or carry book. Whether to hold the carrier is an investment (IPS) decision, never a strategy result; total-return figures are reported next to the active ones, never gating.
- **Hurdle, both required**, on the active series of the operating configuration (development, net):
  1. annualized geometric active return, (1 + ROC_strategy) / (1 + ROC_carrier) - 1 with both ROCs annualized, >= **10%** (a plain difference of the two ROCs would credit the carrier's own compounding to the strategy);
  2. annualized Sharpe of the daily active return (strategy minus carrier, the information ratio) >= the annualized Sharpe of SPY buy-and-hold over the same calendar window, at the same frequency and with the same method.
- The development point estimate on the operating configuration is a ceiling (development is optimistic). If the ceiling fails, close (S10). If it passes, the forward or held-out look must confirm it on the same configuration. A live stage sized below it measures execution only and is never evidence for the hurdle.
- Lived example: BS variant 2 (2026-12-07, `research/bond_spread/VIABILITY_V2.md`) cleared the total-return version (44.5%/yr, Sharpe 1.09 vs SPY 0.77) only because holding the Globales alone made 37.6%/yr in the 2022-2025 rally; the rotation's geometric active return was 5.0%/yr, below 10%: FAIL.
- Record the ceiling, the carrier, the operating configuration and the SPY comparison in the research log before scheduling any forward or live stage. Lines already in forward run this gate on their development result; a fail closes the line and stops its forward jobs.

---

## Auditing the Mechanism

Decide whether the validation is too strict, or wrong, with measurements, not opinion.

- **Positive control**: plant an edge of known size and confirm the pipeline detects it at the expected rate; run a documented rule on the window where it is known to have worked, then score the frozen pick once on the years after.
- **Negative control**: a placebo matched to each positive control (shifted window, delayed positions) must not be validated.
- **Size check**: on panels that satisfy the null by construction, the rejection rate at the nominal alpha must fall inside its binomial interval.
- **Reading**: name the binding constraint of every control that fails (gate, a layer's null, cost), and whether it is a maintainer choice or a defect.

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

## Calibration Facts

Measured on the panel validator in 2026-10 (daily bars, cost 0.40% per round trip). Re-measure in a new setting; use these to sanity-check a power estimate.

| Fact | Value |
|---|---|
| Layer 2 detectable gross edge per trade, 80% power, planted edge through the pipeline | 4 names, about 85-100 in-sample trades: 1.57% / 2.27% / 2.51% at alpha 0.10 / 0.01 / 0.005. 8 names, about 160-190 trades: 1.28% / 2.00% / 2.16%. Lower bounds: the planting is the favourable case |
| Same, ideal z-test on trade returns | 65-91 in-sample trades, sd 6.3-6.8% per trade: 1.5-1.65% at alpha 0.10. Layer 2 loses almost nothing against it; the limit is `n` and the sd |
| Power for a 0.5% edge (already above the cost) | 0.28-0.34 at alpha 0.10, 0.02-0.04 at alpha 0.005 |
| Size of Layer 2 | Nominal on 4 names; mildly above nominal on 8 names (0.11-0.135 at nominal 0.10 for random entries), where returns are serially dependent and the permutation null is not |
| The gate and power | A panel just above the pooled in-sample gate (65 trades against 60) detects only about 1.65% per trade at alpha 0.10 |
| Clustering, 226 small caps | 58-61% of entries share their entry day; mean pairwise correlation of daily returns 0.33; design effect 3.3-6.9, and 1.05-1.12 after the equal-weight hedge (which keeps about 67% of a name's variance) |
| Shuffled baseline | A forensics lead of +0.64% per trade was +0.17% over the same rule on shuffled bars (+0.47%) |
| Non-causal feature | A "3+ touches at the entry" cut: 46% of entries mature only through the current visit, 25% counting one test twice |
| Survivorship | S&P SmallCap 600: about 12% of constituents leave per year by count; today's list censors the left tail of a long-only rule |

Blind spots to state next to any verdict:

- **Slow rules**: low-turnover timing rules are refused by the pooled trade gate (`NOT_VALIDATABLE`) or fail Layer 4 (post-hoc description: its within-window null kept 96% of a 200-day rule's return).
- **No benchmark or net-profit condition**: a rule was validated at alpha 0.005 with a net return below exposure-matched buy-and-hold. Always report that excess.
- **Cost-invariant p-value**: for a fixed-schedule rule every replicate pays the same cost, so the p-value says nothing about profitability after costs.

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
| Sizing the universe from the trade gate | The gate admits panels that detect only edges of 1.3-1.6% per trade | Size from the S4 formula with `n_effective` |
| Counting clustered trades as independent | Shared entry days make `n_effective` a fraction of `n`; adding correlated names adds little | Measure clustering at S3; hedged statistic with joint shuffles |
| A per-trade mean quoted alone | The rule's geometry earns part of it on shuffled bars too | Observed minus the shuffled-bar mean |
| A feature cut that counts the current event | The cut selects on what the entry itself reveals, and double counts | Causal, separated definitions with a truncation test (S1) |
| A look on a provisional budget, or with a gating layer failing on development | The look is spent where a pass was already unlikely | Budget validated at S0; every gating layer has a development falsifier (S9) |
| "No edge" after a low-power fail | The test could not see an edge of tradeable size | "Not detected at X% detectable edge" |
| A development stopping rule that closes after one fail | Treats the exploration half as the confirmation; one specification is tested, not the idea | Variant budget and the three-way closing gate |
| Autopsy run after the idea was closed | The diagnosis can no longer change the decision | S7 and the closing gate before any "closed" |
| Closing a positive-median idea because of its mean | A few tail events are a risk-management problem, not missing information | Test bounded loss and report median and trimmed mean |
| "Predictive but below cost" read as dead | Cost depends on execution, venue and the owner's fee tier | Test maker execution or the owner's real cost first |
| Full pre-registration, power study and blind test for every exploratory variant | Setup cost per track eats the budget for iterating | Five-line variant entry; full ceremony for the first run, the last development run and the held-out look |
| Abandoning a track with budget left for a new one | Many shallow tests, none deep enough to find what is wrong | Spend the idea's variant budget first; a distinct idea may run in parallel in its own session, never as a replacement |
| Running several variants of the same idea at once | Variants stop being diagnosis-driven, and the multiple-testing count loses its order | One variant per idea at a time, each from the previous one's forensics |

---

## Working Conventions

- A track's code, pre-registrations, logs and evidence live under `research/<topic>/` and are committed (maintainer, 2026-12-02): every reported number traces to versioned code. Logic another track can reuse (data loaders, instrument math, calendars) goes to `src/` with unit tests, never duplicated per track. `.work/` (git-excluded) holds only throwaway probes and backups. Never `/tmp`.
- One research log per topic at `research/<topic>/RESEARCH_LOG.md`: standing rules, pre-registrations, decisions, append-only test register (date, track, what was measured, outcome-bearing yes/no, result). The older shared the research log is untracked history; its tracks move to `research/` when they are next worked on.
- Raw data a result depends on is snapshotted under `data/<domain>/` with a README (source, fetch date, units); data that cannot be re-fetched and is too large for git (recorded quotes) lives in a durable, backed-up folder named in the track's docs.
- Every delegated worker receives the hard-rules block in [assets/WORKER_BRIEF_TEMPLATE.md](assets/WORKER_BRIEF_TEMPLATE.md): development symbols only, edits only in the stated surface, no state-changing git, pre-register before outcomes, artifacts in English.
- Report what was run versus what was inferred.
- Long runs report progress and are resumable: per-replicate results or a counter on disk (a bare `pool.map` prints nothing until the end; use `imap_unordered` and append each result), and a `RESUME.md` written before the run starts.
- A wait loop must not `pgrep -f` a pattern that appears in its own command line; wait on the PID or on an output file.
- Owner-facing pages are written in the owner's language, with every term defined on first use.

---

## Commands

```python
# research/<topic>/run_dev.py: development run through the real panel pipeline (S6)
from pathlib import Path
from research.<topic>.strategy import MyIdeaStrategy  # Strategy subclass kept under research/<topic>/
from src.scripts.panel_validation import run_panel_validation

run_panel_validation(
    markets=dev_markets,          # aligned log-space OHLCData, development symbols only
    strategy_class=MyIdeaStrategy,
    strategy_name="MyIdea",
    param_grid=FROZEN_GRID,
    output_dir=Path("research/<topic>/panel_dev"),
    random_state=SEED,            # the panel CLI's seed
)
```

```bash
# Run a research module from the repo root so `src` and `research` resolve
venv/bin/python -m research.<topic>.run_dev

# Held-out look (S9) for a strategy that lives in strategies/: design symbols declared and checked disjoint
python src/scripts/strategy_validation_analysis.py --symbols {HELD_OUT} --design-symbols {DEV} \
  --strategy custom --custom-strategy {name} --days {N} --non-interactive
```

## Resources

- **Templates**: [assets/PREREG_TEMPLATE.md](assets/PREREG_TEMPLATE.md), [assets/FORENSICS_CHECKLIST.md](assets/FORENSICS_CHECKLIST.md), [assets/WORKER_BRIEF_TEMPLATE.md](assets/WORKER_BRIEF_TEMPLATE.md)
- **Panel entry points**: `src/scripts/panel_validation.py` (`run_panel_validation`, `PanelLayerConfigs`), `src/scripts/strategy_validation_analysis.py` (`--symbols`, `--design-symbols`)
- **Gate**: `MIN_TRADES_PER_YEAR` and `compute_portfolio_min_trades` in `src/core/optimization.py`; scoring kernel in `src/core/panel_kernel.py`
- **Binding decisions**: `openspec/changes/portfolio-optimization-layers/decision-log.md` (D-004 split, D-010 grid by counts, D-011 honest fail, D-012 look budget and alpha)
- **Lived example**: `research/bond_spread/` (committed track: pre-registration, variants, sensitivity rerun, forensics); the research log (older, local, not tracked); calibration evidence in `validation_audit/`, `historical_controls/`, `forensics_t1/` and `mature_channels/` next to it
