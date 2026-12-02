# Forensics checklist (S7)

Run after every S6 measurement, pass or fail, and before any new family is opened. Development
trades only. Fix the parameters marked "pre-state" before building the ledger. Output is at most
three ranked leads, never a finding.

## 1. Trade ledger (one row per trade; CSV plus Parquet under `research/<topic>/forensics/`)

Accounting must match the panel kernel: same fill bar, same cost, log returns. Convert to
percent only in `*_pct` display columns (`exp(x) - 1`).

| Group | Columns |
|---|---|
| Identity | asset, combo, signal date, entry date and price, exit date and price, exit reason, bars held |
| Result | gross log return, net log return, winner flag |
| Excursions | MAE and MFE (in ATR and in percent), bars to MAE, bars to MFE, MFE as a fraction of the target distance |
| Pattern at entry | pattern geometry (width, slope, age, touches), distance to stop and to target in ATR, position inside the pattern |
| Market at entry | ATR percent, realised-volatility percentile, relative volume, trend state, an oscillator reading, universe or sector return over short and medium lookbacks |
| After exit (hindsight, label it) | whether the target was reached within the pre-stated window after a stop, bars until it was |
| Taxonomy | failure class (section 2) |

- [ ] Every "at entry" column uses only bars up to the entry bar
- [ ] Every event-counting feature (touches, tests, pivots) counts only events confirmed strictly before the signal bar, with a minimum separation so one event is not counted twice
- [ ] Truncation test on each feature column: recompute on data cut at the signal bar, zero mismatches, leaky control caught
- [ ] Hindsight columns are prefixed or documented as hindsight and never used as filters
- [ ] Ledger totals reconcile with the S6 numbers (trade count, summed net log return)

## 2. Failure taxonomy (losers only; classes are exclusive, checked in this order)

Pre-state: `IMMEDIATE` (bars), `AFTER_STOP` (bars), the MFE threshold for "went right".

| Class | Definition | What it suggests |
|---|---|---|
| Stopped, then reached the target anyway | Stop hit, target level reached within `AFTER_STOP` bars | Stop too tight or badly placed; direction was right |
| Immediate break | Stop hit within `IMMEDIATE` bars of entry, negligible MFE | Entry is not a signal, or enters before confirmation |
| Went right, then came back | MFE above the threshold, exit at a loss | Exit or target is wrong; entry may be fine |
| Slow bleed | None of the above: time exit or late stop with small excursions | No content in the pattern state at this horizon |

- [ ] Report counts and summed net log return per class, with n
- [ ] Report the same table per asset only as description

## 3. Entry-timing counterfactuals (diagnostics, not candidate rules)

- [ ] Entry shifted by -1, +1, +2, +3 bars with the exit rule unchanged: mean gross per trade and count
- [ ] Entry at the bar of MAE (best case, hindsight): upper bound on what timing could add
- [ ] Random entry inside the same pattern state: what the state alone earns

## 4. Shuffled-bar reference and intervals

Pre-state: the number of shuffles `B` and the seed.

- [ ] Re-run the same rule on `B` whole-bar shuffles of every name (one date permutation for all names when they are correlated)
- [ ] Report each headline statistic as real, shuffled mean +- sd, and the percentile of the real value: trade count, mean gross, win rate, hit rate of the target, share of immediate stops
- [ ] Quote every per-trade mean and rate as observed minus the shuffled mean; a raw value is never quoted alone
- [ ] Intervals: percentile intervals from a bootstrap over the calendar quarters of the entry date, all assets jointly; not an i.i.d. standard error
- [ ] State how many statistics were compared with the shuffles and how many extreme percentiles chance alone would give

## 5. Winners versus losers and feature cuts

- [ ] Compare each context feature between winners and losers: medians, n per group, effect size
- [ ] Keep a running count of every comparison made on this ledger, earlier sessions included; Bonferroni threshold = 0.05 / that count; report which differences survive it
- [ ] For each feature cut, report the effect on shuffled bars for the same cut next to the real one, with n
- [ ] For each feature cut, report the share of entries that qualify only through the current event or through a double count; if it is not zero, the definition is not causal: fix it at S1 before the cut becomes a lead
- [ ] Discard differences driven by fewer trades than the pre-stated minimum per group
- [ ] Check that a difference holds on at least two sub-periods and on most assets before listing it as a lead

## 6. Snapshots for the owner

| Item | Spec |
|---|---|
| Selection | Seeded random draw (record the seed), equal numbers of winners and losers, at least one per failure class; no hand-picking |
| Window | Enough bars before the signal to see the pattern form, enough after the exit to see what happened next |
| Pattern | Drawn as known at the signal bar; any later extension dashed |
| Marks | Signal bar, entry, exit with reason, stop and target levels, MAE and MFE points |
| Panels | Price with the pattern; the indicators the rule or the leads use; volume |
| Caption | Asset, dates, combo, gross and net log return (and percent), failure class |

- [ ] The gallery is shown to the maintainer before a lead is ranked or a new family is proposed

## 7. Entry versus exit split (required before a rule is closed)

Pre-state: horizons, the baseline draw count, the seed, and the list of counterfactual exits.

- [ ] Exit-free entry test on the trades as taken: hedged forward return at each horizon minus names drawn at random on the same entry date; MFE/MAE ratio against the same baseline
- [ ] By exit type: count, mean hedged return, bars held, share of the total gain or loss
- [ ] After a stop: hedged return over the next 5, 10, 20 bars and the share that reach the target level anyway, against the same-day baseline
- [ ] After a target: hedged return over the next 5, 10, 20 bars (money left on the table)
- [ ] Capture: winners' realised return over MFE; losers that reached at least half the distance to the target before losing, and their share of the loss
- [ ] Counterfactual exits on the same entries, from the pre-stated list only (fixed holding periods, stop only, target only, wider stops, trailing stop): mean hedged gross, interval, net at the standard cost, against the baseline run through the same exit
- [ ] Classification with its numbers: no entry information / entry information wasted by the exits / undetermined at this power (state the detectable difference)
- [ ] Tail check: median and trimmed mean per trade next to the mean, and the share of the total loss from the worst 5% of trades; a positive median with a negative mean points to a bounded-loss variant
- [ ] Map the classification to the closing-gate verdict (dead / underpowered / fixable) and name the matching remedy
- [ ] Count these comparisons into the running Bonferroni count of section 5

## 8. Leads (the only output that feeds S8)

At most three, ranked. Each lead:

| Field | Content |
|---|---|
| Statement | What to change, in one sentence |
| Reason | The economic or microstructure reason, independent of this sample |
| Evidence | Ledger numbers with n, net of the shuffled-bar baseline, and which section produced them |
| Risk | How this could be an artefact of looking at these trades; how many comparisons preceded it |
| Next step | The stage it returns to (S3, or S1 if fidelity failed), the falsifier that would refute it, the edge the confirming test can detect (S4), and the data it runs on (not the trades that produced the lead, where possible) |

- [ ] No lead is implemented or measured before its own pre-registration
- [ ] Leads not taken are listed as untested notes in the research log
