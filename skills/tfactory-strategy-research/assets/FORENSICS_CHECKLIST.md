# Forensics checklist (S7)

Run after every S6 measurement, pass or fail. Development trades only. Fix the parameters marked
"pre-state" before building the ledger. Output is at most three ranked leads, never a finding.

## 1. Trade ledger (one row per trade; CSV plus Parquet under `.work/<topic>/forensics/`)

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

## 4. Winners versus losers

- [ ] Compare each context feature between winners and losers: medians, n per group, effect size
- [ ] State the number of features compared and that no multiple-comparison correction makes these confirmatory
- [ ] Discard differences driven by fewer trades than the pre-stated minimum per group
- [ ] Check that a difference holds on at least two sub-periods and on most assets before listing it as a lead

## 5. Snapshots for the owner

| Item | Spec |
|---|---|
| Selection | Seeded random draw (record the seed), equal numbers of winners and losers, at least one per failure class; no hand-picking |
| Window | Enough bars before the signal to see the pattern form, enough after the exit to see what happened next |
| Pattern | Drawn as known at the signal bar; any later extension dashed |
| Marks | Signal bar, entry, exit with reason, stop and target levels, MAE and MFE points |
| Panels | Price with the pattern; the indicators the rule or the leads use; volume |
| Caption | Asset, dates, combo, gross and net log return (and percent), failure class |

## 6. Leads (the only output that feeds S8)

At most three, ranked. Each lead:

| Field | Content |
|---|---|
| Statement | What to change, in one sentence |
| Reason | The economic or microstructure reason, independent of this sample |
| Evidence | Ledger numbers with n, and which section produced them |
| Risk | How this could be an artefact of looking at these trades |
| Next step | The stage it returns to (S3, or S1 if fidelity failed) and the falsifier that would refute it |

- [ ] No lead is implemented or measured before its own pre-registration
- [ ] Leads not taken are listed as untested notes in the research log
