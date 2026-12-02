# PREREG_{TRACK}: {idea in one line} (iteration {n}, written {YYYY-MM-DD}, before any outcome was computed)

Fill every section. Write "none" instead of deleting a section. Copy the header line and the
falsifiers into the research log; keep this file next to the scripts under `research/<topic>/`.

## 0. State of knowledge when this was written

- Computed so far (outcome-free only): {geometry, counts, timing; files and logs}
- Outcomes already known and why (earlier iterations, shared columns): {none | list with numbers}
- Iteration number on this idea, and the stopping rule written at S0: {variant n of budget N; closing-gate verdict criteria (dead / underpowered / fixable); rule for the family}

## 1. Hypothesis and reason

- Idea, in the owner's words: {...}
- Economic or microstructure reason: {...}
- Who is on the other side, and why it has not been removed: {...}
- Honest prior and the most likely point of failure: {...}

## 2. Data

| Item | Value |
|---|---|
| Development symbols | {list} |
| Held-out symbols (never loaded here) | {list} |
| Split rule, and when it was fixed | {rule; date} |
| Bars, window, in-sample prefix | {timeframe; first and last date; prefix length} |
| Price series and vendor | {adjusted or raw; vendor; how the fetch path was verified to return it} |
| Survivorship exposure | {share of the list that leaves per year; which tail of this rule it censors; what the null does and does not protect} |
| Look budget and alpha | {looks left of N; alpha; validated by the maintainer on {date}} |
| Loader | {script or function; same path the panel CLI uses} |
| Cost and fill convention | {cost per position change; fill bar and price} |
| Benchmark | {same universe, same bars, same cost} |

## 3. Rule

- Detector: {exact definition; fixed constants named as fixed}
- Feature definitions: {each event-counting feature: confirmed strictly before which bar; minimum separation between counted events; truncation mismatches}
- Entry: {...}
- Exit: {...}
- Position: {long-only or long-short; one position at a time; signal on the exit bar}
- Code: {`research/<topic>/<file>.py:<Class>`}

## 4. Frozen grid (counts only)

| Parameter | Values | Reason |
|---|---|---|
| {name} | {values} | {why this parameter, why these values} |

Pooled trade counts against the gate (source: `MIN_TRADES_PER_YEAR`, `compute_portfolio_min_trades`):

| Combo | Per-asset counts | Full | x gate | In-sample | x gate |
|---|---|---|---|---|---|
| {combo} | {...} | {...} | {...} | {...} | {...} |

- Dropped on counts: {combos and why}
- Checks: batch == single positions {mismatches}; truncation test {cuts, comparisons, mismatches}; leaky control caught {yes/no}
- Entries on shuffled bars: {mean +- sd over B shuffles; real / shuffled ratio}

Clustering (outcome-free; bar returns and entry dates only):

| Quantity | Value |
|---|---|
| Entries sharing their entry day with another name | {share} |
| Overlap between holding windows across names (`overlap`) | {trades on other names overlapping a trade, weighted by the overlap} |
| Mean pairwise correlation of bar returns (`rho`), raw / after subtracting the equal-weight universe return | {raw; hedged} |
| Design effect `DEFF = 1 + rho * overlap`, raw / hedged | {raw; hedged} |

## 5. Power

Detectable edge per trade = `(z_alpha + z_beta) * sd_per_trade / sqrt(n / DEFF)`, one-sided, 80% power (`z_beta` = 0.84).

| Statistic | n | sd per trade (measured or assumed, source) | DEFF | n_effective | Detectable at each decision alpha | Power if the true edge equals the cost |
|---|---|---|---|---|---|---|
| {raw or hedged} | {...} | {...} | {...} | {...} | {...} | {...} |

- Edge the reason predicts, net of the shuffled-bar baseline: {value, source}
- Controls in this setting: {planted edge through the real pipeline: detection rate | documented rule and placebo: verdicts | not run, why}
- If the predicted edge is not detectable: {universe enlarged by which pre-stated rule | direct hedged test instead of the full pipeline | run at low power}
- What a FAIL will mean, written now: {"not detected at X% detectable edge"}

## 6. Null

- Null hypothesis and the permutation or resampling scheme: {...}
- Joint or per-name: {one date permutation applied to every name when names are correlated | per-name, why that is enough}
- Grid searched inside each replicate: {the full frozen grid of section 4}
- What the null preserves and what it destroys: {...}
- What the real series has and the null lacks (volatility clustering, serial dependence), and the reading limit that follows: {...}
- Replicates and seed: {B; seed}
- Size on a known-null panel: {rejection rate at nominal alpha | existing calibration reference}

## 7. Falsifiers (judged by the letter, in order)

| Id | Statement | Threshold | Judged at |
|---|---|---|---|
| F0 | Trade frequency | {gate multiple} | {combo} |
| F1 | {e.g. mean gross log return per trade exceeds the round-trip cost} | {value} | {combo} |
| F2 | {e.g. net positive on both sub-periods at the selected combo} | {...} | {...} |
| F3 | {e.g. net positive on at least k of N assets} | {...} | {...} |
| F4 | {e.g. development panel permutation p-value} | {...} | {...} |

- Every layer that gates the held-out verdict has a development falsifier with its threshold in this table.
- Baseline of every per-trade mean: {observed minus the mean of the same rule on B shuffled panels | market-hedged: trade log return minus the equal-weight universe log return over the same bars}. No mean is quoted alone.

## 8. How each number is computed

One line per falsifier and diagnostic: the repo function, the bars, the combo, the tie rule.

## 9. Diagnostics (description only, never gates)

{excess over exposure-matched buy-and-hold of the same universe, time in market, concentration in the best trades, by-year, leg split, static tilt}

## 10. Decision and stopping rule

- PASS means: {all falsifiers pass, the correctly sized null agrees, and the benchmark is beaten}
- "Predictive but not profitable" means: {significant at the decision alpha with a mean at or below the round-trip cost}; it is recorded as such and does not go forward.
- A letter-of-the-law pass that is not accepted as evidence when: {conditions}
- What a PASS allows: {a held-out look decision, by whom}
- What a FAIL means, with the detectable edge from section 5: {...}
- What closes the idea, and what closes the family: {only a "dead" verdict from the closing gate in SKILL.md (no entry information with an interval excluding a tradeable edge, or the variant budget spent); an underpowered or fixable result goes to the next variant}
- No second run, no dropping of names or periods, no parameter change after the numbers.

## 11. Run plan

- Command, processes and expected duration: {...}
- Progress and partial results on disk: {file appended per replicate, or counter; how to read it while the run is alive}
- RESUME note, written before the run starts: {path; command, seeds, what is on disk, how to continue}
- Why a resumed run equals an uninterrupted one: {seeds derived statelessly per replicate; completed replicates are skipped, not redrawn}

## 12. Deviations

- Counts as a deviation: {any change to rule, feature definition, grid, data, cost, statistic, benchmark, null, seeds, falsifier, decision rule; a second outcome run}
- Handling: dated amendment below, written before the affected number is computed; otherwise the run is void.

---

# Amendments (append only)

## Amendment {k} ({YYYY-MM-DD}, written before {which number} was computed)

- Basis: {decision and who took it}
- What changes, and what stays identical: {...}
- What is already known and therefore not news in this run: {...}
