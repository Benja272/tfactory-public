# PREREG_{TRACK}: {idea in one line} (iteration {n}, written {YYYY-MM-DD}, before any outcome was computed)

Fill every section. Write "none" instead of deleting a section. Copy the header line and the
falsifiers into the research log; keep this file next to the scripts under `.work/<topic>/`.

## 0. State of knowledge when this was written

- Computed so far (outcome-free only): {geometry, counts, timing; files and logs}
- Outcomes already known and why (earlier iterations, shared columns): {none | list with numbers}
- Iteration number on this idea, and the stopping rule written at S0: {n of N; rule}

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
| Price series and vendor | {adjusted or raw; vendor; how it was verified} |
| Loader | {script or function; same path the panel CLI uses} |
| Cost and fill convention | {cost per position change; fill bar and price} |
| Benchmark | {same universe, same bars, same cost} |

## 3. Rule

- Detector: {exact definition; fixed constants named as fixed}
- Entry: {...}
- Exit: {...}
- Position: {long-only or long-short; one position at a time; signal on the exit bar}
- Code: {`.work/<topic>/<file>.py:<Class>`}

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

## 5. Power

- Smallest detectable effect at the decision alphas: {value, method}
- Effect size the reason predicts: {value, source}
- Planted-edge positive control through the real pipeline: {detection rate | not run, why}
- If under-powered: {universe enlarged by which pre-stated rule | low power recorded}

## 6. Null

- Null hypothesis and the permutation or resampling scheme: {...}
- What the null preserves and what it destroys: {...}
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

Every layer that gates the held-out verdict has a development value reported here, gate or not.

## 8. How each number is computed

One line per falsifier and diagnostic: the repo function, the bars, the combo, the tie rule.

## 9. Diagnostics (description only, never gates)

{benchmark comparison, time in market, concentration in the best trades, by-year, leg split, static tilt}

## 10. Reading rule

- PASS means: {all falsifiers pass AND the correctly sized null agrees AND the benchmark is beaten}
- A letter-of-the-law pass that is not accepted as evidence when: {conditions}
- What a PASS allows: {a held-out look decision, by whom}
- What a FAIL means, with the power from section 5: {...}

## 11. Deviations

- Counts as a deviation: {any change to rule, grid, data, cost, null, falsifier, reading rule}
- Handling: dated amendment below, written BEFORE the affected number is computed; otherwise the run is void.

---

# Amendments (append only)

## Amendment {k} ({YYYY-MM-DD}, written before {which number} was computed)

- Basis: {decision and who took it}
- What changes, and what stays identical: {...}
- What is already known and therefore not news in this run: {...}
