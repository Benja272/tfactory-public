# RSI Range: panel redesign for trade frequency

Decision: `openspec/changes/portfolio-optimization-layers/decision-log.md`, D-004.

## Why

Panel validation gates every grid combo on its pooled trade count: the sum of per-asset
trades must reach `compute_portfolio_min_trades` = 10 trades x years of the panel span,
independent of the number of assets (100 over the 10-year window, 60 over the 60% in-sample
prefix). The pre-redesign strategy traded too rarely for that. Its median combo made 0.4-0.5
trades per asset per year, so the median combo pooled 20 trades on four names. The gate is
not changed. The strategy is.

## What changed

1. **Exit at the RSI midline.** A long closes on the first bar after entry where RSI >= 50,
   instead of waiting for the opposite overbought cross (RSI falling back through
   70 + openness). Each trade now covers the reversion leg only, extreme to mean, which is
   what a range strategy trades. The position is then free for the next excursion. The exit
   is never gated by the range filter. The level is fixed at 50, the oscillator's neutral
   point, and is not a grid parameter. A short, when `ALLOW_SHORT` is enabled, mirrors the
   long and closes at RSI <= 50.
2. **Entry and range filter unchanged.** Entry is still an RSI up-cross of the oversold
   threshold 30 - openness. It is taken only when at least `min_frequency` extreme crosses
   happened in the previous `frequency_lookback` bars.
3. **`max_frequency` removed.** The upper band passed 94% of bars in the D-004 probe and was
   inert. Unknown parameters are now rejected.
4. **One state machine.** The single, holding and batch paths share `_range_events` and one
   cached pipeline, so a batch column equals its single-path signal bit for bit.
   `generate_signals_batch` still raises `ParameterCombinationError` on a bad combo.
5. **Grid pruned to the trade-producing region**, chosen by trade frequency only.

Known property: a long that never sees RSI recover to 50 stays open. There is no
time stop. A time stop would only add trades in persistent sell-offs, and the target is met
without it.

## Grid

| parameter | before (320 combos) | after (72 combos) |
|---|---|---|
| rsi_period | 10, 12, 14, 16, 20 | 8, 10, 12, 14 |
| openness | 2, 4, 7, 10 | 1, 3, 5 |
| frequency_lookback | 30, 40, 50, 60 | 40, 60 |
| min_frequency | 2, 4 | 1, 2, 3 |
| max_frequency | 6, 10 | removed |

Defaults: rsi_period 10, openness 3, frequency_lookback 60, min_frequency 2.

## Measurement

- Development set only: XOM, COP, SLB, KMI, daily, 2016-10-03 to 2026-09-30, 2512 aligned
  bars (the panel CLI window for `--days 3650`).
- Pooled counts are `PanelGridEvaluator.evaluate(...).trade_counts`, the count the gate
  uses. Per-asset counts use the same kernel and sum exactly to the pooled count.
- In-sample is `slice_by_index(0, int(0.6 * 2512))` per market, re-run from scratch.
- BEFORE was measured with the code and grid at `ac3cf2b`, loaded into a scratch module. It
  reproduces the D-004 probe's per-asset facts. Probe numbers were not reused.

### Per asset, trades per year across the grid

Full window (9.99 years):

| asset | before median | before p90 | before max | after median | after p90 | after max |
|---|---|---|---|---|---|---|
| XOM | 0.50 | 2.20 | 4.00 | 3.75 | 7.61 | 8.11 |
| COP | 0.40 | 2.40 | 3.70 | 4.60 | 7.61 | 8.21 |
| SLB | 0.50 | 2.31 | 4.40 | 4.35 | 7.70 | 8.81 |
| KMI | 0.50 | 2.31 | 4.30 | 4.15 | 7.70 | 8.11 |

In-sample prefix (5.98 years):

| asset | before median | before p90 | before max | after median | after p90 | after max |
|---|---|---|---|---|---|---|
| XOM | 0.50 | 2.01 | 3.84 | 3.68 | 7.19 | 7.69 |
| COP | 0.33 | 2.17 | 3.18 | 4.60 | 7.19 | 8.02 |
| SLB | 0.59 | 2.01 | 3.68 | 3.84 | 7.52 | 8.53 |
| KMI | 0.50 | 2.01 | 3.68 | 3.93 | 7.67 | 8.02 |

### Pooled across the four names, against the unchanged threshold

| run | combos | threshold | median | best | combos >= 1x | combos >= 2x |
|---|---|---|---|---|---|---|
| before, full | 320 | 100 | 20 (0.20x) | 164 (1.64x) | 28 | 0 |
| before, in-sample | 320 | 60 | 12.5 (0.21x) | 86 (1.43x) | 18 | 0 |
| midline exit on the old grid, full | 160 | 100 | 30 (0.30x) | 236 (2.36x) | 28 | 5 |
| midline exit on the old grid, in-sample | 160 | 60 | 20 (0.33x) | 129 (2.15x) | 24 | 2 |
| **after, full** | 72 | 100 | **169 (1.69x)** | **332 (3.32x)** | 59 | 28 |
| **after, in-sample** | 72 | 60 | **93 (1.55x)** | **193 (3.22x)** | 57 | 24 |

The best combo after the redesign is rsi_period 8, openness 1, lookback 40, min_frequency 1.
The lowest pooled count is 31 (full) and 19 (in-sample), so the grid keeps a real spread
below the gate. The middle rows show that neither change is enough alone. The exit raises
the productive corner, and pruning removes the long-period, wide-openness, min_frequency 4
combos that almost never trade.

D-004 target at N=4: median >= 100 (met, 169), best >= 2x (met, 332), at least 48 combos
(met, 72), in-sample median >= 60 and best >= 120 (met, 93 and 193).

### Extrapolation to the held-out eight

The threshold does not depend on N. Pooled counts scale with N if the held-out names trade at
the development rate. That is an assumption: the held-out names were not looked at.

| N=8, linear scaling | median | best | combos >= 1x | combos >= 2x |
|---|---|---|---|---|
| full (threshold 100) | ~338 (3.4x) | ~664 | ~71 of 72 | ~59 of 72 |
| in-sample (threshold 60) | ~186 (3.1x) | ~386 | ~70 of 72 | ~57 of 72 |

## Forking paths

Every design choice and measurement in this redesign used the four development names only.
The held-out set (CVX, EOG, OXY, DVN, HAL, PSX, VLO, WMB) was never fetched, loaded or
inspected. Grid values were selected by trade frequency and sanity only, never by return or
Sharpe, and never per asset. No validation gate, `MIN_TRADES_PER_YEAR`, or anything under
`src/core/validation/` was changed.

The single-symbol default in `config/strategy_config.json` is still CVX, which is a held-out
name. Any single-symbol run made before the held-out panel run must pass `--symbol` with a
development name.

## Held-out validation run (2026-10-01)

Measurement only. No gate, grid, parameter, config or statistic was changed for this run.
Code: branch `feat/panel-cli-rsi-range-visibility` at a213c36.

Command:

```
venv/bin/python src/scripts/strategy_validation_analysis.py --symbols CVX,EOG,OXY,DVN,HAL,PSX,VLO,WMB --design-symbols XOM,COP,SLB,KMI --strategy custom --custom-strategy cvx_rsi_range --days 3650 --non-interactive
```

Universe (held-out, never used in design): CVX, EOG, OXY, DVN, HAL, PSX, VLO, WMB.
Declared design symbols (D-004): XOM, COP, SLB, KMI. Bars: 2513 aligned daily bars,
2016-10-03 to 2026-10-01, random_state 42. Wall time of the whole run: about 23.7 minutes.
Objective for L1/L2/L3 is total return over all bars, a LOG return. Percentages below are exp(x)-1.

### Layer results

| layer | field | value |
|---|---|---|
| L1 (descriptive) | best params (rsi_period/openness/lookback/min_freq) | 12/5/40/2 |
| | best objective (in-sample, log) | 0.012076 (+1.21%) |
| | best trade count vs threshold | 142 vs 60 (2.37x) |
| | per-asset trades of best combo | CVX 14, EOG 16, OXY 16, DVN 21, HAL 23, PSX 20, VLO 19, WMB 13 |
| | admissible / grid | 70/72 (0.972); gated out 2 |
| L2 | verdict | FAIL |
| | p-value (alpha 0.05, p_min 0.0010) | 0.8861 |
| | valid / attempted replicates | 1000/1000 (invalid fraction 0.00) |
| | degenerate null / scheme | False / TIME_ALIGNED_JOINT |
| L3 (descriptive) | windows admitted / total | 29/29 |
| | windows with positive OOS return | 18/29 |
| | pooled OOS total return (log) | -0.1617 (-14.93%) over 2318 bars |
| | bootstrap status | ran |
| L4 | verdict | FAIL |
| | p-value (alpha 0.05) | 0.3796 |
| | valid / attempted replicates | 1000/1000 (invalid fraction 0.00) |
| | degenerate null / scheme / pooled windows | False / TIME_ALIGNED_JOINT / 29 |
| L5 (diagnostic) | computed / refusal | True / None |
| | cohort width, Politis-White length, p90 holding days | 28, 3, 28.0 |
| Effective sample | pooled OOS bars, block length, n_eff approx | 2318, 3, 773 (n_eff ~ n_bars / block_length) |

### Per-window table (L3)

Params are rsi_period/openness/lookback/min_frequency. Train objective and OOS return are log returns.

| window | admitted | params | train objective | OOS total return | OOS bars | OOS trades |
|---|---|---|---|---|---|---|
| 0 | yes | 14/5/40/1 | +0.0053 | -0.0032 (-0.32%) | 79 | 13 |
| 1 | yes | 14/5/60/1 | +0.0054 | +0.0210 (+2.13%) | 79 | 11 |
| 2 | yes | 14/5/60/1 | +0.0362 | -0.0304 (-2.99%) | 80 | 9 |
| 3 | yes | 12/1/40/1 | +0.0142 | -0.0037 (-0.36%) | 80 | 9 |
| 4 | yes | 14/3/60/2 | +0.0127 | -0.0975 (-9.29%) | 80 | 17 |
| 5 | yes | 10/5/40/2 | +0.0186 | +0.0638 (+6.59%) | 80 | 12 |
| 6 | yes | 12/5/60/1 | +0.0845 | -0.0545 (-5.30%) | 80 | 11 |
| 7 | yes | 10/5/40/2 | +0.0548 | +0.0064 (+0.64%) | 80 | 16 |
| 8 | yes | 10/5/40/2 | +0.0614 | -0.2879 (-25.02%) | 80 | 11 |
| 9 | yes | 12/1/40/3 | -0.1644 | +0.0280 (+2.84%) | 80 | 7 |
| 10 | yes | 10/5/40/3 | -0.0300 | -0.0162 (-1.60%) | 80 | 7 |
| 11 | yes | 10/5/40/3 | -0.0459 | +0.0430 (+4.39%) | 80 | 6 |
| 12 | yes | 12/5/40/2 | +0.0480 | +0.0085 (+0.86%) | 80 | 4 |
| 13 | yes | 12/5/40/2 | +0.0565 | +0.0188 (+1.90%) | 80 | 13 |
| 14 | yes | 12/5/40/2 | +0.0759 | +0.0024 (+0.24%) | 80 | 1 |
| 15 | yes | 12/5/40/2 | +0.0783 | +0.0170 (+1.72%) | 80 | 3 |
| 16 | yes | 12/5/40/2 | +0.0953 | -0.0685 (-6.62%) | 80 | 9 |
| 17 | yes | 12/5/40/2 | +0.0268 | +0.0358 (+3.65%) | 80 | 9 |
| 18 | yes | 12/5/60/2 | +0.0649 | -0.0019 (-0.19%) | 80 | 9 |
| 19 | yes | 12/5/60/2 | +0.0630 | +0.0186 (+1.88%) | 80 | 5 |
| 20 | yes | 12/5/60/2 | +0.0818 | +0.0098 (+0.98%) | 80 | 11 |
| 21 | yes | 12/5/60/2 | +0.0916 | +0.0005 (+0.05%) | 80 | 12 |
| 22 | yes | 12/5/60/2 | +0.0921 | -0.0015 (-0.15%) | 80 | 16 |
| 23 | yes | 12/5/60/2 | +0.0913 | -0.0227 (-2.24%) | 80 | 14 |
| 24 | yes | 12/5/60/2 | +0.0689 | +0.0492 (+5.04%) | 80 | 22 |
| 25 | yes | 12/5/60/2 | +0.1191 | +0.0251 (+2.54%) | 80 | 14 |
| 26 | yes | 12/5/60/2 | +0.1459 | +0.0254 (+2.57%) | 80 | 7 |
| 27 | yes | 12/5/60/2 | +0.1716 | +0.0101 (+1.02%) | 80 | 2 |
| 28 | yes | 12/5/60/2 | +0.1817 | +0.0429 (+4.38%) | 80 | 10 |

### Reading

- **Trade frequency target met.** The best combo pools 142 trades against a
  threshold of 2.37x the gate, and 70 of 72 combos
  are admissible. The redesign fixed the earlier trade-starvation problem on the held-out set.
- **L2 FAIL at p=0.89 with 1000/1000 valid replicates.** Sufficient
  trades, no evidence of in-sample edge. The best combo returned +1.21% in log-converted
  terms over the in-sample window, and about 89% of joint-permuted panels found a combo at least that good.
- **L3 is descriptive.** 18 of 29 windows had a positive OOS return,
  yet the pooled OOS total return is -14.93%. The loss is concentrated in a few
  windows (largest: window 8 at -25.02%, window 4 at -9.29%).
- **L4 FAIL at p=0.38 with 1000/1000 valid replicates.** The pooled OOS
  statistic is not distinguishable from the permutation null. Because the observed value is negative,
  this p-value does not indicate edge in either direction.
- **Overall:** with sufficient trades, there is no evidence of edge on the held-out panel. The
  strategy does not pass validation. No result here supports deployment.
- No selection among runs was made: this is the single held-out run, executed once.

### Report files

- `strategies/cvx_rsi_range/reports/panel/panel_validation_report.html`
- `strategies/cvx_rsi_range/reports/panel/panel_summary.json`

## Look budget on the held-out set (2026-10-04, decision D-012)

The eight held-out symbols stay in use as the validation set for further iterations, under a
budget of **10 design looks**. The run above is look 1 of 10. Every look is judged at
**α = 0.05 / 10 = 0.005** on Layer 2 and on Layer 4. Design choices are made on the development
set (XOM, COP, SLB, KMI) only; the held-out run returns a verdict and its per-window or per-asset
detail must not motivate a design change. With 1000 replicates the smallest attainable p-value is
about 0.001, so α = 0.005 is resolvable; a larger budget needs more replicates first. The look
log lives in `openspec/changes/portfolio-optimization-layers/decision-log.md` (D-012).

| Look | Date | Design | L2 p | L4 p | Verdict at α = 0.005 |
|---|---|---|---|---|---|
| 1 | 2026-10-02 | midline exit, 72-combo grid | 0.886 | 0.380 | FAIL |

## Further design work (2026-10-04 to 2026-10-10)

Designs tried on the energy development sets (dev-A = XOM, COP, SLB, KMI; dev-8 adds OKE, LNG,
FANG, TRGP), each judged by four pre-declared falsifiers (F1 gross return per trade above 0.004,
F2 net positive on both parts of the window, F3 per-asset breadth, F4 dev Layer 2 p below 0.10):

| Design | Dev set | Verdict |
|---|---|---|
| Sloped regression channel (fork A) | dev-A | closed: forward slope +30 bp per z (continuation) against -27 bp needed |
| Trend-gated RSI reversal (fork B) | dev-A | falsified: 4 of 4 falsifiers fail, L2 p 0.4505 |
| Pivot-channel bounce (T1) | dev-A | falsified: F1-F4 fail, L2 p 0.7013 |
| Pivot-channel breakout (T2) | dev-8 | falsified: F3 (4/8) and F4 (L2 p 0.3427) fail |
| Donchian breakout (T3) | dev-A | falsified: F1-F4 fail, L2 p 0.2098 |
| Long-short Donchian and pivot channel (T4-D, T4-P) | dev-8 | closed: F1-F4 fail on exact short scoring |

No further held-out look was spent on the energy set; the look log above is unchanged at look 1
of 10. The decisions are recorded in
`openspec/changes/portfolio-optimization-layers/decision-log.md`, D-015 to D-023.
