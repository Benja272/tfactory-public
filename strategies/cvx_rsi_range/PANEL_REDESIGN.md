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
