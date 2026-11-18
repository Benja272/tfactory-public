# Trend RSI Reversal

Long-only pullback strategy: buy a short RSI dip while the market is in an uptrend, sell when
RSI recovers to its midline.

## Rule

- **RSI(p)**: the simple-mean RSI shared with RSI Range (`rolling_mean_rsi`, imported from
  `strategies/cvx_rsi_range/strategy/rsi_range_strategy.py`, not copied).
- **Entry** (while flat, bar t): Close_t > SMA200_t and RSI(p) crosses up through L,
  that is RSI_{t-1} < L <= RSI_t. SMA200 is the simple mean of the last 200 closes including
  bar t; there is no entry while it is NaN (the first 199 bars).
- **Exit**: the first later bar with RSI(p) >= 50. With this RSI that is Close_t >= Close_{t-p}
  (a window with no price change has a NaN RSI and does not exit). The exit is not gated by the
  trend filter. No entry is evaluated on the exit bar.
- No range filter, no time stop. The SMA length (200) and the exit level (50) are fixed, not
  parameters. Unknown parameters are rejected.

## Grid and defaults

| parameter | grid | default |
|---|---|---|
| rsi_period | 2, 3, 4, 5 | 3 |
| oversold_level | 10, 15, 20, 25 | 15 |

16 combos. The defaults are a mid-grid combo; panel runs select from the grid, not the default.

## Data discipline

The single-symbol default in `config/strategy_config.json` is XOM, a development name. Design
and development measurements use only the development set XOM, COP, SLB, KMI (decision D-004).
The held-out set (CVX, EOG, OXY, DVN, HAL, PSX, VLO, WMB) is for verdict runs under the D-012
look budget only.

## Commands

```bash
# Development-set panel run (L1-L5)
python src/scripts/strategy_validation_analysis.py --symbols XOM,COP,SLB,KMI --strategy custom \
    --custom-strategy trend_rsi_reversal --days 3650 --non-interactive
```
