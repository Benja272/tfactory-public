# Visualization Report Fixes

**Created:** 2026-01-17
**Updated:** 2026-01-17
**Status:** Partially Resolved
**Priority:** High

## Resolution Summary

Tickets 002, 003, 005 were resolved by fixing the misunderstanding of data types:
- `trade_returns` and `cumulative_returns` are **LOG RETURNS**
- Code was incorrectly treating them as simple returns or equity values
- Fixed by properly converting: `exp(log_return) - 1` for display

Ticket 007 (remove `to_series()`) was also completed.

---

## TICKET-001: CSS Path Broken in Generated Reports

### Problem
Strategy reports render without styling (plain HTML, no cards, colors, or layout). The Phase 1 optimization report displays correctly because it embeds CSS inline.

### Root Cause
The `base.html` template has a hardcoded relative CSS path:
```html
<link rel="stylesheet" href="../../src/visualization/static/css/trading.css">
```

Reports generated in `strategies/cvx_rsi_range/reports/` need 3 levels up (`../../../`) to reach root, not 2.

### Files to Look At
- [src/visualization/templates/base.html:12](src/visualization/templates/base.html#L12) - CSS link definition
- [src/visualization/generators/base_generator.py](src/visualization/generators/base_generator.py) - Template rendering logic

### Approach Options
1. **Embed CSS inline** in base.html (like phase1 template does) - removes external dependency
2. **Make path dynamic** - pass output_path to template and calculate relative path
3. **Use absolute path** - embed full filesystem path (less portable)
4. **Copy CSS to report directory** - during report generation

---

## TICKET-002: NaN Values in Total Return and Annual Return

### Problem
Strategy report shows `nan%` for Total Return and Annual Return in Performance Summary, while the equity chart correctly shows "Total Return: 21.51%".

### Root Cause
Inconsistent data sources:
- **Chart** calculates return from cumulative returns series
- **Metrics summary** uses `backtest_result.total_return` property which may be None/NaN

### Files to Look At
- [src/visualization/generators/strategy_generator.py:116-168](src/visualization/generators/strategy_generator.py#L116-L168) - `_extract_strategy_metrics()` method
- [src/core/result_types/backtest_results.py](src/core/result_types/backtest_results.py) - `BacktestResult.total_return` property definition
- [src/visualization/core/chart_factory.py](src/visualization/core/chart_factory.py) - How equity chart calculates return for subtitle

### Approach
1. Trace where `backtest_result.total_return` gets its value
2. Ensure same calculation method is used in both chart and metrics
3. Add NaN guards before displaying values

---

## TICKET-003: Suspicious Max Drawdown Value (86.76%)

### Problem
Max drawdown shows 86.76% which is inconsistent with a strategy showing 21.51% positive total return. A near-90% drawdown typically indicates catastrophic losses.

### Root Cause
In `_extract_strategy_metrics()`, drawdown is calculated from:
```python
returns_series = backtest_result.to_series()
daily_returns = returns_series.pct_change().dropna()
# ...
cumulative = returns_series
rolling_max = cumulative.expanding().max()
drawdown = (cumulative - rolling_max) / rolling_max
```

The issue: `returns_series` is already cumulative returns (percentages), then `pct_change()` is applied creating "returns of returns", and drawdown calculation uses the original cumulative series incorrectly.

### Files to Look At
- [src/visualization/generators/strategy_generator.py:146-149](src/visualization/generators/strategy_generator.py#L146-L149) - Drawdown calculation
- [src/core/result_types/backtest_results.py](src/core/result_types/backtest_results.py) - `to_series()` method - what does it return?

### Approach
1. Clarify what `to_series()` returns (cumulative returns? equity curve?)
2. Ensure drawdown formula matches the data type
3. Compare with drawdown calculation in `_create_drawdown_chart()` for consistency

---

## TICKET-004: Navigation Links Point to Non-Existent Files

### Problem
The navigation menu in all reports links to hardcoded filenames that may not exist:
- `index.html`
- `strategy_report.html`
- `regime_analysis.html`
- `validation_dashboard.html`

### Root Cause
`base.html` has static navigation links, not aware of actual generated reports.

### Files to Look At
- [src/visualization/templates/base.html:28-34](src/visualization/templates/base.html#L28-L34) - Navigation block

### Approach Options
1. Make navigation dynamic based on available reports
2. Generate an index.html with links to actual reports
3. Remove navigation or make it configurable per report

---

## TICKET-005: Sharpe Ratio Value Seems Unrealistic (8.350)

### Problem
Sharpe ratio of 8.350 is extremely high (world-class hedge funds achieve 2-3). This suggests calculation error.

### Root Cause
In `_extract_strategy_metrics()`:
```python
daily_returns = returns_series.pct_change().dropna()
sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252)
```

If `returns_series` is cumulative returns, `pct_change()` gives daily changes of cumulative values, not actual daily returns. This distorts the Sharpe calculation.

### Files to Look At
- [src/visualization/generators/strategy_generator.py:140-143](src/visualization/generators/strategy_generator.py#L140-L143) - Sharpe calculation
- [src/core/metrics.py](src/core/metrics.py) - How Sharpe is calculated elsewhere in codebase

### Approach
1. Verify what data type `to_series()` returns
2. Use proper daily returns (not pct_change of cumulative)
3. Consider using metrics already calculated in backtest/LSM modules

---

## Summary

| Ticket | Issue | Severity | Status |
|--------|-------|----------|--------|
| TICKET-001 | CSS path broken | High (visual) | **Open** |
| TICKET-002 | NaN in returns | High (data) | **Resolved** |
| TICKET-003 | Wrong max drawdown | High (data) | **Resolved** |
| TICKET-004 | Broken nav links | Low (UX) | **Open** |
| TICKET-005 | Unrealistic Sharpe | Medium (data) | **Resolved** |

### Common Theme
Tickets 002, 003, 005 shared a root cause: **confusion about what `backtest_result.to_series()` returns** and applying wrong transformations to it.

### Resolution (2026-01-17)
Fixed in:
- `src/visualization/generators/strategy_generator.py` - All methods now use `trade_returns` (log returns) directly with proper conversion
- `src/visualization/generators/comparison_generator.py` - Same fix applied
- `src/scripts/strategy_validation_analysis.py` - Removed misleading `to_series()` method

Key insight: **Returns are LOG RETURNS**. To display:
- Total return: `exp(sum(log_returns)) - 1`
- Cumulative returns: `exp(cumsum(log_returns)) - 1`
- Max drawdown: Calculate in log space, then convert: `1 - exp(-max_log_drawdown)`
