---
name: tfactory-log-returns
description: >
  Log return conversion formulas, OHLCData method examples, and display patterns for tfactory.
  Trigger: When working with returns data, equity curves, performance metrics, or display conversions.
license: MIT
metadata:
  author: tfactory
  version: "1.0"
  scope:
    - root
  auto_invoke:
    - "Working with returns data, equity curves, or performance metrics"
---

## When to Use

- Converting log returns to simple returns for display or reporting
- Building equity curves from backtest results
- Calculating max drawdown from cumulative log returns
- Working with `BacktestResult.total_return` (which is a log return)
- Creating charts that show percentage returns to users

---

## Conversion Formulas

### Single Return

```python
import numpy as np

simple_return = np.exp(log_return) - 1
# Example: log_return = 0.0953 -> simple_return = 0.10 (10%)
```

### Total Return from Series

```python
total_log = np.sum(log_returns)
total_simple = np.exp(total_log) - 1
```

### Cumulative Returns (Equity Curve)

```python
cumulative_log = np.cumsum(log_returns)
cumulative_simple = np.exp(cumulative_log) - 1
# Plot: cumulative_simple * 100 for percentage
```

### Max Drawdown

```python
running_max_log = np.maximum.accumulate(cumulative_log)
drawdown_log = running_max_log - cumulative_log
max_drawdown_log = np.max(drawdown_log)
max_drawdown_simple = 1 - np.exp(-max_drawdown_log)
```

---

## OHLCData Methods

```python
from src.preprocessing import OHLCData, compute_log_returns

# OHLCData stores data in log space by default (is_log_space=True)
ohlc = OHLCData(data=df, symbol="AAPL", timeframe="1d", is_log_space=True)

# Convert to price space for indicator calculations (RSI, MA, etc.)
price_data = ohlc.to_price_space()

# Convert back to log space for backtesting
log_data = price_data.to_log_space()

# Compute log returns directly
log_returns = ohlc.compute_log_returns(price_col='Close')

# Standalone function
log_returns = compute_log_returns(prices_series)
```

---

## Display Patterns

### Reporting a BacktestResult

```python
result: BacktestResult = backtester.run_backtest(signals, log_returns)[0]

# result.total_return is a LOG return - convert before display
display_return = np.exp(result.total_return) - 1
print(f"Total Return: {display_return:.2%}")  # "Total Return: 15.23%"
```

### Jinja2 Template Filters

```html
<!-- The 'percentage' filter expects a ratio (0.15 = 15%) -->
<!-- Convert log returns BEFORE passing to template context -->
{{ total_return_simple | percentage }}
```

---

## Common Mistakes

| Mistake | Why It's Wrong | Correct Approach |
|---------|---------------|-----------------|
| `cumulative_log.pct_change()` | Log returns are already returns | Use `cumulative_log` directly |
| `f"{total_return:.2%}"` | `total_return` is log, not simple | `f"{np.exp(total_return) - 1:.2%}"` |
| `running_max / cumulative` for drawdown | Division doesn't work in log space | Use subtraction: `running_max - cumulative` |
| `log_return * 100` for display | Still a log return, not percentage | `(np.exp(log_return) - 1) * 100` |
