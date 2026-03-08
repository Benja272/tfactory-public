---
name: tfactory-visualization
description: >
  Chart creation with ChartFactory and Jinja2 report generation: BaseGenerator
  subclassing, serialize_chart, template inheritance, custom filters.
  Trigger: When creating charts, HTML reports, or Jinja2 templates.
license: MIT
metadata:
  author: tfactory
  version: "1.0"
  scope:
    - root
  auto_invoke:
    - "Creating charts, HTML reports, or Jinja2 templates"
---

## When to Use

- Creating new chart types with ChartFactory
- Building HTML reports with Jinja2 templates
- Embedding Plotly charts in report templates
- Subclassing BaseGenerator for a new report type

---

## ChartFactory Usage

All charts via `ChartFactory` static methods. Each returns `go.Figure`.

```python
from src.visualization.core.chart_factory import ChartFactory, ChartType

# Equity curve with buy/sell markers
fig = ChartFactory.create_equity_curve(
    equity_series=cumulative_returns,
    buy_timestamps=buy_dates,
    sell_timestamps=sell_dates,
    title="Strategy Equity Curve"
)

# Price chart (supports line, candlestick, ohlc, bar)
fig = ChartFactory.create_price_chart_with_trades(
    price_data=close_prices,
    buy_timestamps=buy_dates,
    sell_timestamps=sell_dates,
    title="Price with Signals",
    chart_type=ChartType.CANDLESTICK,
    ohlc_data=ohlc_df
)

# Dual-axis: price + equity
fig = ChartFactory.create_dual_axis_chart(
    price_data=close_prices,
    equity_series=cumulative_returns,
    buy_timestamps=buy_dates,
    sell_timestamps=sell_dates,
    title="Price vs Portfolio"
)

# Drawdown, histogram, heatmap
fig = ChartFactory.create_drawdown_chart(equity_series, "Drawdown")
fig = ChartFactory.create_histogram(returns, title="Distribution", bins=50)
fig = ChartFactory.create_monthly_heatmap(monthly_returns)
```

### DEFAULT_CONFIG

```python
ChartFactory.DEFAULT_CONFIG = {
    'theme': 'plotly_white', 'width': 1200, 'height': 600,
    'candle_bullish_color': '#26a69a', 'candle_bearish_color': '#ef5350',
    'buy_signal_color': '#00e676', 'sell_signal_color': '#ff1744',
    'trade_marker_size': 8,
}
# Override per-chart: create_equity_curve(..., config={'width': 800})
```

---

## BaseGenerator Subclassing

```python
from src.visualization.generators.base_generator import BaseGenerator
from pathlib import Path

class MyReportGenerator(BaseGenerator):

    def create_report(self, result_data, output_path: Path) -> Path:
        # 1. Default metadata
        context = self.get_default_context(title="My Report", subtitle="Analysis")

        # 2. Create and serialize charts
        fig = ChartFactory.create_equity_curve(...)
        context['equity_chart'] = self.serialize_chart(fig)

        # 3. Add data (convert log returns before passing!)
        context['total_return'] = np.exp(result_data.total_return) - 1

        # 4. Render and save (handles CSS path + nav links)
        return self.generate_report('my_report.html', output_path, context)
```

### serialize_chart()

```python
html_snippet = self.serialize_chart(figure)
# Use in template: {{ equity_chart | safe }}
```

---

## Jinja2 Templates

Templates in `src/visualization/templates/`, extend `base.html`:

```html
{% extends "base.html" %}

{% block title %}My Report{% endblock %}

{% block content %}
<div class="metric-card">
    <span class="label">Total Return</span>
    <span class="value">{{ total_return | percentage }}</span>
</div>
<div class="chart-container">
    {{ equity_chart | safe }}
</div>
{% endblock %}
```

### Custom Filters

| Filter | Input | Output |
|--------|-------|--------|
| `percentage` | `0.1523` | `15.23%` |
| `currency` | `15234.5` | `$15,234.50` |
| `number` | `3.14159` | `3.14` |

---

## Commands

```bash
# Generate strategy reports from validation
python src/scripts/strategy_validation_analysis.py --strategy custom --custom-strategy my_strategy --symbol AAPL
# Reports written to: strategies/{name}/reports/
```
