# Visualization Module Architecture & Implementation Plan

**Last Updated:** 2026-01-17

## Overview

The visualization module provides an HTML-based reporting system for validation results, strategy analysis, and comparative dashboards. It converts typed result objects from the validation layers into interactive Plotly charts embedded in Jinja2 templates.

## Current Status

| Component | Status | Description |
|-----------|--------|-------------|
| Core Chart Factory | ✅ Complete | Plotly-based chart creation with candlesticks, signals |
| Base Generator | ✅ Complete | Jinja2 template rendering engine |
| Validation Reports | ✅ Complete | 5-layer validation dashboards |
| Strategy Reports | ✅ Complete | Individual strategy analysis |
| Progressive Reports | ✅ Complete | Real-time layer execution feedback |
| Phase 1 Report | ✅ Complete | Optimization detailed report |
| Phase 2-6 Reports | ⏳ Pending | Individual layer detail reports |
| Comparison Reports | ✅ Complete | Multi-strategy comparison |

---

## Architecture

### Data Flow

```
ValidationOrchestrator
    │
    ├─→ Layer 1: OptimizationLayer → OptimizationResult
    ├─→ Layer 2: PermutationLayer → PermutationResults
    ├─→ Layer 3: WalkForwardLayer → WalkForwardResults
    ├─→ Layer 4: WFPermutationLayer → WalkForwardPermutationResults
    ├─→ Layer 5: PositionSizingLayer → PositionSizingResults
    └─→ Layer 6: MonkeyTestLayer → MonkeyTestResults (optional)
    │
    ▼
ComprehensiveResults (aggregates all layer results)
    │
    ├─→ ValidationReportGenerator → validation_report.html
    ├─→ StrategyReportGenerator → strategy_report.html
    ├─→ ProgressiveValidationGenerator → progressive_validation.html
    ├─→ ComparisonReportGenerator → comparison_report.html
    └─→ Phase Generators → phase_reports/*.html
```

### Module Structure

```
src/visualization/
├── __init__.py                    # Public exports
│
├── core/                          # Core utilities
│   ├── __init__.py
│   ├── chart_factory.py           # Plotly chart factory (400+ lines)
│   └── export_utils.py            # PNG/PDF export utilities
│
├── charts/                        # Specialized chart modules
│   ├── __init__.py
│   ├── metrics_charts.py          # Performance metric charts
│   ├── validation_charts.py       # 5-layer dashboard charts
│   └── regime_charts.py           # HMM regime analysis charts
│
├── generators/                    # Report generators
│   ├── __init__.py
│   ├── base_generator.py          # Jinja2 base class
│   ├── strategy_generator.py      # Strategy analysis reports
│   ├── validation_generator.py    # 5-layer validation reports
│   ├── comparison_generator.py    # Multi-strategy comparison
│   ├── progressive_generator.py   # Real-time progress reports
│   └── phase_generators/          # Layer-specific reports
│       ├── __init__.py
│       ├── base_phase_generator.py
│       └── optimization_report_generator.py  # Phase 1
│
├── templates/                     # Jinja2 HTML templates
│   ├── base.html                  # Base template (extends)
│   ├── strategy_report.html
│   ├── validation_report.html
│   ├── progressive_validation.html
│   ├── regime_analysis.html
│   ├── custom_demo.html
│   └── phase_reports/
│       └── optimization_report.html
│
├── static/
│   └── css/
│       └── trading.css            # Professional styling
│
└── reports/
    └── __init__.py
```

---

## Core Components

### 1. ChartFactory (`core/chart_factory.py`)

Central Plotly chart creation with consistent styling.

```python
from src.visualization.core.chart_factory import ChartFactory

# Create candlestick chart with trade signals
fig = ChartFactory.create_price_chart_with_trades(
    price_data=ohlc_data,
    buy_timestamps=buy_signals,
    sell_timestamps=sell_signals,
    title="Strategy Signals"
)
```

**Key Methods:**
- `create_line_chart()` - Simple line plots
- `create_candlestick_chart()` - OHLC candlesticks
- `create_price_chart_with_trades()` - Candlesticks + buy/sell signal overlays
- `_create_buy_signal_scatter()` - Green triangle-up markers
- `_create_sell_signal_scatter()` - Red triangle-down markers

**Color Scheme:**
- Bullish candles: `#26a69a` (teal)
- Bearish candles: `#ef5350` (red)
- Buy signals: `#00e676` (bright green)
- Sell signals: `#ff1744` (bright red)

### 2. BaseGenerator (`generators/base_generator.py`)

Jinja2 template rendering engine with custom filters.

```python
from src.visualization.generators.base_generator import BaseGenerator

class MyGenerator(BaseGenerator):
    def generate_report(self, data, output_path):
        context = self.get_default_context("My Report")
        context['data'] = data
        return self.render_template("my_template.html", context)
```

**Key Methods:**
- `serialize_chart(figure)` - Convert Plotly figure to embeddable HTML
- `render_template(template_name, context)` - Render Jinja2 template
- `get_default_context(title)` - Default template variables
- `generate_report(template, output_path, context)` - Full report generation

**Custom Jinja2 Filters:**
- `format_percentage(value, decimals=2)` - Format as percentage
- `format_currency(value, symbol='$')` - Format as currency
- `format_number(value, decimals=2)` - Format number with decimals

### 3. ValidationReportGenerator (`generators/validation_generator.py`)

Generates comprehensive 5-layer validation dashboards.

```python
from src.visualization.generators.validation_generator import ValidationReportGenerator

generator = ValidationReportGenerator()
report_path = generator.generate_validation_report(
    comprehensive_results=results,
    output_path="reports/validation.html",
    walk_forward_results=results.walk_forward_test,
    permutation_results=results.in_sample_permutation_test,
    title="Strategy Validation"
)
```

**Sections Generated:**
1. Validation Summary - Pass/fail status, deployment readiness
2. Main Dashboard Chart - 5-layer interactive dashboard
3. Layer Details Grid - Individual layer cards with metrics
4. Walk-Forward Analysis - Period comparison, OOS performance
5. Statistical Analysis - Effect sizes, power analysis
6. Failure Analysis - Critical issues, recommendations

### 4. ProgressiveValidationGenerator (`generators/progressive_generator.py`)

Real-time HTML updates during layer execution (no JavaScript required).

```python
from src.visualization.generators.progressive_generator import (
    ProgressiveValidationGenerator, LayerState
)

generator = ProgressiveValidationGenerator()

# Initialize with all layers pending
generator.initialize_progressive_report(
    output_path="reports/progress.html",
    strategy_info={'name': 'MyStrategy', 'symbol': 'AAPL'},
    layer_numbers=[1, 2, 3, 4, 5]
)

# Update as layers execute
generator.update_layer_state(1, LayerState.RUNNING)
# ... layer executes ...
generator.update_layer_result(1, optimization_result)  # Sets COMPLETED

# Finalize
generator.finalize_progressive_report(comprehensive_results)
```

**Layer States:**
- `PENDING` - Not yet started
- `RUNNING` - Currently executing
- `COMPLETED` - Finished successfully
- `FAILED` - Execution failed
- `SKIPPED` - Skipped due to configuration

### 5. Phase Generators (`generators/phase_generators/`)

Detailed reports for individual validation layers.

**Currently Implemented:**
- `OptimizationReportGenerator` - Phase 1 (In-sample optimization)

**Template Pattern:**
```python
from src.visualization.generators.phase_generators import OptimizationReportGenerator

generator = OptimizationReportGenerator()
report_path = generator.generate_phase_report(
    optimization_result=result,
    output_path="reports/phase1.html",
    strategy_info={'name': 'MyStrategy'},
    ohlc_data=data
)
```

**Phase 1 Report Sections:**
1. Optimization Summary - Evaluations, best metric, method
2. Best Parameters - Parameter table
3. Price Chart with Signals - Candlesticks + trade markers
4. Equity Curve - Cumulative returns
5. Backtest Analysis - Performance metrics

---

## Integration with ValidationOrchestrator

The validation system integrates directly with report generation:

```python
from src.core.validation import ValidationOrchestrator
from src.visualization.generators import ValidationReportGenerator

# Configure orchestrator
orchestrator = ValidationOrchestrator(data, strategy_class, optimizer)
orchestrator.configure_data_boundaries(insample_ratio=0.6)

# Enable phase reports
orchestrator.configure_phase_reports(
    enable=True,
    output_dir=Path("reports"),
    strategy_name="MyStrategy"
)

# Run with progressive reporting
results = orchestrator.run_comprehensive(
    interactive=True,
    progressive_reporting=True,
    progressive_report_path="reports/validation_progress.html"
)

# Generate final validation report
generator = ValidationReportGenerator()
generator.generate_validation_report(
    comprehensive_results=results,
    output_path="reports/validation_final.html"
)
```

---

## Result Types Integration

All generators consume typed result objects from `src/core/result_types/`:

| Result Type | Source Layer | Key Properties |
|-------------|--------------|----------------|
| `OptimizationResult` | Layer 1 | `best_params`, `best_value`, `n_evaluations` |
| `PermutationResults` | Layer 2 | `p_value`, `effect_size`, `is_significant` |
| `WalkForwardResults` | Layer 3 | `oos_results`, `summary_stats`, `parameter_stability` |
| `WalkForwardPermutationResults` | Layer 4 | Same as PermutationResults but for WF |
| `PositionSizingResults` | Layer 5 | `optimal_f`, `kelly_fraction`, `risk_metrics` |
| `MonkeyTestResults` | Layer 6 | `rank_percentile`, `n_random_strategies` |
| `ComprehensiveResults` | Aggregate | All above + `overall_score`, `deployment_ready` |

---

## Template System

### Base Template (`templates/base.html`)

Provides:
- HTML5 structure with responsive viewport
- Plotly.js CDN loading
- CSS framework integration
- Block structure: `{% block extra_css %}`, `{% block content %}`, `{% block scripts %}`
- Footer with generation timestamp

### Template Variables

All templates receive:
```python
{
    'title': str,
    'generated_at': datetime,
    'version': str,
    # Plus generator-specific data
}
```

### Embedding Charts

Charts are embedded as HTML strings:
```html
{{ chart_html | safe }}
```

---

## Production Scripts

### 1. Strategy Validation Analysis

```bash
# Validate specific strategy
python src/scripts/strategy_validation_analysis.py --strategy custom --custom-strategy cvx_rsi_range --symbol CVX

# Validate all default strategies
python src/scripts/strategy_validation_analysis.py --strategy all

# Output: strategies/[name]/reports/
```

### 2. Strategy Comparison Analysis

```bash
python src/scripts/strategy_comparison_analysis.py

# Output: Comparison dashboard + individual reports
```

---

## Pending Implementation

### Phase 2-6 Report Generators

Following the `OptimizationReportGenerator` pattern, implement:

| Generator | Template | Key Charts |
|-----------|----------|------------|
| `PermutationReportGenerator` | `permutation_report.html` | P-value distribution, effect size analysis |
| `WalkForwardReportGenerator` | `walkforward_report.html` | Period comparison, parameter stability |
| `WFPermutationReportGenerator` | `wf_permutation_report.html` | Combined WF + permutation analysis |
| `PositionSizingReportGenerator` | `position_sizing_report.html` | Optimal-f curve, risk analysis |
| `MonkeyTestReportGenerator` | `monkey_test_report.html` | Rank distribution, percentile analysis |

### Implementation Steps

1. Create generator class extending `BasePhaseGenerator`
2. Create HTML template in `templates/phase_reports/`
3. Define chart methods for phase-specific visualizations
4. Wire into `ValidationOrchestrator.configure_phase_reports()`
5. Add tests in `tests/integration/`

---

## Design Principles

1. **Typed Results Only** - Never accept dictionaries, only typed result objects
2. **Plotly for Interactivity** - All charts are zoomable, hoverable, exportable
3. **Server-Side Rendering** - No client-side JavaScript dependencies
4. **Template Inheritance** - All templates extend `base.html`
5. **Consistent Styling** - Shared CSS via `trading.css`
6. **Progressive Updates** - Reports update during execution without polling
