# Visualization Module Implementation Plan

## Overview

This document outlines the incremental implementation of an interactive visualization module for the trading factory library. The module will provide HTML-based dashboards with zoomable, interactive charts for strategy analysis, validation results, and regime-based performance insights.

## Architecture Decision

**Core Technology Stack:**
- **Plotly**: Interactive charts with financial data support
- **Panel**: Dashboard assembly and layout management  
- **HTML Export**: Standalone reports for local viewing
- **Integration**: Direct consumption of existing result dataclasses

## Module Structure

```
src/visualization/
├── __init__.py
├── core/
│   ├── __init__.py
│   ├── chart_factory.py      # Core chart creation from result types
│   ├── layout_manager.py     # Panel dashboard layouts
│   └── export_utils.py       # HTML export utilities
├── charts/
│   ├── __init__.py
│   ├── backtest_charts.py    # Equity curves, trades, drawdowns
│   ├── metrics_charts.py     # LSM metrics visualization
│   ├── validation_charts.py  # 5-layer validation summary
│   └── regime_charts.py      # Regime states and integration
└── reports/
    ├── __init__.py
    ├── strategy_report.py    # Complete strategy analysis
    └── validation_report.py  # Validation-focused dashboard
```

## Implementation Phases

### Phase 1: Core Infrastructure (Week 1)

**Objectives:**
- Set up basic module structure
- Implement core chart factory with basic equity curve
- Create simple HTML export functionality
- Test with existing BacktestResult data

**Deliverables:**
1. `src/visualization/core/chart_factory.py` - Basic chart creation
2. `src/visualization/core/export_utils.py` - HTML export
3. Basic equity curve chart from BacktestResult
4. Simple test script demonstrating HTML export
5. Install `plotly` and `panel`

**Code Changes Needed:**
- Ensure BacktestResult has proper pandas-compatible data export methods

**Testing:**
```python
# Test script: test_phase1.py (using existing example)
# Use data from examples/phase7_1_statn_example.py
from src.visualization.core.chart_factory import ChartFactory
from src.visualization.generators import StrategyReportGenerator
from src.visualization.core.export_utils import export_to_png

# Use existing backtest result from examples
# (extract from phase7_1_statn_example.py execution)
result = existing_backtest_result  

# Create equity curve
fig = ChartFactory.create_equity_curve(result)

# Export to both formats
generator.generate_strategy_report(fig, "test_equity_curve.html")
export_to_png(fig, "test_equity_curve.png")
```

### Phase 2: LSM Metrics Visualization (Week 2)

**Objectives:**
- Implement dedicated LSM metrics charts
- Create optimal f evolution visualization
- Add position sizing benefit analysis charts
- Integrate with existing LSMMetricsResult and OptimalFResult

**Deliverables:**
1. `src/visualization/charts/metrics_charts.py`
2. LSM metrics dashboard with GHPR, RoMaD, f-values
3. Position sizing evolution charts
4. Risk constraint visualization (CAR/MaxDD)

**Code Changes Needed:**
- Add helper methods to OptimalFResult for chart data extraction
- Ensure PositionSizingResults has time-series data for evolution plots

**Testing:**
```python
# Test script: test_phase2.py (using existing example)
# Use results from examples/integrated_analysis_example.py
from src.visualization.charts.metrics_charts import MetricsCharts
from src.visualization.generators import StrategyReportGenerator
from src.visualization.core.export_utils import export_to_png

# Use existing LSM results from integrated_analysis_example.py
lsm_result = existing_lsm_metrics_result
optimal_f_result = existing_optimal_f_result

# Create metrics dashboard
fig_lsm = MetricsCharts.create_lsm_dashboard(lsm_result)
fig_position_sizing = MetricsCharts.create_position_sizing_evolution(optimal_f_result)

# Export both formats
generator.generate_strategy_report([fig_lsm, fig_position_sizing], "test_lsm_metrics.html")
export_to_png(fig_lsm, "test_lsm_summary.png")
```

### Phase 3: Regime Integration (Week 3)

**Objectives:**
- Implement regime state visualization
- Create regime-performance integration charts
- Show strategy behavior within each regime state
- Add regime transition analysis

**Deliverables:**
1. `src/visualization/charts/regime_charts.py`
2. Regime state timeline visualization
3. Performance breakdown by regime state
4. Regime transition probability heatmaps

**Code Changes Needed:**
- Add regime state data extraction methods to RegimeDetectionResult
- Create modular alignment functions that work with pandas DataFrames
- Add filter_by_dates method to BacktestResult for time-based filtering

**Integration Requirements (Modular Design):**
```python
# Modular function in regime_charts.py (no cross-module dependencies)
def align_regime_with_performance(
    regime_states: pd.Series,  # timestamps -> regime labels
    performance_data: pd.Series,  # timestamps -> performance values
    trade_dates: Optional[pd.Series] = None  # timestamps -> trade markers
) -> pd.DataFrame:
    """Align regime states with performance data using timestamps."""
    pass

# New method in BacktestResult for filtering
def filter_by_dates(self, start_date: pd.Timestamp, end_date: pd.Timestamp) -> 'BacktestResult':
    """Return subset of backtest result for date range."""
    pass

# New method in RegimeDetectionResult for data extraction
def to_series(self) -> pd.Series:
    """Convert regime states to pandas Series with timestamps."""
    pass
```

**Testing:**
```python
# Test script: test_phase3.py (using existing example)
# Use data from examples/regime_hmm_integrated_strategy.py
from src.analysis.regime_detection import RegimeDetector
from src.visualization.charts.regime_charts import RegimeCharts
from src.visualization.core.export_utils import export_to_html

# Get regime and backtest results (from existing example)
regime_result = detector.detect_regimes(data)
backtest_result = backtester.run_backtest(...)

# Extract modular data (no cross-dependencies)
regime_series = regime_result.to_series()
performance_series = backtest_result.to_series()  # timestamps -> returns

# Create regime-performance integration (both individual and aggregate)
fig_aggregate = RegimeCharts.create_regime_performance_summary(regime_series, performance_series)
fig_detailed = RegimeCharts.create_regime_trade_overlay(regime_series, performance_series, trade_dates)

generator.generate_strategy_report([fig_aggregate, fig_detailed], "test_regime_integration.html")
```

### Phase 4: Validation Dashboard (Week 4)

**Objectives:**
- Create 5-layer validation summary visualization
- Implement simple validation progress indicators
- Add walk-forward results visualization
- Create permutation test result charts

**Deliverables:**
1. `src/visualization/charts/validation_charts.py`
2. 5-layer validation progress dashboard
3. Walk-forward out-of-sample performance charts
4. Statistical significance visualization

**Code Changes Needed:**
- Add summary statistics methods to ComprehensiveResults
- Ensure WalkForwardResults has proper time-series data
- Add confidence interval extraction from statistical tests

**Testing:**
```python
# Test script: test_phase4.py (using existing example)
# Use results from examples/phase5_enhanced_validation.py
from src.visualization.charts.validation_charts import ValidationCharts
from src.visualization.generators import StrategyReportGenerator
from src.visualization.core.export_utils import export_to_png

# Use existing comprehensive validation results
comprehensive_results = existing_comprehensive_results  # from phase5 example
walk_forward_results = comprehensive_results.walk_forward_test

# Create validation dashboard
fig_summary = ValidationCharts.create_validation_summary(comprehensive_results)
fig_walkforward = ValidationCharts.create_walkforward_chart(walk_forward_results)

# Export both formats
generator.generate_strategy_report([fig_summary, fig_walkforward], "test_validation_dashboard.html")
export_to_png(fig_summary, "test_validation_summary.png")
```

### Phase 5: Complete Strategy Report (Week 5)

**Objectives:**
- Integrate all chart types into comprehensive report
- Implement Panel-based dashboard layout
- Add interactive features (hover, zoom, linked brushing)
- Create final HTML export with all components

**Deliverables:**
1. `src/visualization/reports/strategy_report.py`
2. Complete strategy analysis dashboard
3. Interactive features and cross-chart linking
4. Professional HTML export template

**Code Changes Needed:**
- Add report generation method to TesterCore class
- Create configuration class for visualization preferences
- Add metadata to result objects for better chart titles/descriptions

**Integration Point:**
```python
# New method in TesterCore
def generate_visual_report(self, output_path: str = "strategy_report.html") -> str:
    """Generate comprehensive visual report and return file path."""
    pass
```

**Testing:**
```python
# Test script: test_phase5.py
from src.core.tester import TesterCore
from src.visualization.reports.strategy_report import StrategyReport

# Generate complete report
tester = TesterCore(...)
report_path = tester.generate_visual_report("complete_strategy_analysis.html")
print(f"Report generated: {report_path}")
```

## Required Code Modifications

### 1. Result Type Enhancements

**BacktestResult additions:**
```python
def to_series(self) -> pd.Series:
    """Convert cumulative returns to pandas Series with timestamps for plotting."""
    pass

def to_dataframe(self) -> pd.DataFrame:
    """Convert backtest results to DataFrame for plotting."""
    pass

def filter_by_dates(self, start_date: pd.Timestamp, end_date: pd.Timestamp) -> 'BacktestResult':
    """Return subset of backtest result for date range."""
    pass

def get_trade_timestamps(self) -> pd.Series:
    """Get trade entry/exit timestamps for overlay plotting."""
    pass
```

**RegimeDetectionResult additions:**
```python
def to_series(self) -> pd.Series:
    """Convert regime states to pandas Series with timestamps."""
    pass

def get_regime_statistics(self) -> Dict[str, Dict[str, float]]:
    """Get summary statistics per regime state."""
    pass

def get_transition_matrix(self) -> pd.DataFrame:
    """Get regime transition probability matrix for heatmap visualization."""
    pass
```

**ComprehensiveResults additions:**
```python
def get_validation_summary(self) -> Dict[str, bool]:
    """Get pass/fail status for each validation layer."""
    pass

@property
def overall_score(self) -> float:
    """Calculate overall validation score (0-1)."""
    pass
```

### 2. Dependencies

Add to `requirements.txt`:
```
plotly>=5.0.0
panel>=1.0.0
bokeh>=3.0.0  # Panel dependency
```

### 3. Configuration

Create `src/visualization/config.py`:
```python
@dataclass
class VisualizationConfig:
    """Configuration for visualization module."""
    theme: str = "plotly_white"
    width: int = 1200
    height: int = 600
    export_format: str = "html"
    show_hover: bool = True
    enable_zoom: bool = True
```

## Testing Strategy

### Unit Tests (Per Phase)
- Test chart creation with mock data
- Validate chart structure and data integrity
- Test export functionality

### Integration Tests
- Test with real strategy results from examples/
- Validate regime-performance alignment
- Test complete workflow from strategy to report

### Regression Tests
- Ensure existing functionality unchanged
- Test backward compatibility with result types
- Performance benchmarks for chart generation

## Example Usage (Final State)

```python
from src.core.tester import TesterCore
from src.core.strategies import MovingAverageCrossover
from src.core.preprocessing import OHLCData

# Run complete analysis
strategy = MovingAverageCrossover(short=10, long=30)
data = OHLCData.from_yfinance("AAPL", "2020-01-01", "2023-01-01")
tester = TesterCore(strategy, param_grid, data)

# Generate visual report (new method)
report_path = tester.generate_visual_report(
    output_path="AAPL_strategy_analysis.html",
    include_regime_analysis=True,
    include_position_sizing=True
)

print(f"Interactive report generated: {report_path}")
```

## Success Criteria

1. **Functional**: All chart types render correctly with real data
2. **Interactive**: Zoom, pan, and hover work on all time-series charts
3. **Integrated**: Regime states properly aligned with strategy performance
4. **Standalone**: HTML files open and function without server
5. **Maintainable**: Clear separation of concerns, testable components
6. **Performance**: Chart generation completes within 10 seconds for typical datasets

## Risk Mitigation

1. **Dependency conflicts**: Pin versions and test compatibility
2. **Data alignment issues**: Robust date/index matching with error handling
3. **Performance concerns**: Lazy loading and data sampling for large datasets
4. **Browser compatibility**: Test HTML exports across major browsers

This incremental approach ensures each phase delivers working functionality while building toward the complete visualization system.