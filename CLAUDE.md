# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Testing
```bash
# Run all tests
pytest

# Run integration tests
pytest tests/integration/ -v

# Run specific test file
pytest tests/integration/test_lsm_position_sizing_validation.py -v

# Run with coverage
pytest --cov=src/ tests/
```

### Development Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Run examples (comprehensive demonstrations)
python examples/phase7_1_statn_example.py
python examples/integrated_analysis_example.py
python examples/regime_hmm_integrated_strategy.py
```

### Cache Management Tools
```bash
# Inspect cache status and contents
python cache/tools/cache_inspector.py

# Clean old cache entries (30+ days)
python cache/tools/cache_cleaner.py --dry-run
python cache/tools/cache_cleaner.py --max-age-days 7

# Emergency full cleanup (removes all cached strategies)
python cache/tools/cache_cleaner.py --full-clean
```

### Custom Strategy Development and Validation
```bash
# Validate specific custom strategy
python src/scripts/strategy_validation_analysis.py --strategy custom --custom-strategy cvx_rsi_range --symbol CVX

# Validate all custom strategies
python src/scripts/strategy_validation_analysis.py --strategy custom

# Validate all strategies (default + custom)
python src/scripts/strategy_validation_analysis.py --strategy all

# Reports are generated in: strategies/[strategy_name]/reports/
```




## Key Dependencies and Libraries

The library depends on several key packages:
- **pandas/numpy**: Core data manipulation
- **yfinance/ccxt**: Market data acquisition
- **scikit-learn**: K-means clustering for position sizing
- **scipy**: Statistical functions and optimization
- **hmmlearn**: Hidden Markov Models for regime detection
- **pygad**: Genetic algorithm optimization
- **pytest**: Testing framework


## Log Returns - Critical Design Decision

**The entire library uses LOG RETURNS internally, not simple returns.**

### Why Log Returns?
- **Additive property**: `log(P2/P0) = log(P2/P1) + log(P1/P0)` - cumulative returns are just sums
- **Numerical stability**: Better for long time series and extreme values
- **Statistical properties**: More normally distributed, suitable for statistical tests
- **Performance**: Faster matrix operations (sum instead of product)

### Where Log Returns Are Used
| Component | Data Type | Notes |
|-----------|-----------|-------|
| `OHLCData` | Log space by default | `is_log_space=True` |
| `Backtester.run_backtest()` | Expects log returns | Input: `log_returns` series |
| `BacktestResult.total_return` | Sum of log returns | NOT a simple return |
| `DetailedTradeAnalysis.trade_returns` | Individual log returns | Per-trade log returns |
| `DetailedTradeAnalysis.cumulative_returns` | Cumsum of log returns | NOT equity curve |
| `OptimizationResult.best_strategy_returns` | Log returns series | Signal * log_return |

### Conversion Formulas
When displaying to users or creating reports, convert to simple returns:

```python
import numpy as np

# Single log return to simple return
simple_return = np.exp(log_return) - 1

# Total return from sum of log returns
total_log = np.sum(log_returns)
total_simple = np.exp(total_log) - 1

# Cumulative returns (equity curve)
cumulative_log = np.cumsum(log_returns)
cumulative_simple = np.exp(cumulative_log) - 1

# Max drawdown (calculate in log space, then convert)
running_max_log = np.maximum.accumulate(cumulative_log)
drawdown_log = running_max_log - cumulative_log
max_drawdown_log = np.max(drawdown_log)
max_drawdown_simple = 1 - np.exp(-max_drawdown_log)
```

### Common Mistakes to Avoid
1. **DON'T** call `pct_change()` on cumulative log returns - they're already returns
2. **DON'T** treat `total_return` as a percentage directly - it's a log return
3. **DON'T** divide cumulative returns to get drawdown - use the log space formula
4. **DON'T** multiply log returns by 100 for display - convert first with `exp(x) - 1`

### Strategy Signal Generation
Strategies receive price-space data via `ohlc_data.to_price_space()` for signal generation (indicators like RSI, MA need actual prices), but the backtester uses log returns for P&L calculation.


## Complete Project File Structure

**IMPORTANT: Keep this section updated whenever files are added, removed, or moved.**
**Last Updated: 2026-01-17**

```
tfactory/
├── CLAUDE.md                           # This guidance file (keep updated!)
├── README.md                           # Project documentation
├── requirements.txt                    # Python dependencies
├── pytest.ini                          # Test configuration
├── config.json                         # Application configuration
│
├── cache/                              # Persistent validation result caching
│   └── tools/                          # Cache management CLI tools
│       ├── cache_inspector.py          # Interactive cache exploration
│       ├── cache_cleaner.py            # Cache cleanup and maintenance
│       └── README.md                   # Tools documentation
├── test_cache/                         # Test data cache
├── test_outputs/                       # Generated test reports and screenshots
│
├── strategies/                         # Custom strategy implementations
│   ├── cvx_rsi_range/                  # CVX RSI Range strategy
│   │   ├── strategy/                   # Strategy implementation
│   │   ├── config/                     # Strategy configuration
│   │   └── reports/                    # Generated reports
│   ├── momentum_breakout/              # Momentum Breakout strategy
│   └── simple_ma_crossover.py          # Simple MA crossover strategy
│
├── src/                                # Main source code
│   ├── __init__.py
│   ├── preprocessing.py                # OHLCData class, log returns
│   ├── logger_instance.py              # Logging configuration
│   ├── validation_logger.py            # Validation-specific logging
│   ├── progress_tracker.py             # Progress tracking utilities
│   │
│   ├── core/                           # Core trading library
│   │   ├── __init__.py
│   │   ├── data_fetcher.py             # Multi-source market data acquisition
│   │   ├── backtest.py                 # Matrix-based backtesting engine
│   │   ├── strategies.py               # Strategy framework (base class)
│   │   ├── tester.py                   # Legacy TesterCore (see validation/)
│   │   ├── metrics.py                  # LSM performance metrics
│   │   ├── position_sizing.py          # Ralph Vince LSM with GPU acceleration
│   │   ├── optimization.py             # Vectorized parameter optimization
│   │   ├── hybrid_bayesian_optimizer.py # Bayesian + VectorBT optimizer
│   │   │
│   │   ├── cache/                      # Persistent result caching
│   │   │   ├── __init__.py
│   │   │   ├── strategy_cache.py       # Main caching engine
│   │   │   ├── fingerprint.py          # Strategy fingerprinting
│   │   │   ├── serialization.py        # Pickle + JSON serialization
│   │   │   └── cache_manager.py        # Cache lifecycle management
│   │   │
│   │   ├── result_types/               # Typed result objects
│   │   │   ├── __init__.py
│   │   │   ├── backtest_results.py
│   │   │   ├── metrics_results.py
│   │   │   ├── optimization_results.py
│   │   │   ├── position_sizing_results.py
│   │   │   ├── tester_results.py
│   │   │   └── matrix_backtest_cache.py # Matrix backtest caching
│   │   │
│   │   └── validation/                 # Modular 5-layer validation system
│   │       ├── __init__.py             # ValidationOrchestrator export
│   │       ├── orchestrator.py         # Main validation orchestrator
│   │       ├── base/
│   │       │   ├── __init__.py
│   │       │   ├── layer_base.py       # Abstract validation layer
│   │       │   ├── execution_context.py # Shared execution context
│   │       │   └── config_classes.py   # Layer configuration dataclasses
│   │       └── layers/
│   │           ├── __init__.py
│   │           ├── optimization_layer.py     # Layer 1: In-sample optimization
│   │           ├── permutation_layer.py      # Layer 2: Permutation test
│   │           ├── walk_forward_layer.py     # Layer 3: Walk-forward testing
│   │           ├── wf_permutation_layer.py   # Layer 4: WF permutation
│   │           ├── position_sizing_layer.py  # Layer 5: Position sizing
│   │           └── monkey_test_layer.py      # Optional: Monkey test
│   │
│   ├── analysis/                       # HMM regime detection & market analysis
│   │   ├── __init__.py
│   │   ├── regime_detection.py         # HMM-based regime identification
│   │   ├── features.py                 # OHLCV feature engineering
│   │   ├── persistence_analysis.py     # Regime transition analysis
│   │   ├── seasonality_analysis.py     # Seasonal pattern detection
│   │   ├── statistical_validation.py   # Statistical validation integration
│   │   └── cross_timeframe.py          # Multi-timeframe analysis
│   │
│   ├── simulation/                     # Statistical simulation framework
│   │   ├── __init__.py
│   │   ├── bootstrap_engine.py         # Bootstrap testing with autocorr detection
│   │   ├── monte_carlo_engine.py       # Monte Carlo simulation
│   │   ├── romano_wolf.py              # Romano-Wolf FWER control
│   │   ├── westfall_young.py           # Westfall-Young procedure
│   │   ├── multiple_testing.py         # Multiple testing controller
│   │   ├── hypothesis_families.py      # Pre-defined hypothesis families
│   │   ├── statistical_tests.py        # Core statistical tests
│   │   ├── confidence_intervals.py     # CI methods (percentile, BC, BCa)
│   │   ├── autocorr_detection.py       # Autocorrelation detection
│   │   └── advanced_optimization.py    # GPU acceleration
│   │
│   ├── visualization/                  # Interactive visualization & reporting
│   │   ├── __init__.py
│   │   ├── core/
│   │   │   ├── __init__.py
│   │   │   ├── chart_factory.py        # Plotly chart creation
│   │   │   └── export_utils.py         # PNG/PDF export utilities
│   │   ├── charts/
│   │   │   ├── __init__.py
│   │   │   ├── metrics_charts.py       # Performance metric charts
│   │   │   ├── regime_charts.py        # Regime analysis charts
│   │   │   └── validation_charts.py    # Validation result charts
│   │   ├── generators/
│   │   │   ├── __init__.py
│   │   │   ├── base_generator.py       # Base Jinja2 generator
│   │   │   ├── strategy_generator.py   # Strategy reports
│   │   │   ├── regime_generator.py     # Regime reports
│   │   │   ├── validation_generator.py # Validation reports
│   │   │   ├── comparison_generator.py # Multi-strategy comparison
│   │   │   ├── progressive_generator.py # Progressive validation reports
│   │   │   └── phase_generators/       # Phase-specific generators
│   │   │       ├── __init__.py
│   │   │       ├── base_phase_generator.py
│   │   │       └── optimization_report_generator.py
│   │   ├── templates/
│   │   │   ├── base.html
│   │   │   ├── strategy_report.html
│   │   │   ├── validation_report.html
│   │   │   ├── progressive_validation.html
│   │   │   ├── regime_analysis.html
│   │   │   ├── custom_demo.html
│   │   │   └── phase_reports/          # Phase-specific templates
│   │   ├── static/css/
│   │   │   └── trading.css
│   │   └── reports/
│   │       └── __init__.py
│   │
│   └── scripts/                        # Production analysis scripts
│       ├── strategy_validation_analysis.py   # Single strategy validation
│       └── strategy_comparison_analysis.py   # Multi-strategy comparison
│
├── examples/                           # Usage examples (organized by phase)
│   ├── phase2_lsm_validation.py
│   ├── phase3_usage_example.py
│   ├── phase3_position_sizing_validation.py
│   ├── phase4_optimization_example.py
│   ├── phase4_validation_comprehensive_example.py
│   ├── phase5_enhanced_validation.py
│   ├── phase5_robustness_validation.py
│   ├── phase6_1_bootstrap_example.py
│   ├── phase6_2_romano_wolf_example.py
│   ├── phase7_1_simple_test.py
│   ├── phase7_1_statn_example.py
│   ├── phase7_2_simple_test.py
│   ├── phase7_2_statistical_validation.py
│   ├── phase7_3_simple_test.py
│   ├── phase7_3_comprehensive_seasonality.py
│   ├── integrated_analysis_example.py
│   ├── regime_hmm_integrated_strategy.py
│   └── cross_timeframe_example.py
│
├── tests/
│   ├── integration/
│   │   ├── test_bootstrap_statistical_validation.py
│   │   ├── test_comprehensive_robustness_pipeline.py
│   │   ├── test_comprehensive_visualization_with_real_data.py
│   │   ├── test_hmm_regime_statistical_integration.py
│   │   ├── test_integrated_analysis_workflow.py
│   │   ├── test_lsm_position_sizing_validation.py
│   │   ├── test_persistent_cache_integration.py
│   │   ├── test_regime_analysis_template.py
│   │   └── test_romano_wolf_fwer_control.py
│   └── unit/
│       ├── test_advanced_methods.py
│       ├── test_backtest.py
│       ├── test_cache_fingerprint.py
│       ├── test_cache_serialization.py
│       ├── test_data_fetcher.py
│       ├── test_metrics_lsm.py
│       ├── test_optimization.py
│       ├── test_position_sizing.py
│       ├── test_preprocessing.py
│       ├── test_simulation.py
│       ├── test_strategies.py
│       └── test_tester_core.py
│
├── docs/                               # Documentation
│   ├── project-overview.mdc            # Core architecture overview
│   ├── development-phases.mdc          # Phase 1-7 implementation status
│   ├── general.mdc                     # Coding guidelines
│   ├── project-structure.mdc           # Project structure (this section)
│   ├── data-and-preprocessing.mdc
│   ├── backtesting-and-metrics.mdc
│   ├── position-sizing.mdc
│   ├── validation-and-testing.mdc
│   ├── hmm-regime-detection.mdc
│   ├── visualization-module-implementation-plan.md
│   ├── persistent-caching-implementation-plan.md
│   ├── tester-modularization-implementation-plan.md
│   ├── hybrid-vectorbt-bayesian-optimization.md
│   ├── matrix-backtesting-refactor.md
│   └── MINIMUM_SAMPLE_SIZE_VALIDATIONS.md
│
└── research/                           # Research notes and analysis
    ├── phase7-dev-plan.mdc             # HMM regime detection plan
    ├── analysis-module-review.mdc      # Statistical test review
    ├── vectorization-implementation-plan-updated.md
    └── EDGE-bid-ask-spread-estimator.mdc
```

**File Maintenance Rules:**
- Always update this structure when adding/removing/moving files
- Include brief descriptions for new modules
- Mark deprecated files for removal
- Keep examples organized by phase/complexity

## General rules
Maintain code modularity
Make code consise.
Read the pertinent rules before coding.
Look after waringns and errors before assume completation of the implemented code.
Search for statistical errors if present in the logs of any test executed.
Look after strange values in the logs.
Let my know your doubts before coding, ask my for statistical problems or errors in the documentation. 
When an error occurs try to actually fix it, not just log or handle the error only.
i do not like the capping and error handling without throwing an error, this are horrible fixes.
Code imports should be at the top of the file, not inside any function.
Do not define functions inside others functions
do not code conditionals over imports, if you have to use a lib, always assume it is installed.
Before implementing a function make sure of looking at the right files if not implemented, if not think about where does make sense to implementa that function.
Everywhere when we use bars we should use the @preprocessing.py definition of OHLCData.
Avoid functions wrapper. Keep the code shortest possible.
Do not use relative imports.
Do not simplify complex statistical implementation to pass over errors, if you find a complex error needing for bigger changes ask me.
Do not maintain or create functions for backward compatibility.
Do not return dicts, return objects with clear interfaces instead.
Do not use typing Any for an interface
Before any implementation make sure of readiung the necessary documentation and files.

## Persistent Caching Rules
Persistent caching implemented for computation-heavy phases (Phase 2, 4, 5, Monkey Test).
Strategy fingerprinting based on: strategy_class + param_grid + data_metadata + config_hash.
Data metadata includes: symbol, timeframe, start_date, end_date, n_rows (NOT actual OHLCV data).
Hybrid storage: .pkl files for fast loading, .json files for human inspection.
Optional integration via enable_persistent_cache parameter in TesterCore.
Cache phases that require permutations/genetic algorithms, skip fast phases.
When defining optional parameters as None, do it defining the type as Optional[Type].

Testing:
  For running tests you need to activate the venv enviroment first.
  Should be strict, do not rely in warning, expect errors for real problems.
  Avoid obvious testing of mocked data.
  Prioritize the critical errors, not the ones related to types. If types tests are possible could be needed to add more typed interfaces over functions returns.
  Make sure the problems on new test are not related to error in the main code or aspects to improve.
  In case of finding some issue or area of improvement in the code, ask me for each particular case.
  Do not stop making changes in the new tests until all test passes or some issue was founded in the actual code.
  Include tests in the /tests folder.
