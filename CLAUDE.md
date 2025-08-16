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


## Complete Project File Structure

**IMPORTANT: Keep this section updated whenever files are added, removed, or moved.**

```
tfactory/
├── CLAUDE.md                           # This guidance file (keep updated!)
├── README.md                           # Project documentation
├── requirements.txt                    # Python dependencies
├── pytest.ini                         # Test configuration
├── config.json                         # Application configuration
├── cache/                              # Persistent validation result caching
│   └── tools/                          # Cache management CLI tools
│       ├── cache_inspector.py          # Interactive cache exploration
│       ├── cache_cleaner.py            # Cache cleanup and maintenance
│       └── README.md                   # Tools documentation
├── test_cache/                         # Test data cache
├── test_outputs/                       # Generated test reports and screenshots
├── venv/                              # Python virtual environment
├── strategies/                         # Custom strategy implementations
│   └── [strategy_name]/               # Individual strategy folders
│       ├── strategy/                  # Strategy implementation files
│       │   └── *.py                   # Strategy class files
│       ├── config/                    # Strategy configuration
│       │   ├── strategy_config.json   # Strategy parameters and metadata
│       │   └── validation_config.json # Validation settings
│       └── reports/                   # Generated validation reports
│           ├── *.html                 # HTML reports (ignored by git)
│           └── *.json                 # JSON summaries (ignored by git)
│
├── src/                               # Main source code
│   ├── preprocessing.py               # Core OHLC data management
│   ├── core/                          # Core trading library
│   │   ├── __init__.py
│   │   ├── data_fetcher.py           # Market data acquisition
│   │   ├── backtest.py               # Backtesting engine
│   │   ├── strategies.py             # Strategy framework
│   │   ├── tester.py                 # 5-layer validation system
│   │   ├── metrics.py                # Performance metrics (LSM focus)
│   │   ├── position_sizing.py        # Ralph Vince LSM implementation
│   │   ├── optimization.py           # Parameter optimization
│   │   ├── cache/                    # Persistent result caching
│   │   │   ├── __init__.py           # Cache module exports
│   │   │   ├── strategy_cache.py     # Main caching engine
│   │   │   ├── fingerprint.py        # Strategy fingerprinting
│   │   │   ├── serialization.py      # Pickle + JSON serialization
│   │   │   └── cache_manager.py      # Cache lifecycle management
│   │   └── result_types/             # Typed result objects
│   │       ├── backtest_results.py
│   │       ├── metrics_results.py
│   │       ├── optimization_results.py
│   │       ├── position_sizing_results.py
│   │       └── tester_results.py
│   │
│   ├── analysis/                      # Market analysis modules
│   │   ├── __init__.py
│   │   ├── regime_detection.py       # HMM regime detection
│   │   ├── features.py               # Feature engineering
│   │   ├── persistence_analysis.py   # Regime transition analysis
│   │   ├── seasonality_analysis.py   # Seasonal patterns
│   │   ├── statistical_validation.py # Statistical validation
│   │   └── cross_timeframe.py        # Multi-timeframe analysis
│   │
│   ├── simulation/                    # Statistical simulation
│   │   ├── __init__.py
│   │   ├── bootstrap_engine.py       # Bootstrap testing
│   │   ├── romano_wolf.py           # FWER control
│   │   ├── monte_carlo_engine.py    # Monte Carlo simulation
│   │   ├── advanced_optimization.py # GPU acceleration
│   │   ├── autocorr_detection.py    # Autocorrelation detection
│   │   ├── confidence_intervals.py  # Statistical intervals
│   │   ├── hypothesis_families.py   # Hypothesis testing
│   │   ├── multiple_testing.py      # Multiple testing correction
│   │   ├── statistical_tests.py     # Core statistical tests
│   │   └── westfall_young.py        # Westfall-Young procedure
│   │
│   └── visualization/                 # Visualization and reporting
│       ├── __init__.py
│       ├── charts/                   # Chart factories
│       │   ├── __init__.py
│       │   ├── metrics_charts.py     # Performance charts
│       │   └── regime_charts.py      # Regime analysis charts
│       ├── generators/               # HTML report generators
│       │   ├── __init__.py
│       │   ├── base_generator.py     # Base Jinja2 generator
│       │   ├── strategy_generator.py # Strategy reports
│       │   ├── regime_generator.py   # Regime reports
│       │   └── comparison_generator.py # Multi-strategy comparison reports
│       ├── templates/                # Jinja2 HTML templates
│       │   ├── base.html            # Base template
│       │   ├── strategy_report.html # Strategy analysis
│       │   ├── regime_analysis.html # Regime analysis
│       │   └── custom_demo.html     # Demo template
│       ├── static/css/              # CSS styling
│       │   └── trading.css          # Main stylesheet
│       ├── core/                    # Core visualization utilities
│       │   ├── __init__.py
│       │   ├── chart_factory.py     # Chart creation utilities
│       │   └── export_utils.py      # Export utilities
│       └── reports/                 # Report utilities
│           └── __init__.py
│
├── examples/                          # Usage examples and demos
│   ├── README_regime_analysis.md     # Regime analysis documentation
│   ├── phase2_lsm_validation.py      # LSM validation example
│   ├── phase3_position_sizing_validation.py
│   ├── phase3_usage_example.py       # Basic strategy example
│   ├── phase4_optimization_example.py
│   ├── phase5_enhanced_validation.py # Complete validation workflow
│   ├── phase5_robustness_validation.py
│   ├── phase6_1_bootstrap_example.py
│   ├── phase6_2_romano_wolf_example.py # Statistical validation
│   ├── phase7_1_simple_test.py
│   ├── phase7_1_statn_example.py     # Comprehensive demo
│   ├── phase7_2_simple_test.py
│   ├── phase7_2_statistical_validation.py
│   ├── phase7_3_comprehensive_seasonality.py
│   ├── phase7_3_simple_test.py
│   ├── integrated_analysis_example.py # Complete analysis workflow
│   ├── regime_hmm_integrated_strategy.py # Regime-based strategy
│   └── cross_timeframe_example.py
│
├── tests/                            # Test suites
│   ├── integration/                  # Integration tests
│   │   ├── test_bootstrap_statistical_validation.py
│   │   ├── test_comprehensive_robustness_pipeline.py
│   │   ├── test_hmm_regime_statistical_integration.py
│   │   ├── test_integrated_analysis_workflow.py
│   │   ├── test_lsm_position_sizing_validation.py
│   │   ├── test_regime_analysis_template.py
│   │   └── test_romano_wolf_fwer_control.py
│   └── unit/                         # Unit tests
│       ├── test_advanced_methods.py
│       ├── test_backtest.py
│       ├── test_data_fetcher.py
│       ├── test_metrics_lsm.py
│       ├── test_optimization.py
│       ├── test_preprocessing.py
│       ├── test_simulation.py
│       ├── test_strategies.py
│       └── test_tester_core.py
│
├── docs/                             # Documentation
│   ├── MINIMUM_SAMPLE_SIZE_VALIDATIONS.md
│   ├── backtesting-and-metrics.mdc
│   ├── data-and-preprocessing.mdc
│   ├── development-phases.mdc
│   ├── general.mdc
│   ├── hmm-regime-detection.mdc
│   ├── position-sizing.mdc
│   ├── project-overview.mdc
│   ├── project-structure.mdc
│   ├── validation-and-testing.mdc
│   └── visualization-module-implementation-plan.md
│
├── research/                         # Research notes and analysis
│   ├── EDGE-bid-ask-spread-estimator.mdc
│   ├── analysis-module-review.mdc
│   ├── phase7-dev-plan.mdc
│   └── visualization_of_results.md
│
├── tools/                            # Cache management utilities
│   ├── cache_inspector.py           # Inspect cached results
│   ├── cache_cleaner.py             # Clean old/invalid caches
│   └── cache_migrator.py            # Version migration tools
├── test_regime_template_visual.py   # Visual testing script
└── test_gpu_vs_cpu_performance.py  # Performance testing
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
