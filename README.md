# Trading Factory - Advanced Algorithmic Trading Library

A comprehensive modular algorithmic trading library implementing sophisticated statistical validation, regime analysis, position sizing, and backtesting capabilities with **persistent result caching** for performance optimization.

## 🎯 Current Status: Production Ready

✅ **Core Infrastructure**: Complete data pipeline, backtesting, and strategy framework  
✅ **Statistical Analysis**: Advanced LSM position sizing with empirical distributions  
✅ **Validation Framework**: 5-layer validation system with walk-forward testing  
✅ **Statistical Testing**: Bootstrap engines, Romano-Wolf FWER, multiple testing procedures  
✅ **Regime Analysis**: HMM-based regime detection with statistical validation  
✅ **Visualization**: Comprehensive HTML report generation with interactive charts  
✅ **Performance Optimization**: Persistent caching system for computation-heavy operations  
✅ **Cache Management**: CLI tools for cache inspection and maintenance  

## 🚀 Key Features

### 🔥 **NEW: Persistent Result Caching System**
- **Automatic Caching**: Computation-heavy validation phases cached automatically
- **Intelligent Fingerprinting**: Strategy configurations uniquely identified for cache reuse
- **Significant Performance Gains**: 50-90% reduction in repeat validation times
- **CLI Management Tools**: Interactive cache inspection and cleanup utilities
- **Production Ready**: Comprehensive testing with 19+ tests covering all functionality

### 📊 **Advanced Statistical Validation**
- **5-Layer Validation Framework**: In-sample → Permutation → Walk-forward → Robustness → Position sizing
- **Bootstrap Statistical Testing**: Distribution-free testing with autocorrelation detection
- **Multiple Testing Control**: Romano-Wolf FWER and Benjamini-Hochberg FDR procedures
- **Westfall-Young Procedures**: Enhanced FWER control with 20-30% more power
- **Adaptive FDR Control**: Dynamic π₀ estimation for large hypothesis sets

### 🎯 **Position Sizing & Risk Management**
- **Leverage Space Model (LSM)**: Ralph Vince's empirical distribution-based position sizing
- **K-means Clustering**: Realistic scenario modeling from percentage returns
- **Walk-Forward Integration**: Dynamic position sizing with no look-ahead bias
- **Multi-Asset Optimization**: Portfolio-level position sizing with genetic algorithms
- **Risk Constraints**: CAR25 and MaxDD thresholds with ruin risk analysis

### 🔄 **Regime Detection & Analysis**
- **HMM-Based Detection**: Hidden Markov Models for market regime identification
- **Statistical Validation**: Regime persistence testing with significance analysis
- **Cross-Timeframe Analysis**: Multi-timeframe regime consistency validation
- **Seasonality Patterns**: Monthly/quarterly regime transition analysis
- **Feature Engineering**: Technical indicators and market structure features

### 📊 **Backtesting & Data Management**
- **Multi-Source Data Pipeline**: Alpha Vantage, Tiingo, Yahoo Finance, CCXT integration
- **Advanced Preprocessing**: Automatic log/price space conversion for 100x faster permutation testing
- **Vectorized Backtesting**: High-performance backtesting with integrated transaction costs
- **Type-Safe Strategy Framework**: Abstract base classes with comprehensive parameter validation

### 📈 **Visualization & Reporting**
- **Interactive HTML Reports**: Strategy analysis with performance metrics and charts
- **Regime Analysis Dashboards**: Comprehensive regime transition and persistence visualization
- **Comparison Reports**: Multi-strategy performance comparison with statistical significance
- **Chart Factories**: Reusable chart generation for metrics, drawdowns, and regime plots

## 📦 Installation

```bash
git clone <repository-url>
cd tfactory
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 🚀 Quick Start: Complete Strategy Validation with Caching

```python
from src.core.tester import TesterCore, WalkForwardConfig, PositionSizingConfig
from src.core.strategies import MovingAverageCrossStrategy
from src.preprocessing import OHLCData
from src.core.data_fetcher import DataFetcher
import pandas as pd

# 1. Fetch market data
data_fetcher = DataFetcher()
df = data_fetcher.get_historical("AAPL", "2020-01-01", "2024-01-01")
ohlc_data = OHLCData(df, symbol="AAPL", timeframe="1d")

# 2. Define strategy parameters
param_grid = {
    'fast_window': [10, 20],
    'slow_window': [50, 100]
}

# 3. Configure validation with caching enabled
config = WalkForwardConfig(
    train_size=150,
    step_size=80,
    n_permutations=1000,
    enable_persistent_cache=True,  # Enable automatic caching
    cache_dir="cache"
)

sizing_config = PositionSizingConfig(
    min_trades_for_sizing=30,
    n_clusters=10,
    optimization_method="genetic"
)

# 4. Initialize comprehensive tester
tester = TesterCore(
    strategy_class=MovingAverageCrossStrategy,
    param_grid=param_grid,
    data=ohlc_data,
    config=config,
    sizing_config=sizing_config
)

# 5. Run complete validation (results cached for future runs)
results = tester.run_comprehensive_validation(
    apply_position_sizing=True,
    run_permutation_tests=True,
    run_monkey_test=False
)

# 6. Analyze results
print(f"Strategy Assessment: {results.deployment_ready}")
print(f"Layers Passed: {results.layers_passed}/{results.total_layers}")
print(f"In-Sample Permutation P-value: {results.in_sample_permutation_test.p_value:.4f}")

if results.position_sizing_results:
    print(f"Optimal f: {results.position_sizing_results.optimal_f:.3f}")
    print(f"LSM Performance: {results.position_sizing_results.lsm_value:.4f}")
```

## 🛠️ Cache Management Tools

### Interactive Cache Inspector
```bash
# Explore cache contents and health
python cache/tools/cache_inspector.py

# Use custom cache directory
python cache/tools/cache_inspector.py /path/to/cache
```

### Automated Cache Cleanup
```bash
# Clean entries older than 7 days
python cache/tools/cache_cleaner.py --max-age-days 7

# Dry run to preview changes
python cache/tools/cache_cleaner.py --dry-run

# Emergency full cleanup (removes everything)
python cache/tools/cache_cleaner.py --full-clean

# Repair cache integrity issues
python cache/tools/cache_cleaner.py --repair
```

## 📊 Advanced Example: Multi-Strategy Portfolio with Regime Analysis

```python
from src.analysis import RegimeDetector, RegimeConfig
from src.visualization.generators import RegimeAnalysisGenerator

# 1. Perform regime analysis
regime_config = RegimeConfig(
    n_components=3,
    covariance_type='full',
    n_init=10,
    random_state=42
)

detector = RegimeDetector(config=regime_config)
regime_results = detector.analyze_regimes(ohlc_data)

# 2. Generate regime analysis report
generator = RegimeAnalysisGenerator()
report_html = generator.generate_report(
    regime_results=regime_results,
    title="AAPL Regime Analysis",
    output_file="regime_analysis_report.html"
)

# 3. Run validation for each regime period
regime_validation_results = {}

for regime_id, periods in regime_results.regime_periods.items():
    print(f"\nValidating strategies for Regime {regime_id}...")
    
    # Filter data for this regime
    regime_data = ohlc_data.filter_by_dates(periods['start_dates'], periods['end_dates'])
    
    # Run validation (results automatically cached)
    regime_tester = TesterCore(
        strategy_class=MovingAverageCrossStrategy,
        param_grid=param_grid,
        data=regime_data,
        config=config,
        sizing_config=sizing_config
    )
    
    regime_results = regime_tester.run_comprehensive_validation()
    regime_validation_results[regime_id] = regime_results
    
    print(f"Regime {regime_id} - Layers Passed: {regime_results.layers_passed}")

# 4. Compare regime-specific performance
for regime_id, results in regime_validation_results.items():
    is_significant = results.in_sample_permutation_test.p_value < 0.05
    print(f"Regime {regime_id}: {'✅ Significant' if is_significant else '❌ Not significant'}")
```

## 🏗️ System Architecture

```
tfactory/
├── src/                                    # Core library
│   ├── core/                              # Core trading components
│   │   ├── tester.py                      # 5-layer validation framework
│   │   ├── strategies.py                  # Strategy base classes
│   │   ├── backtest.py                    # Vectorized backtesting engine
│   │   ├── data_fetcher.py               # Multi-source data pipeline
│   │   ├── metrics.py                     # LSM performance metrics
│   │   ├── position_sizing.py            # Empirical distribution position sizing
│   │   ├── optimization.py               # Parameter optimization
│   │   └── cache/                         # Persistent caching system
│   │       ├── strategy_cache.py          # Main caching engine
│   │       ├── fingerprint.py             # Strategy fingerprinting
│   │       ├── serialization.py           # Pickle + JSON serialization
│   │       └── cache_manager.py           # Cache lifecycle management
│   ├── analysis/                          # Market analysis modules
│   │   ├── regime_detection.py           # HMM regime detection
│   │   ├── statistical_validation.py     # Statistical testing
│   │   ├── persistence_analysis.py       # Regime persistence testing
│   │   └── seasonality_analysis.py       # Seasonal pattern analysis
│   ├── simulation/                        # Statistical simulation
│   │   ├── bootstrap_engine.py           # Bootstrap testing
│   │   ├── romano_wolf.py                # Multiple testing procedures
│   │   ├── monte_carlo_engine.py         # Monte Carlo simulation
│   │   └── statistical_tests.py          # Core statistical tests
│   ├── visualization/                     # Visualization and reporting
│   │   ├── generators/                   # HTML report generators
│   │   ├── charts/                       # Chart factories
│   │   └── templates/                    # Jinja2 templates
│   └── preprocessing.py                   # Data preprocessing pipeline
├── cache/                                 # Persistent cache storage
│   └── tools/                            # Cache management CLI tools
│       ├── cache_inspector.py            # Interactive cache exploration
│       ├── cache_cleaner.py              # Cache cleanup utilities
│       └── README.md                     # Tools documentation
├── examples/                             # Comprehensive usage examples
├── tests/                                # Test suites (19+ tests)
│   ├── integration/                      # Integration tests
│   └── unit/                            # Unit tests
└── docs/                                 # Technical documentation
```

## 🔬 Performance Optimization Features

### Persistent Caching System
- **Computation-Heavy Phase Caching**: Automatic caching of validation phases requiring permutations
- **Intelligent Cache Keys**: Unique fingerprints based on strategy, parameters, data, and configuration
- **Hybrid Storage**: Fast pickle files + human-readable JSON summaries
- **Cache Integrity**: Automatic validation and repair of cache consistency
- **Performance Gains**: 50-90% reduction in repeat validation execution times

### Optimization Techniques
- **Log Space Processing**: 100x faster permutation testing through log return calculations
- **Vectorized Operations**: NumPy/Pandas optimized computations throughout
- **Intelligent Caching**: In-memory caching for optimization and backtesting results
- **GPU Acceleration**: Optional GPU support for bootstrap and Monte Carlo simulations
- **Parallel Processing**: Multi-threading for independent validation phases

## 📈 Statistical Framework Highlights

### Multiple Testing Procedures
- **Romano-Wolf Step-Down**: Conservative FWER control for 2-10 strategies
- **Westfall-Young Procedures**: Enhanced power with correlation-aware resampling
- **Adaptive FDR Control**: Dynamic π₀ estimation for large hypothesis sets
- **Benjamini-Hochberg**: Liberal FDR control for discovery-oriented testing

### Position Sizing Mathematics
```
GHPR(f₁, .., fₙ) = ∏ₖ₌₁ⁿ HPR(f₁, .., fₙ)ₖ^probₖ

Where:
- probₖ = ∏ᵢ P_i (joint probability from empirical distributions)
- P_i = (trades in cluster i) / (total trades) from K-means clustering
- HPR(f₁, .., fₙ)ₖ = 1 + ∑ᵢ fᵢ × (percentage_return_iₖ / largest_percentage_loss_i)
- Each HPR raised to the power of its empirical probability
```

## 🧪 Testing & Validation

```bash
# Run complete test suite
pytest tests/ -v

# Run integration tests
pytest tests/integration/ -v

# Test caching system specifically
pytest tests/integration/test_persistent_cache_integration.py -v

# Run with coverage
pytest --cov=src/ tests/
```

## 📚 Examples & Documentation

### Comprehensive Examples
- **`examples/phase7_1_statn_example.py`**: Complete validation workflow demonstration
- **`examples/integrated_analysis_example.py`**: Multi-strategy analysis with regime detection
- **`examples/regime_hmm_integrated_strategy.py`**: Regime-aware strategy validation

### Technical Documentation
- **`docs/project-overview.mdc`**: Complete system architecture and design
- **`docs/persistent-caching-implementation-plan.md`**: Caching system implementation details
- **`cache/tools/README.md`**: Cache management tools documentation

## 🔧 Configuration Options

### Validation Configuration
```python
config = WalkForwardConfig(
    train_size=150,              # In-sample training period
    step_size=80,                # Walk-forward step size
    window_type=WindowType.INCREMENTAL,  # Window expansion type
    n_permutations=1000,         # Permutation test samples
    enable_persistent_cache=True, # Enable result caching
    cache_dir="cache"           # Cache storage directory
)
```

### Position Sizing Configuration
```python
sizing_config = PositionSizingConfig(
    min_trades_for_sizing=30,    # Minimum trades for reliable sizing
    n_clusters=10,               # K-means clusters for scenarios
    max_dd_threshold=0.15,       # Maximum drawdown constraint
    optimization_method="genetic" # Optimization algorithm
)
```

## 🚀 Recent Updates

### Version 2.0 - Persistent Caching System
- ✅ **Automatic Result Caching**: Computation-heavy phases cached transparently
- ✅ **CLI Management Tools**: Interactive inspection and cleanup utilities  
- ✅ **Performance Optimization**: 50-90% faster repeat validations
- ✅ **Production Ready**: Comprehensive testing and error handling

### Advanced Features
- ✅ **Regime Analysis Integration**: HMM-based market regime detection
- ✅ **Visualization System**: Interactive HTML reports with charts
- ✅ **Multi-Source Data Pipeline**: Robust data acquisition and reconciliation
- ✅ **Statistical Validation**: Advanced multiple testing procedures

## 📊 Performance Metrics

The library implements comprehensive performance analysis:
- **Returns**: Geometric mean, excess returns, risk-adjusted returns
- **Risk**: Maximum drawdown, RoMaD, volatility, downside deviation  
- **Ratios**: Sharpe, Sortino, Calmar, Vince Preference Score
- **Statistical**: Profit factor, win rate, average win/loss, trade statistics
- **Position Sizing**: LSM-specific metrics with empirical probability weighting

## 🤝 Contributing

The library is production-ready with comprehensive testing and documentation. Current focus areas:

1. **Advanced Analytics**: Machine learning integration for regime detection
2. **Performance Optimization**: Further GPU acceleration and distributed computing
3. **Extended Visualization**: Additional chart types and interactive dashboards
4. **Strategy Library**: Pre-built strategy implementations and parameter sets

## ⚖️ License

[Add your license here]

---

**Trading Factory** provides institutional-grade algorithmic trading capabilities with advanced statistical validation, intelligent caching, and comprehensive analysis tools for systematic trading strategy development and validation.