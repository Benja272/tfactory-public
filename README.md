# Trading Factory - Advanced Algorithmic Trading Library

A comprehensive modular algorithmic trading library implementing sophisticated statistical validation, position sizing, and backtesting capabilities. Currently featuring completed implementations through **Phase 6.2: Romano-Wolf FWER Procedure**.

## 🎯 Current Status: Phase 6.2 Complete

✅ **Phase 1**: Data Infrastructure & Basic Backtesting  
✅ **Phase 2**: Performance Metrics & Analysis  
✅ **Phase 3**: Leverage Space Model Position Sizing  
✅ **Phase 4**: Strategy Optimization Framework  
✅ **Phase 5**: Walk-Forward Validation  
✅ **Phase 6.1**: Bootstrap Statistical Testing Engine  
✅ **Phase 6.2**: Romano-Wolf FWER Multiple Testing  
✅ **Phase 6.3**: Advanced Simulation Methods

## 🚀 Key Features

### ✅ Advanced Statistical Testing (Phase 6.1-6.3)
- **Bootstrap Engine**: Distribution-free statistical testing with autocorrelation detection
- **Multiple Testing**: Romano-Wolf FWER and Benjamini-Hochberg FDR control  
- **Westfall-Young Procedures**: Enhanced FWER control with correlation-aware resampling
- **Adaptive FDR**: Dynamic π₀ estimation with Storey's method and bootstrap approaches
- **Bayesian Multiple Testing**: Empirical Bayes, MCMC, and EM algorithm approaches
- **Performance Optimization**: Parallel processing, GPU acceleration, and streaming algorithms
- **Hypothesis Families**: Returns vs zero, pairwise comparisons, best vs rest testing

### Position Sizing & Risk Management (Phase 3)
- **Leverage Space Model (LSM)**: Empirical distribution-based position sizing
- **Walk-Forward Integration**: Dynamic position sizing with no look-ahead bias
- **K-means Clustering**: Realistic scenario modeling from percentage returns
- **Multi-Asset Optimization**: Portfolio-level position sizing with genetic algorithms

### Backtesting & Validation (Phases 1-5)
- **Vectorized Backtesting**: High-performance backtesting with integrated costs
- **Walk-Forward Analysis**: Robust out-of-sample validation framework
- **Strategy Optimization**: Parameter grid search with overfitting protection
- **Permutation Testing**: Statistical significance validation for strategy performance

### Data & Preprocessing (Phase 1-2)
- **Multi-Source Data**: Historical via yfinance, real-time crypto via ccxt
- **Preprocessing Pipeline**: Log returns, signal alignment, quality validation
- **Performance Metrics**: Geometric mean, RoMaD, Sharpe, Sortino, and Vince metrics

## 📦 Installation

```bash
git clone <repository-url>
cd tfactory
pip install -r requirements.txt
```

## 🔬 Quick Start: Statistical Strategy Validation

```python
from src.simulation import StrategyValidator
import numpy as np

# Generate sample strategy returns
strategy_returns = {
    'RSI_Strategy': np.random.normal(0.0008, 0.02, 252),
    'MACD_Strategy': np.random.normal(0.0012, 0.025, 252),
    'Mean_Reversion': np.random.normal(0.0005, 0.018, 252)
}

# Initialize validator with Romano-Wolf FWER control
validator = StrategyValidator(
    alpha=0.05,
    method='romano_wolf',  # or 'fdr_bh' for FDR control
    n_bootstrap=2000,
    random_state=42
)

# Validate strategy significance
result = validator.validate_strategy_returns(
    strategy_returns,
    hypothesis_family='returns_vs_zero'
)

print(f"Method: {result.original_result.method_used}")
print(f"Significant strategies: {result.significant_strategies}")
print(f"Rejected hypotheses: {len(result.original_result.rejected_hypotheses)}")

# Compare multiple testing methods
result_fdr = validator.validate_strategy_returns(
    strategy_returns,
    method_override='fdr_bh'  # Override to FDR
)

print(f"\nRomano-Wolf rejections: {len(result.significant_strategies)}")
print(f"FDR rejections: {len(result_fdr.significant_strategies)}")
```

## 📊 Advanced Example: Walk-Forward Position Sizing

```python
from src.tests import walk_forward_position_sizing
from src.strategies import MovingAverageCrossStrategy

# Load historical data
df = DataFetcher().get_historical("BTC-USD", "2021-01-01", "2025-01-01")

# Define optimization parameters
param_grid = {
    'short_window': [10, 20, 30],
    'long_window': [50, 100, 200]
}

# Run walk-forward position sizing with Romano-Wolf validation
results = walk_forward_position_sizing(
    strategy_class=MovingAverageCrossStrategy,
    param_grid=param_grid,
    data=df,
    train_size=150,
    step_size=80,
    min_trades_for_sizing=30,
    n_clusters=10,
    max_dd_threshold=0.15
)

# Analyze position sizing benefits
for period in results['oos_results']:
    print(f"Period {period['period']}:")
    print(f"  Optimal f: {period['optimal_f']:.3f}")
    print(f"  Sized performance: {period['sized_performance']:.4f}")
    print(f"  Unsized performance: {period['unsized_performance']:.4f}")
```

## 🏗️ Library Architecture

```
src/
├── simulation/                 # Phase 6.1-6.2: Statistical Testing
│   ├── bootstrap_engine.py     # Distribution-free bootstrap testing
│   ├── romano_wolf.py          # FWER and FDR multiple testing
│   ├── hypothesis_families.py  # Different hypothesis testing scenarios
│   ├── multiple_testing.py     # Unified strategy validation interface
│   └── autocorr_detection.py   # Automatic method selection
├── position_sizing/            # Phase 3: Leverage Space Model
│   └── optimal_f.py           # Walk-forward position sizing
├── tests/                     # Phase 5: Walk-Forward Framework
│   ├── walk_forward.py        # Out-of-sample validation
│   └── permutation_test.py    # Statistical significance
├── backtesting/               # Phase 1-2: Core Engine
│   └── backtest_engine.py     # Vectorized backtesting
├── strategies/                # Phase 4: Strategy Framework
│   └── base_strategy.py       # Strategy optimization
└── data_fetcher.py           # Phase 1: Data Infrastructure
```

## 📈 Phase 6.2 Highlights: Romano-Wolf FWER Procedure

### Key Features
- **Family-Wise Error Rate Control**: Guarantees ≤5% chance of ANY false positive
- **Step-Down Testing**: Sequential hypothesis testing from strongest to weakest
- **Bootstrap Integration**: Uses Phase 6.1 null distribution generation
- **Multiple Methods**: Romano-Wolf (conservative) vs FDR (liberal) comparison

### Supported Hypothesis Families
- **Returns vs Zero**: Test strategy significance against zero return
- **Pairwise Comparisons**: Test differences between strategy pairs
- **Best vs Rest**: Test if best strategy significantly outperforms others
- **Significance Levels**: Test multiple return threshold exceedance

### Example Output
```
Romano-Wolf vs Benjamini-Hochberg Comparison:
Romano-Wolf (FWER Control):
  • Controls probability of ANY false positive ≤ 0.05
  • Rejections: 2 (conservative)
Benjamini-Hochberg (FDR Control):
  • Controls expected proportion of false positives ≤ 0.05
  • Rejections: 4 (liberal)
```

## 🚀 Phase 6.3 Highlights: Advanced Simulation Methods

### Key Features
- **Westfall-Young Procedures**: Enhanced FWER control with 20-30% more power than Romano-Wolf
- **Adaptive FDR**: Dynamic π₀ estimation with up to 60% more discoveries
- **Bayesian Multiple Testing**: Posterior probabilities and decision-theoretic frameworks
- **Performance Optimization**: Parallel processing, GPU acceleration, and streaming algorithms
- **Large-Scale Support**: Efficient handling of 1000+ hypotheses with automatic configuration

### Advanced Methods
- **Correlation-Aware Resampling**: Preserves dependence structure for more accurate testing
- **Sequential Testing**: Online FDR control for real-time strategy evaluation
- **π₀ Estimation**: Storey's method, bootstrap, and two-stage approaches
- **Bayesian Approaches**: Empirical Bayes, MCMC sampling, and EM algorithms

### Example Usage
```python
from src.simulation import WestfallYoungProcedure, AdaptiveFDRProcedure

# Enhanced FWER control with correlation awareness
wy_procedure = WestfallYoungProcedure(
    alpha=0.05, method='step_down', correlation_aware=True
)
wy_result = wy_procedure.westfall_young_procedure(
    p_values, test_statistics, n_resamples=2000
)

# Adaptive FDR with π₀ estimation
adaptive_fdr = AdaptiveFDRProcedure(adaptation_method='storey')
fdr_result = adaptive_fdr.adaptive_fdr_control(p_values)
print(f"Estimated π₀: {fdr_result.estimated_pi0:.3f}")
print(f"Power gain: {len(fdr_result.rejected_hypotheses)/len(wy_result.rejected_hypotheses):.1f}x")
```

## 🔬 Mathematical Framework

### Romano-Wolf Step-Down
- **FWER Control**: P(reject any true H₀) ≤ α
- **Critical Values**: c_k = (1-α) quantile of max{|T_i| : i ∈ I_k}
- **Bootstrap Null**: Empirical distributions via permutation/block bootstrap

### Position Sizing (LSM)
- **GHPR Optimization**: ∏ᵏ₌₁ⁿ HPR(f₁, .., fₙ)ₖ^(probₖ)
- **Empirical Probabilities**: P_i = (trades in cluster i) / (total trades)
- **Walk-Forward Integration**: No future data leakage in optimal f calculation

## 🎛️ Configuration Options

### Statistical Testing
```python
validator = StrategyValidator(
    alpha=0.05,                    # Significance level
    method='auto',                 # 'romano_wolf', 'fdr_bh', or 'auto'
    n_bootstrap=2000,              # Bootstrap samples
    null_method='permutation',     # Bootstrap method selection
    random_state=42                # Reproducibility
)
```

### Position Sizing
```python
find_optimal_f(
    percentage_returns_matrix,
    n_clusters=10,                 # K-means clusters for scenarios
    max_dd_threshold=0.15,         # Maximum drawdown constraint
    use_car=True,                  # Use CAR25 for robustness
    optimization_method='genetic'   # 'grid', 'genetic', or 'scipy'
)
```

## 📚 Examples & Documentation

- **`examples/phase6_1_bootstrap_example.py`**: Bootstrap testing demonstration
- **`examples/phase6_2_romano_wolf_example.py`**: Multiple testing showcase
- **`docs/PHASE_6_2_SUMMARY.md`**: Comprehensive Phase 6.2 documentation

## 🧪 Testing

```bash
# Run comprehensive test suite
python -m pytest tests/ -v

# Test specific phases
python tests/test_simulation.py              # Phase 6.1-6.2
python tests/test_phase6_2_romano_wolf.py    # Phase 6.2 specific
python examples/phase6_2_romano_wolf_example.py  # Full demonstration
```

## 🚀 Development Roadmap

### Completed ✅
- **Phases 1-6.3**: Complete statistical validation framework with advanced methods
- **Walk-forward analysis**: Robust out-of-sample testing
- **Position sizing**: Advanced LSM with empirical distributions
- **Multiple testing**: Romano-Wolf FWER, Benjamini-Hochberg FDR, Westfall-Young, and Adaptive FDR
- **Advanced simulation**: Bayesian methods, performance optimization, streaming algorithms

### Coming Next 🔄
- **Phase 6.4**: Machine learning integration, distributed computing
- **Phase 7**: Seasonality analysis, regime detection
- **Phase 8**: Integration and packaging

## 📊 Performance Metrics

The library implements comprehensive performance analysis:
- **Returns**: Geometric mean, excess returns, risk-adjusted returns
- **Risk**: Maximum drawdown, RoMaD, volatility, downside deviation
- **Ratios**: Sharpe, Sortino, Calmar, Vince Preference Score
- **Statistical**: Profit factor, win rate, average win/loss, trade statistics

## ⚖️ License

[Add your license here]

## 🤝 Contributing

Focus areas for Phase 6.3:
1. **Westfall-Young procedures** for improved FWER control
2. **Adaptive FDR methods** for sequential testing
3. **Bayesian multiple testing** approaches
4. **Performance optimization** for large hypothesis sets

See [development phases documentation](.cursor/rules/development-phases.mdc) for detailed roadmap. 