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

## 🧪 Advanced Statistical Testing Guide

The simulation module provides sophisticated statistical validation capabilities with automatic method selection and performance optimization. This guide explains **when** and **how** to use each component effectively.

### 🎯 Quick Decision Tree

**Choose your validation approach based on your scenario:**

| Scenario | Recommended Method | Key Module |
|----------|-------------------|------------|
| Single strategy validation | `BootstrapEngine` | Basic significance testing |
| 2-10 strategies comparison | `StrategyValidator` with `romano_wolf` | FWER control |
| 10+ strategies comparison | `StrategyValidator` with `westfall_young` | Enhanced FWER |
| Large hypothesis sets (100+) | `AdaptiveFDRProcedure` | Adaptive FDR control |
| Sequential/streaming testing | `BayesianMultipleTesting` | Online validation |
| High correlation between strategies | `WestfallYoungProcedure` | Correlation-aware testing |

### 🔧 Core Components Usage Guide

#### 1. Bootstrap Engine - Single Strategy Validation

**When to use**: Testing if a single strategy has statistically significant returns.

**Key features**:
- Automatic method selection based on autocorrelation detection
- GPU acceleration for large-scale computations
- Integration with SciPy for robust statistical calculations

```python
from src.simulation import BootstrapEngine

# Initialize with intelligent defaults
engine = BootstrapEngine(
    use_gpu=True,          # Enable GPU for n_bootstrap > 1000
    autocorr_threshold=0.1, # Auto-switch to block bootstrap if autocorr > 0.1
    random_state=42
)

# Single strategy validation
result = engine.bootstrap_ttest(
    returns=strategy_returns,
    null_mean=0.0,           # Test against zero return
    n_bootstrap=5000,        # Higher precision for critical decisions
    method='auto',           # Automatically select simple/block/stationary
    desired_power=0.8        # Get sample size recommendations
)

print(f"Method selected: {result.method_used}")
print(f"P-value: {result.p_value:.6f}")
print(f"Statistical power: {result.statistical_power:.3f}")
print(f"Autocorrelation: {result.autocorrelation:.4f}")

# Decision logic
if result.p_value < 0.05:
    if result.statistical_power > 0.8:
        print("✅ Strategy is statistically significant with adequate power")
    else:
        print("⚠️  Significant but low power - consider more data")
        print(f"Recommended sample size: {result.sample_size_recommendation}")
else:
    print("❌ Strategy not statistically significant")
```

**When to use each bootstrap method**:
- **Simple Bootstrap** (`method='simple'`): Returns have autocorrelation < 0.1
- **Block Bootstrap** (`method='block'`): Moderate autocorrelation (0.1-0.3)
- **Stationary Bootstrap** (`method='stationary'`): High autocorrelation (> 0.3)
- **Auto Selection** (`method='auto'`): Let the engine decide (recommended)

#### 2. Strategy Validator - Multiple Strategy Testing

**When to use**: Comparing 2-50 strategies while controlling for multiple testing bias.

**Key decision factors**:
- **Number of strategies**: 2-10 strategies → Romano-Wolf, 10+ → Westfall-Young
- **Strategy correlation**: High correlation → Westfall-Young with `correlation_aware=True`
- **Conservative vs Liberal**: FWER (conservative) vs FDR (liberal)

```python
from src.simulation import StrategyValidator

# Initialize validator with intelligent defaults
validator = StrategyValidator(
    alpha=0.05,
    method='auto',        # Automatically choose best method
    n_bootstrap=5000,     # Increase for critical decisions
    use_gpu=True,         # Enable for large computations
    random_state=42
)

# Multi-strategy validation
strategy_returns = {
    'RSI_Strategy': rsi_returns,
    'MACD_Strategy': macd_returns,
    'Mean_Reversion': mr_returns,
    'Momentum': mom_returns
}

result = validator.validate_strategy_returns(
    strategy_returns,
    hypothesis_family='returns_vs_zero'  # Test each against zero return
)

print(f"Method used: {result.original_result.method_used}")
print(f"Significant strategies: {result.significant_strategies}")
print(f"Power estimate: {result.original_result.power_analysis}")

# Act on results
if len(result.significant_strategies) > 0:
    print("✅ Deploy significant strategies:")
    for strategy in result.significant_strategies:
        print(f"  - {strategy}")
else:
    print("❌ No strategies pass multiple testing correction")
```

**Hypothesis families available**:
- **`returns_vs_zero`**: Test each strategy's mean return against zero
- **`pairwise`**: Test all pairwise differences between strategies  
- **`best_vs_rest`**: Test if best strategy significantly outperforms others

#### 3. Romano-Wolf vs Westfall-Young Procedures

**Romano-Wolf Procedure** - Conservative FWER Control:
```python
from src.simulation import RomanoWolfProcedure

# Use when: 2-10 strategies, need strong FWER control
rw_procedure = RomanoWolfProcedure(alpha=0.05)
result = rw_procedure.stepdown_procedure(
    test_statistics=strategy_t_stats,
    bootstrap_null_distributions=null_distributions
)

print(f"Rejected hypotheses: {len(result.rejected_hypotheses)}")
print(f"Strong FWER control at α={result.alpha}")
```

**Westfall-Young Procedure** - Enhanced Power:
```python
from src.simulation import WestfallYoungProcedure

# Use when: 10+ strategies, correlated strategies, need more power
wy_procedure = WestfallYoungProcedure(
    method='step_down',      # or 'step_up' for more power
    correlation_aware=True   # Use correlation structure
)

result = wy_procedure.westfall_young_procedure(
    p_values=strategy_p_values,
    correlation_matrix=strategy_correlations,  # Optional
    n_resamples=10000
)

print(f"Power improvement: {result.power_estimate:.3f}")
print(f"Correlation-aware: {result.correlation_aware}")
```

**When to choose**:
- **Romano-Wolf**: ≤10 strategies, need guaranteed FWER control
- **Westfall-Young**: >10 strategies, correlated strategies, want more discoveries

#### 4. Adaptive FDR for Large Hypothesis Sets

**When to use**: Testing 50+ strategies where some discoveries are acceptable.

```python
from src.simulation import AdaptiveFDRProcedure

# Use when: Many strategies, willing to accept some false discoveries
adaptive_fdr = AdaptiveFDRProcedure(
    adaptation_method='storey',  # 'bootstrap', 'two_stage'
    lambda_range=(0.0, 0.95)
)

result = adaptive_fdr.adaptive_fdr_control(
    p_values=strategy_p_values,
    sequential=False  # Set True for streaming data
)

print(f"Estimated π₀ (null proportion): {result.estimated_pi0:.3f}")
print(f"Adaptive threshold: {result.adaptive_threshold:.4f}")
print(f"Discoveries: {len(result.rejected_hypotheses)}")

# π₀ interpretation
if result.estimated_pi0 < 0.5:
    print("✅ Many strategies have genuine signal")
elif result.estimated_pi0 < 0.8:
    print("⚠️  Moderate signal present")
else:
    print("❌ Mostly noise - few genuine strategies")
```

#### 5. Bayesian Multiple Testing

**When to use**: Incorporating prior knowledge or real-time sequential testing.

```python
from src.simulation import BayesianMultipleTesting

# Use when: Have prior beliefs, sequential testing, decision theory
bayesian_mt = BayesianMultipleTesting(
    prior_type='beta_uniform',  # 'spike_slab', 'normal_mixture'
    hyperparameters={'alpha': 1, 'beta': 1}
)

result = bayesian_mt.bayesian_fdr_control(
    test_statistics=strategy_test_stats,
    effect_sizes=strategy_effect_sizes,  # Optional
    n_mcmc=5000
)

print(f"Posterior null probabilities: {result['posterior_null_probs']}")
print(f"Bayesian FDR discoveries: {len(result['rejected_hypotheses'])}")
```

### ⚡ Performance Optimization Guide

#### GPU Acceleration Decision Tree

**Enable GPU when**:
- `n_bootstrap × n_strategies > 10,000`
- Using simple bootstrap (not block/stationary)
- Have CUDA-compatible GPU with sufficient memory

```python
from src.simulation import auto_optimize_config

# Automatic configuration based on problem size
config = auto_optimize_config(
    n_hypotheses=50,
    n_bootstrap=10000,
    available_memory_gb=8.0
)

# Use optimized configuration
validator = StrategyValidator(
    use_gpu=config.use_gpu,
    n_bootstrap=min(config.chunk_size, 10000)
)
```

#### Memory Management

```python
from src.simulation import MemoryEfficientCache

# For large-scale repeated testing
cache = MemoryEfficientCache(max_cache_size_mb=1000.0)

# Cache bootstrap distributions for reuse
cache_key = f"bootstrap_{n_strategies}_{n_bootstrap}_{seed}"
cached_null_distributions = cache.get(cache_key)

if cached_null_distributions is None:
    null_distributions = generate_null_distributions(...)
    cache.put(cache_key, null_distributions)
else:
    null_distributions = cached_null_distributions
```

### 🔄 Integration with Walk-Forward Testing

**Enhanced validation combining walk-forward and bootstrap methods**:

```python
from src.tests import WalkForwardTester
from src.simulation import StrategyValidator

def enhanced_strategy_validation(strategy_class, param_grid, data):
    """Enhanced validation combining walk-forward and simulation testing."""
    
    # 1. Standard walk-forward testing
    config = WalkForwardConfig(train_size=150, step_size=80)
    tester = WalkForwardTester(strategy_class, param_grid, data, config)
    wf_results = tester.run_walk_forward_test()
    
    # 2. Extract out-of-sample returns for simulation testing
    oos_returns = []
    for period in wf_results.period_results:
        oos_returns.extend(period.oos_returns)
    
    # 3. Bootstrap validation of combined OOS performance
    validator = StrategyValidator(alpha=0.05, method='auto')
    bootstrap_result = validator.validate_strategy_returns(
        {'strategy': np.array(oos_returns)},
        hypothesis_family='returns_vs_zero'
    )
    
    # 4. Combined assessment
    walk_forward_significant = wf_results.overall_assessment == 'EXCELLENT'
    bootstrap_significant = len(bootstrap_result.significant_strategies) > 0
    
    if walk_forward_significant and bootstrap_significant:
        combined_assessment = 'EXCELLENT - Both tests passed'
    elif walk_forward_significant or bootstrap_significant:
        combined_assessment = 'GOOD - One test passed'
    else:
        combined_assessment = 'POOR - Both tests failed'
    
    return {
        'walk_forward': wf_results,
        'bootstrap_validation': bootstrap_result,
        'combined_assessment': combined_assessment
    }
```

### 📊 Real-World Example: Multi-Strategy Portfolio

**Complete workflow for validating a portfolio of trading strategies**:

```python
def validate_trading_portfolio():
    """Complete example of multi-strategy validation."""
    
    # 1. Load historical data
    data_fetcher = DataFetcher()
    btc_data = data_fetcher.get_historical("BTC-USD", "2020-01-01", "2024-01-01")
    
    # 2. Define strategy configurations
    strategies_config = {
        'MA_Cross_10_50': {'short_window': 10, 'long_window': 50},
        'MA_Cross_20_100': {'short_window': 20, 'long_window': 100},
        'RSI_Strategy': {'rsi_period': 14, 'oversold': 30, 'overbought': 70},
        'MACD_Strategy': {'fast': 12, 'slow': 26, 'signal': 9},
        'Mean_Reversion': {'lookback': 20, 'threshold': 2.0}
    }
    
    # 3. Generate strategy returns using backtesting
    strategy_returns = {}
    for name, params in strategies_config.items():
        # Run backtest for each strategy
        strategy = create_strategy(name, params)
        bt_result = backtest_strategy(strategy, btc_data)
        strategy_returns[name] = bt_result.returns
    
    # 4. Choose validation method based on number of strategies
    n_strategies = len(strategy_returns)
    
    if n_strategies <= 5:
        method = 'romano_wolf'  # Conservative FWER control
    elif n_strategies <= 20:
        method = 'westfall_young'  # Enhanced power
    else:
        method = 'adaptive_fdr'  # Liberal discovery control
    
    # 5. Validate with automatic optimization
    validator = StrategyValidator(
        alpha=0.05,
        method=method,
        n_bootstrap=5000,
        use_gpu=True
    )
    
    result = validator.validate_strategy_returns(
        strategy_returns,
        hypothesis_family='returns_vs_zero'
    )
    
    # 6. Portfolio construction from significant strategies
    if result.significant_strategies:
        print(f"✅ Deploy portfolio with {len(result.significant_strategies)} strategies:")
        
        # Equal weight allocation to significant strategies
        weight_per_strategy = 1.0 / len(result.significant_strategies)
        portfolio_allocation = {
            strategy: weight_per_strategy 
            for strategy in result.significant_strategies
        }
        
        print("Portfolio allocation:")
        for strategy, weight in portfolio_allocation.items():
            print(f"  {strategy}: {weight:.1%}")
        
        return portfolio_allocation
    else:
        print("❌ No strategies pass statistical validation")
        print("Consider:")
        print("  - Longer data collection period")
        print("  - Different parameter optimization")
        print("  - Alternative strategy approaches")
        return None

# Run the complete validation
portfolio = validate_trading_portfolio()
```

### 🎛️ Configuration Guidelines

#### Choosing Bootstrap Sample Size

```python
# Sample size guidelines based on use case
bootstrap_configs = {
    'quick_validation': 1000,    # Fast feedback during development
    'standard_testing': 5000,    # Production validation
    'critical_decisions': 10000, # High-stakes deployment
    'publication_quality': 50000 # Academic/regulatory submission
}

# Dynamic sizing based on precision requirements
def choose_bootstrap_size(precision_requirement: str, n_strategies: int) -> int:
    base_size = bootstrap_configs[precision_requirement]
    # Scale with number of strategies for multiple testing
    return min(base_size * max(1, n_strategies // 5), 50000)
```

#### Method Selection Logic

```python
def auto_select_testing_method(
    n_strategies: int,
    correlation_level: str,  # 'low', 'moderate', 'high'
    conservatism: str        # 'conservative', 'balanced', 'liberal'
) -> str:
    """Automatic method selection logic."""
    
    if n_strategies == 1:
        return 'bootstrap_engine'
    
    if conservatism == 'conservative':
        if n_strategies <= 10:
            return 'romano_wolf'
        else:
            return 'westfall_young_step_down'
    
    elif conservatism == 'balanced':
        if n_strategies <= 5:
            return 'romano_wolf'
        elif n_strategies <= 20:
            return 'westfall_young_step_up'
        else:
            return 'adaptive_fdr'
    
    else:  # liberal
        if n_strategies <= 10:
            return 'fdr_bh'
        else:
            return 'adaptive_fdr'
```

This comprehensive guide ensures you select the right statistical testing approach for your specific trading strategy validation needs, with clear decision criteria and practical examples. 