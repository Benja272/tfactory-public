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

## Project Architecture

### Core Library Structure
This is a sophisticated algorithmic trading library implementing Ralph Vince's Leverage Space Model with comprehensive statistical validation. The library is organized into several key modules:

**Core Infrastructure (`src/core/`):**
- `data_fetcher.py` - Data acquisition from yfinance and ccxt APIs
- `preprocessing.py` - Central data management with `OHLCData` and `MultiMarketOHLC` classes (defaults to log space for performance)
- `backtest.py` - Enhanced backtesting engine with dynamic stepping and cost modeling
- `strategies.py` - Strategy framework with abstract `Strategy` base class and concrete implementations
- `tester.py` - Unified testing framework with 5-layer validation system
- `metrics.py` - Performance measurement focused on LSM metrics (HPR, GHPR, RoMaD)
- `position_sizing.py` - Ralph Vince's Leverage Space Model with empirical distribution approach
- `optimization.py` - Strategy parameter optimization

**Analysis Module (`src/analysis/`):**
- `regime_detection.py` - HMM-based regime detection for market regime identification
- `features.py` - Feature engineering for HMM input
- `persistence_analysis.py` - Transition analysis and persistence testing
- `seasonality_analysis.py` - Seasonal pattern analysis
- `statistical_validation.py` - Statistical validation of regime results

**Simulation Module (`src/simulation/`):**
- `bootstrap_engine.py` - Bootstrap statistical testing with autocorrelation detection
- `romano_wolf.py` - Romano-Wolf step-down procedure for FWER control
- `monte_carlo_engine.py` - Monte Carlo simulation for trading-specific permutation testing
- `advanced_optimization.py` - GPU acceleration and parallel processing

### Key Design Patterns

**1. Log Space Optimization:**
- `OHLCData` defaults to log space for 100x faster permutation testing
- Strategies work in price space for simplicity, with automatic conversion

**2. Result Objects Pattern:**
- Strong typing with dedicated result classes (`BacktestResult`, `LSMMetricsResult`, etc.)
- Eliminates dictionary returns for better type safety

**3. Configuration-Driven Design:**
- Configuration classes (`SimulationConfig`, `RegimeConfig`, `FeatureConfig`) for centralized parameter management
- Intelligent defaults with override capabilities

**4. 5-Layer Validation System:**
- In-sample optimization → permutation testing → walk-forward → position sizing → comprehensive analysis
- Intelligent caching for ~50% performance improvement

### Main Entry Points

**Strategy Development:**
- `src/core/strategies.py` - Extend `Strategy` base class for new strategies
- `examples/phase3_usage_example.py` - Basic strategy implementation example

**Validation Framework:**
- `src/core/tester.py` - Main validation framework with `Tester` class
- `examples/phase5_enhanced_validation.py` - Complete validation workflow

**Regime Analysis:**
- `src/analysis/regime_detection.py` - HMM regime analysis with `RegimeDetector`
- `examples/regime_hmm_integrated_strategy.py` - Regime-based strategy example

**Statistical Validation:**
- `src/simulation/romano_wolf.py` - Multiple hypothesis testing
- `examples/phase6_2_romano_wolf_example.py` - Statistical validation example

## Data Flow Patterns

### Primary Data Pipeline
```
DataFetcher → OHLCData (log space) → Strategy.generate_signals() → Backtester.run_backtest()
```

### Validation Pipeline
```
Strategy Results → Tester (5-layer validation) → Statistical Simulation → Comprehensive Results
```

### Regime Analysis Pipeline
```
OHLCData → FeatureEngineer → RegimeDetector → TransitionAnalyzer → SeasonalityAnalyzer → RegimeValidator
```

## Important Implementation Details

### Performance Optimization
- **Log Space by Default**: `OHLCData` works in log space for faster permutation testing
- **Intelligent Caching**: `Tester` class caches results for ~50% performance improvement
- **GPU Acceleration**: Optional CUDA acceleration for bootstrap and Monte Carlo operations

### Statistical Rigor
- **Multiple Testing Correction**: Romano-Wolf, Westfall-Young procedures for FWER control
- **Bootstrap Methods**: Automatic selection of simple/block/stationary bootstrap based on autocorrelation
- **Walk-Forward Validation**: Temporal splitting with dynamic stepping to prevent lookahead bias

### Position Sizing
- **Empirical Distribution Approach**: K-means clustering of historical returns for realistic scenario modeling
- **Leverage Space Model**: Full implementation of Ralph Vince's optimal f with empirical probabilities
- **Risk Management**: CAR (Current Account Risk) and MaxDD constraints

## Common Development Patterns

### Creating New Strategies
```python
from src.core.strategies import Strategy
from src.core.result_types import BacktestResult

class MyStrategy(Strategy):
    def __init__(self, param1: float, param2: int):
        super().__init__()
        self.param1 = param1
        self.param2 = param2
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        # Implement strategy logic
        # Return 1 for buy, -1 for sell, 0 for hold
        pass
```

### Running Comprehensive Validation
```python
from src.core.tester import Tester, WalkForwardConfig, PositionSizingConfig

config = WalkForwardConfig(train_size=150, step_size=80)
sizing_config = PositionSizingConfig(n_clusters=10, max_dd_threshold=0.15)

tester = TesterCore(strategy_class, param_grid, data, config, sizing_config)
results = tester.run_comprehensive_validation(apply_position_sizing=True)
```

### Regime Detection Integration
```python
from src.analysis.regime_detection import RegimeDetector

detector = RegimeDetector()
regime_result = detector.detect_regimes(data)
current_regime = regime_result.current_state_label  # 'bearish', 'neutral', 'bullish'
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

## Testing and Validation Philosophy

The library emphasizes rigorous statistical validation to avoid data snooping bias:
1. **In-sample optimization** - Parameter tuning on historical data
2. **Permutation testing** - Verify strategy beats random noise
3. **Walk-forward validation** - Out-of-sample testing with temporal splitting
4. **Position sizing integration** - Ralph Vince's LSM with empirical distributions
5. **Statistical significance** - Bootstrap and multiple testing correction

This comprehensive approach ensures strategies are statistically robust and suitable for live trading deployment.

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

Testing:
  For running tests you need to activate the venv enviroment first.
  Should be strict, do not rely in warning, expect errors for real problems.
  Avoid obvious testing of mocked data.
  Prioritize the critical errors, not the ones related to types. If types tests are possible could be needed to add more typed interfaces over functions returns.
  Make sure the problems on new test are not related to error in the main code or aspects to improve.
  In case of finding some issue or area of improvement in the code, ask me for each particular case.
  Do not stop making changes in the new tests until all test passes or some issue was founded in the actual code.
