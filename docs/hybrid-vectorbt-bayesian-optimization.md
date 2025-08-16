# Hybrid VectorBT + Scikit-Optimize Optimization Framework

## Overview

This document outlines the implementation plan for integrating **VectorBT's vectorized exploration** with **scikit-optimize's Bayesian optimization** to create an efficient parameter optimization system that leverages the strengths of both libraries.

## Architecture Philosophy

The hybrid approach follows a two-phase optimization strategy:

1. **Phase 1: VectorBT Exploration** - Fast, broad parameter space exploration (1000-10000 samples)
2. **Phase 2: Bayesian Refinement** - Intelligent, targeted optimization using scikit-optimize

This combination provides:
- **Speed**: VectorBT's vectorized backtesting for initial exploration
- **Intelligence**: Bayesian optimization for efficient convergence
- **Quality**: Our sophisticated validation pipeline for final assessment

## Key Design Decisions

### 1. Unified Backtesting for Optimization Phases

**Critical Insight**: To ensure comparable optimization results, use the same backtesting approach for both exploration and refinement phases:

- **Phase 1 (Exploration) & Phase 2 (Bayesian Refinement)**: 
  - Use your existing Backtester with log returns
  - Simple position sizing (f=1, no leverage)  
  - Consistent objective function calculations (Sharpe ratio, etc.)
  
- **Phase 3-4 (Validation)**: 
  - Continue with regular backtesting, no position sizing optimization
  
- **Phase 5 (LSM Position Sizing)**: 
  - Apply Leverage Space Model for optimal position sizing only
  - This is where LSM comes into play - not in parameter optimization

**Key Benefit**: With log returns and f=1 position sizing, the Sharpe ratio and risk-adjusted metrics remain directly comparable between Phase 1 exploration and Phase 2 refinement, eliminating position sizing as a confounding factor in parameter optimization.

### 2. Leverage Existing Efficient Interfaces

**Existing Optimizations in RSIRangeStrategy**:
```python
# 1. Vectorized batch signal generation (lines 203-319)
signals_batch = strategy.generate_signals_batch(data, param_combinations)

# 2. VectorBT portfolio creation (lines 503-541) 
portfolio = strategy.run_vectorbt_backtest(data, initial_cash=10000, fees=0.001)

# 3. Comprehensive VectorBT metrics (lines 393-501)
metrics = strategy.calculate_vectorbt_metrics(signals, data)

# 4. Caching optimizations (lines 235-275)
# - RSI cache for unique periods
# - Threshold cache for unique openness values  
# - Frequency cache for unique combinations
```

**Design Principle**: **Don't recreate - reuse existing efficient interfaces!**

### 2. ParameterSpace Unified Interface

**Purpose**: Provide seamless translation between VectorBT parameter arrays and scikit-optimize dimensions.

**Benefits**:
- Single source of truth for parameter definitions
- Automatic conversion between formats
- Type safety and validation

### 3. Consistent Backtesting Strategy

**Phase 1 & 2**: Use existing Backtester with log returns and f=1 position sizing
**Phase 3-4**: Continue with regular backtesting validation
**Phase 5**: Apply LSM for position sizing optimization only

**Rationale**: Ensures consistent objective function calculations and eliminates position sizing as confounding factor during parameter optimization.

## Implementation Components

### 1. Enhanced ParameterSpace Class

```python
class ParameterSpace:
    """Unified parameter space management for VectorBT and scikit-optimize"""
    
    def __init__(self, parameter_definitions: Dict[str, Any]):
        self.definitions = parameter_definitions
        
    def to_vectorbt_arrays(self, n_samples: int) -> Dict[str, np.ndarray]:
        """Generate parameter arrays for VectorBT vectorized processing"""
        
    def to_skopt_dimensions(self) -> List[Dimension]:
        """Convert to scikit-optimize search space"""
        
    def sample_for_exploration(self, n_samples: int, method: str = 'grid') -> List[Dict]:
        """Generate parameter combinations for initial exploration"""
        # Methods: 'grid', 'random', 'latin_hypercube'
        
    def validate_parameters(self, params: Dict) -> bool:
        """Validate parameter combination"""
```

### 2. HybridBayesianOptimizer Class

```python
class HybridBayesianOptimizer(BaseOptimizer):
    """VectorBT + scikit-optimize hybrid optimizer"""
    
    def __init__(self,
                 strategy_class: Type[Strategy],
                 parameter_space: ParameterSpace,
                 backtester: Backtester,
                 initial_samples: int = 1000,
                 bo_iterations: int = 50,
                 bo_batch_size: int = 5,           # Points to ask per Bayesian iteration
                 exploration_method: str = 'grid',
                 objective_metric: MetricType = MetricType.SHARPE_RATIO,
                 use_vectorbt_for_refinement: bool = True,  # Use VectorBT in Bayesian phase too
                 use_vectorbt_for_initial: bool = True):
        
    def optimize(self, data: OHLCData) -> OptimizationResult:
        """Main optimization workflow"""
        
        # Phase 1: VectorBT broad exploration
        X_init, y_init = self._vectorbt_exploration(data)
        
        # Phase 2: Bayesian refinement (vectorized)
        X_all, y_all = self._vectorized_bayesian_refinement(X_init, y_init, data)
        
        # Phase 3: Final validation
        return self._create_optimization_result(X_all, y_all, data)
    
    def _vectorized_bayesian_refinement(self, X_init: List[Dict], y_init: List[float], data: OHLCData):
        """
        Vectorized Bayesian optimization using VectorBT for batch evaluation
        
        Key insight: Instead of evaluating one parameter set at a time,
        we ask scikit-optimize for a batch of points and evaluate them
        all at once using VectorBT's vectorization capabilities.
        """
        from skopt import Optimizer
        
        # Initialize Bayesian optimizer
        optimizer = Optimizer(
            dimensions=self.parameter_space.to_skopt_dimensions(),
            base_estimator='gp',
            n_initial_points=0
        )
        
        # Tell optimizer about initial exploration results
        optimizer.tell(X_init, y_init)
        
        X_all = X_init.copy()
        y_all = y_init.copy()
        
        # Vectorized Bayesian optimization loop
        for iteration in range(self.bo_iterations):
            # Ask for BATCH of points to evaluate (key performance gain)
            next_points = optimizer.ask(n_points=self.bo_batch_size)
            
            if self.use_vectorbt_for_refinement:
                # Evaluate entire batch using VectorBT vectorization
                next_scores = self._evaluate_batch_vectorbt(next_points, data)
            else:
                # Fallback to sequential evaluation with our Backtester
                next_scores = self._evaluate_batch_sequential(next_points, data)
            
            # Tell optimizer the results
            optimizer.tell(next_points, next_scores)
            
            # Accumulate all results
            X_all.extend(next_points)
            y_all.extend(next_scores)
            
            # Optional: Early stopping if converged
            if self._check_convergence(optimizer):
                break
        
        return X_all, y_all
```

### 3. Vectorized Batch Evaluation Methods

```python
def _evaluate_batch_vectorbt(self, param_batch: List[Dict], data: OHLCData) -> List[float]:
    """
    Leverage existing efficient VectorBT interfaces for batch evaluation
    
    Uses the strategy's existing run_vectorbt_backtest() and calculate_vectorbt_metrics()
    methods which are already optimized for VectorBT operations.
    """
    scores = []
    
    if self.objective_metric in [MetricType.SHARPE_RATIO, MetricType.TOTAL_RETURN]:
        # Method 1: Use existing vectorized batch processing + VectorBT matrix operations
        strategy_instance = self.strategy_class({})
        signals_batch = strategy_instance.generate_signals_batch(data, param_batch)
        
        # Convert to VectorBT format - signals already optimized for raw prices
        entries_list = [(signals == 1) for signals in signals_batch]
        exits_list = [(signals == -1) for signals in signals_batch]
        
        # VectorBT expects raw prices (not log returns) - use data directly
        entries_matrix = pd.concat(entries_list, axis=1) 
        exits_matrix = pd.concat(exits_list, axis=1)
        
        # Single vectorized VectorBT call - this is the performance win!
        portfolios = vbt.Portfolio.from_signals(
            data['Close'],  # Raw prices for VectorBT
            entries_matrix,
            exits_matrix,
            init_cash=10000,
            fees=0.001,
            freq='D'
        )
        
        # Extract metrics using VectorBT's fast calculations
        if self.objective_metric == MetricType.SHARPE_RATIO:
            scores = portfolios.sharpe_ratio().tolist()
        else:  # TOTAL_RETURN
            scores = portfolios.total_return().tolist()
            
    else:
        # Method 2: For complex LSM metrics, use existing strategy methods efficiently
        for params in param_batch:
            strategy_instance = self.strategy_class(params)
            
            # Use existing run_vectorbt_backtest() method (already handles data compatibility)
            portfolio = strategy_instance.run_vectorbt_backtest(
                data, 
                initial_cash=10000, 
                fees=0.001, 
                freq='D'
            )
            
            # Use existing calculate_vectorbt_metrics() for complex metrics
            metrics = strategy_instance.calculate_vectorbt_metrics(
                strategy_instance.generate_signals(data), 
                data
            )
            
            scores.append(self._extract_metric_value(metrics, self.objective_metric))
    
    return scores

def _evaluate_batch_sequential(self, param_batch: List[Dict], data: OHLCData) -> List[float]:
    """
    Fallback method: Sequential evaluation using our sophisticated Backtester
    
    Use this when:
    - Complex metrics not available in VectorBT
    - Need our advanced cost modeling
    - Debugging or validation
    """
    scores = []
    for params in param_batch:
        strategy = self.strategy_class(params)
        signals = strategy.generate_signals(data)
        backtest_result = self.backtester.run_backtest(signals, data.log_returns)
        score = self._extract_objective_score(backtest_result)
        scores.append(score)
    
    return scores
```

### 4. VectorBT Exploration Engine

```python
class VectorBTExplorer:
    """High-performance parameter space exploration using VectorBT"""
    
    def explore_parameter_space(self,
                               strategy_class: Type[Strategy],
                               parameter_space: ParameterSpace,
                               data: OHLCData,
                               n_samples: int) -> Tuple[List[Dict], List[float]]:
        """
        Fast exploration using VectorBT's vectorized capabilities
        
        Returns:
            Tuple of (parameter_combinations, performance_scores)
        """
        
        # Generate parameter combinations
        param_combinations = parameter_space.sample_for_exploration(n_samples)
        
        # Leverage strategy's vectorized batch processing
        strategy_instance = strategy_class({})
        signals_list = strategy_instance.generate_signals_batch(data, param_combinations)
        
        # Convert to VectorBT format and run vectorized backtest
        portfolios = self._run_vectorbt_batch_backtest(signals_list, data)
        
        # Extract performance metrics
        performance_scores = [portfolio.sharpe_ratio() for portfolio in portfolios]
        
        return param_combinations, performance_scores
```

## Tester Integration Requirements

**Good News: No TesterCore Changes Required!**

The existing `TesterCore` class is already designed to work with any optimizer that inherits from `StrategyOptimizer`:

```python
class TesterCore:
    def __init__(self, optimizer: 'StrategyOptimizer', data: OHLCData, ...):
        # TesterCore accepts any optimizer
        self.optimizer = optimizer
```

**Existing Compatibility Features:**
- ✅ **Generic Optimizer Interface**: TesterCore works with any StrategyOptimizer subclass
- ✅ **OHLCData Integration**: Already handles OHLCData objects and log returns conversion
- ✅ **Consistent Backtesting**: Uses `self._backtester_insample` and `self._backtester_oos` with log returns
- ✅ **Multiple Dataset Support**: Has `optimizer.optimize_multiple()` for permutation testing

**Integration Requirements:**
1. `HybridBayesianOptimizer` inherits from `StrategyOptimizer` 
2. Implements required methods: `optimize()`, `optimize_multiple()`
3. Uses same log returns + f=1 approach for consistency

**Result**: Drop-in replacement - no TesterCore modifications needed!

## Integration Workflow

### Step 1: Parameter Space Definition

```python
# Example for RSI Range Strategy
parameter_space = ParameterSpace({
    'rsi_period': {'type': 'integer', 'range': (10, 30), 'default': 14},
    'openness': {'type': 'real', 'range': (1.0, 15.0), 'default': 5.0},
    'frequency_lookback': {'type': 'integer', 'range': (30, 100), 'default': 50},
    'min_frequency': {'type': 'integer', 'range': (1, 5), 'default': 3},
    'max_frequency': {'type': 'integer', 'range': (5, 15), 'default': 8}
})
```

### Step 2: Hybrid Optimization Execution

```python
# Create hybrid optimizer
optimizer = HybridBayesianOptimizer(
    strategy_class=RSIRangeStrategy,
    parameter_space=parameter_space,
    backtester=backtester,
    initial_samples=2000,  # VectorBT exploration
    bo_iterations=50,      # Bayesian refinement
    objective_metric=MetricType.SHARPE_RATIO
)

# Run optimization
result = optimizer.optimize(data)
```

### Step 3: Integration with Validation Pipeline

```python
# The HybridBayesianOptimizer integrates seamlessly with existing validation
tester = TesterCore(
    strategy_class=RSIRangeStrategy,
    optimizer=optimizer,  # Use hybrid optimizer instead of grid search
    data=historical_data,
    config=validation_config
)

# Run full 5-layer validation with optimized parameters
validation_results = tester.run_comprehensive_validation()
```

## Performance Expectations

### Speed Improvements

- **VectorBT Exploration**: 1000 parameter combinations in ~5-10 seconds
- **Bayesian Refinement**: 50 iterations in ~30-60 seconds  
- **Total Time**: ~1-2 minutes vs 10-30 minutes for exhaustive grid search

### Quality Improvements

- **Better Global Optima**: Bayesian optimization reduces local optima trapping
- **Sample Efficiency**: ~2000 total evaluations vs 10,000+ for equivalent grid search
- **Adaptive Sampling**: Focuses computation on promising parameter regions

## Implementation Priority

### Phase 1: Core Components
1. **ParameterSpace** class implementation
2. **VectorBTExplorer** for fast exploration
3. **HybridBayesianOptimizer** basic implementation

### Phase 2: Integration  
1. Integration with existing `BaseOptimizer` interface
2. Compatibility with `TesterCore` validation pipeline
3. Metric alignment between VectorBT and LSM systems

### Phase 3: Advanced Features
1. Multiple objective optimization (Pareto frontier)
2. Advanced acquisition functions
3. Parallel Bayesian optimization
4. Optional VectorBTAdapter for custom strategies

## Configuration Options

### Exploration Strategy
```python
exploration_config = {
    'method': 'grid',  # 'grid', 'random', 'latin_hypercube'
    'n_samples': 2000,
    'stratify_by': ['rsi_period'],  # Ensure coverage of key parameters
    'filter_invalid': True
}
```

### Bayesian Optimization Settings
```python
bayesian_config = {
    'base_estimator': 'gp',  # Gaussian Process
    'acquisition_function': 'EI',  # Expected Improvement
    'n_iterations': 50,
    'n_points': 1,  # Sequential optimization
    'random_state': 42
}
```

### Metric Configuration
```python
metric_config = {
    'exploration_metric': 'sharpe_ratio',  # Fast VectorBT metric
    'refinement_metric': 'romad',          # Sophisticated LSM metric
    'validation_metrics': ['romad', 'total_return', 'max_drawdown']
}
```

## Benefits Over Current Grid Search

1. **Efficiency**: ~90% reduction in computation time for equivalent coverage
2. **Intelligence**: Adaptive sampling focuses on promising regions
3. **Scalability**: Performance scales sub-linearly with parameter space size
4. **Quality**: Better global optima discovery through guided exploration
5. **Flexibility**: Easy to adjust exploration/exploitation balance

## Compatibility Requirements

### Dependencies
- `scikit-optimize` (new dependency)
- `vectorbt` (already installed)
- Existing scipy, numpy, pandas ecosystem

### Code Changes
- **Minimal**: New optimizer extends existing `BaseOptimizer` interface
- **Backward Compatible**: Grid search optimizer remains available
- **Optional**: Hybrid optimization is opt-in, doesn't affect existing workflows

## Future Enhancements

### Advanced Optimization Features
- Multi-objective optimization for competing metrics
- Constraint handling for parameter relationships
- Transfer learning between similar strategies

### Integration Improvements  
- VectorBTAdapter for complex custom strategies
- GPU acceleration for massive parameter spaces
- Distributed optimization across multiple machines

### Validation Enhancements
- Automated parameter space definition from strategy introspection
- Real-time optimization progress visualization
- Advanced stopping criteria based on convergence metrics

## Questions for Implementation

1. **Sample Size Tuning**: What's the optimal balance between exploration samples (VectorBT) and refinement iterations (Bayesian)?

2. **Metric Consistency**: Should we always convert VectorBT metrics to our LSM format, or use VectorBT metrics for screening?

3. **Parameter Space Coverage**: Should we implement adaptive parameter space expansion based on exploration results?

4. **Integration Depth**: How tightly should we integrate with the existing validation pipeline vs. keeping it as a standalone optimizer?

5. **Performance Monitoring**: What metrics should we track to validate the hybrid approach's effectiveness vs. grid search?

These implementation details provide a clear roadmap for creating an efficient, scalable optimization system that leverages the best of both VectorBT and scikit-optimize while maintaining compatibility with your existing validation framework.