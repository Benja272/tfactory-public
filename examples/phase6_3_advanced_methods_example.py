"""
Phase 6.3 Advanced Simulation Methods - Comprehensive Example

This example demonstrates the advanced statistical simulation methods implemented
in Phase 6.3, including:

1. Westfall-Young procedures for enhanced FWER control
2. Adaptive FDR methods for sequential testing
3. Bayesian multiple testing approaches
4. Performance optimization for large hypothesis sets
5. Streaming algorithms for online testing
6. GPU acceleration (when available)

The example uses realistic trading strategy scenarios to showcase the
practical application of these advanced methods.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Iterator
import time
import warnings

# Import Phase 6.3 components
from src.simulation import (
    # Westfall-Young procedures
    WestfallYoungProcedure,
    AdaptiveFDRProcedure,
    BayesianMultipleTesting,
    
    # Optimization and performance
    ParallelBootstrapEngine,
    StreamingMultipleTesting,
    MemoryEfficientCache,
    GPUAcceleration,
    OptimizationConfig,
    estimate_computational_complexity,
    auto_optimize_config,
    
    # Legacy components from Phase 6.2
    RomanoWolfProcedure,
    BenjaminiHochbergFDR
)

# Set random seed for reproducibility
np.random.seed(42)


def generate_large_strategy_universe(n_strategies: int = 100) -> Dict[str, np.ndarray]:
    """Generate a large universe of synthetic trading strategies."""
    print(f"Generating {n_strategies} synthetic trading strategies...")
    
    strategies = {}
    strategy_types = [
        "momentum", "mean_reversion", "volatility", "arbitrage", 
        "trend_following", "contrarian", "seasonal", "factor_based"
    ]
    
    # Generate diverse strategy characteristics
    for i in range(n_strategies):
        strategy_type = strategy_types[i % len(strategy_types)]
        strategy_name = f"{strategy_type}_{i+1:03d}"
        
        # Different return characteristics based on strategy type
        if strategy_type == "momentum":
            # Momentum strategies: higher returns, higher volatility
            daily_returns = np.random.normal(0.0008, 0.025, 250)
        elif strategy_type == "mean_reversion":
            # Mean reversion: moderate returns, lower volatility
            daily_returns = np.random.normal(0.0004, 0.015, 250)
        elif strategy_type == "volatility":
            # Volatility strategies: variable returns
            vol_regime = np.random.choice([0.01, 0.03], size=250, p=[0.7, 0.3])
            daily_returns = np.random.normal(0.0002, vol_regime)
        elif strategy_type == "arbitrage":
            # Arbitrage: low returns, very low volatility
            daily_returns = np.random.normal(0.0001, 0.005, 250)
        else:
            # Other strategies: random characteristics
            mean_return = np.random.uniform(-0.0005, 0.0010)
            volatility = np.random.uniform(0.010, 0.030)
            daily_returns = np.random.normal(mean_return, volatility, 250)
        
        # Add some correlation structure
        if i > 0 and np.random.random() < 0.3:  # 30% chance of correlation
            base_strategy = list(strategies.values())[np.random.randint(len(strategies))]
            correlation = np.random.uniform(0.2, 0.6)
            daily_returns = (
                correlation * base_strategy + 
                np.sqrt(1 - correlation**2) * daily_returns
            )
        
        strategies[strategy_name] = daily_returns
    
    return strategies


def demonstrate_westfall_young_procedures():
    """Demonstrate Westfall-Young step-down and step-up procedures."""
    print("\n" + "="*60)
    print("WESTFALL-YOUNG PROCEDURES DEMONSTRATION")
    print("="*60)
    
    # Generate medium-sized strategy set for detailed analysis
    strategies = generate_large_strategy_universe(25)
    strategy_names = list(strategies.keys())
    returns_matrix = np.array(list(strategies.values())).T
    
    # Convert returns to test statistics (t-statistics)
    test_statistics = []
    p_values = []
    
    for i, strategy_name in enumerate(strategy_names):
        returns = strategies[strategy_name]
        t_stat = np.mean(returns) / (np.std(returns) / np.sqrt(len(returns)))
        p_val = 2 * (1 - abs(t_stat) / np.sqrt(len(returns) - 1))  # Approximate p-value
        test_statistics.append(t_stat)
        p_values.append(max(0.001, min(0.999, p_val)))  # Clamp p-values
    
    test_statistics = np.array(test_statistics)
    p_values = np.array(p_values)
    
    print(f"Testing {len(strategy_names)} strategies for positive expected returns")
    print(f"Mean test statistic: {np.mean(test_statistics):.3f}")
    print(f"Mean p-value: {np.mean(p_values):.3f}")
    
    # Compare Romano-Wolf, Westfall-Young step-down, and step-up
    print("\nMethod Comparison:")
    
    # 1. Romano-Wolf (Phase 6.2 baseline)
    print("\n1. Romano-Wolf Procedure (Baseline):")
    rw_procedure = RomanoWolfProcedure(alpha=0.05, random_state=42)
    rw_result = rw_procedure.stepdown_procedure(
        p_values, n_bootstrap=1000
    )
    print(f"   Rejections: {len(rw_result.rejected_hypotheses)}")
    print(f"   Power estimate: {rw_result.power_estimate:.3f}")
    print(f"   Computation time: {rw_result.computational_time:.2f}s")
    
    # 2. Westfall-Young Step-Down
    print("\n2. Westfall-Young Step-Down Procedure:")
    wy_step_down = WestfallYoungProcedure(
        alpha=0.05, 
        method='step_down',
        correlation_aware=True,
        random_state=42
    )
    wy_down_result = wy_step_down.westfall_young_procedure(
        p_values, test_statistics, n_resamples=2000
    )
    print(f"   Rejections: {len(wy_down_result.rejected_hypotheses)}")
    print(f"   Power estimate: {wy_down_result.power_estimate:.3f}")
    print(f"   Computation time: {wy_down_result.computational_time:.2f}s")
    print(f"   Correlation-aware: {wy_down_result.correlation_aware}")
    
    # 3. Westfall-Young Step-Up (more powerful)
    print("\n3. Westfall-Young Step-Up Procedure:")
    wy_step_up = WestfallYoungProcedure(
        alpha=0.05, 
        method='step_up',
        correlation_aware=True,
        random_state=42
    )
    wy_up_result = wy_step_up.westfall_young_procedure(
        p_values, test_statistics, n_resamples=2000
    )
    print(f"   Rejections: {len(wy_up_result.rejected_hypotheses)}")
    print(f"   Power estimate: {wy_up_result.power_estimate:.3f}")
    print(f"   Computation time: {wy_up_result.computational_time:.2f}s")
    
    # Show step-by-step analysis for step-down procedure
    print("\nStep-Down Sequence (First 5 steps):")
    print("Step | Strategy    | P-Value | Critical | Decision")
    print("-" * 50)
    for i, (idx, p_val, critical, rejected) in enumerate(wy_down_result.step_sequence[:5]):
        decision = "REJECT" if rejected else "ACCEPT"
        print(f"{i+1:4} | {strategy_names[idx]:<11} | {p_val:.4f}  | {critical:.4f}   | {decision}")
    
    return {
        'romano_wolf': rw_result,
        'westfall_young_down': wy_down_result,
        'westfall_young_up': wy_up_result
    }


def demonstrate_adaptive_fdr_methods():
    """Demonstrate adaptive FDR control methods."""
    print("\n" + "="*60)
    print("ADAPTIVE FDR METHODS DEMONSTRATION")
    print("="*60)
    
    # Generate strategies with mixed signal strength
    n_strategies = 50
    strategies = generate_large_strategy_universe(n_strategies)
    
    # Create p-values with varying signal strength
    p_values = []
    true_signals = []
    
    for i, (name, returns) in enumerate(strategies.items()):
        # Some strategies have genuine signal, others are noise
        if i < 15:  # First 15 have signal
            # Add positive bias to create genuine signal
            signal_strength = np.random.uniform(0.0005, 0.0015)
            returns_with_signal = returns + signal_strength
            true_signals.append(True)
        else:
            # Pure noise
            returns_with_signal = returns
            true_signals.append(False)
        
        # Compute p-value
        t_stat = np.mean(returns_with_signal) / (np.std(returns_with_signal) / np.sqrt(len(returns_with_signal)))
        p_val = 2 * (1 - abs(t_stat) / np.sqrt(len(returns_with_signal)))
        p_values.append(max(0.001, min(0.999, p_val)))
    
    p_values = np.array(p_values)
    true_signals = np.array(true_signals)
    
    print(f"Testing {n_strategies} strategies ({np.sum(true_signals)} with genuine signal)")
    print(f"Signal proportion (π₁): {1 - np.mean(true_signals):.2f}")
    
    # Compare different adaptive FDR methods
    print("\nAdaptive FDR Method Comparison:")
    
    # 1. Standard FDR (Benjamini-Hochberg)
    print("\n1. Standard Benjamini-Hochberg FDR:")
    fdr_standard = BenjaminiHochbergFDR(alpha=0.05)
    fdr_result = fdr_standard.fdr_procedure(p_values)
    print(f"   Rejections: {len(fdr_result.rejected_hypotheses)}")
    print(f"   True discoveries: {np.sum(true_signals[fdr_result.rejected_hypotheses])}")
    if len(fdr_result.rejected_hypotheses) > 0:
        fdr_actual = 1 - np.mean(true_signals[fdr_result.rejected_hypotheses])
        print(f"   Actual FDR: {fdr_actual:.3f}")
    
    # 2. Adaptive FDR with Storey's π₀ estimation
    print("\n2. Adaptive FDR (Storey's Method):")
    adaptive_fdr = AdaptiveFDRProcedure(
        alpha=0.05,
        adaptation_method='storey',
        random_state=42
    )
    storey_result = adaptive_fdr.adaptive_fdr_control(p_values)
    print(f"   Estimated π₀: {storey_result.estimated_pi0:.3f}")
    print(f"   Adaptive threshold: {storey_result.adaptive_threshold:.4f}")
    print(f"   Rejections: {len(storey_result.rejected_hypotheses)}")
    if len(storey_result.rejected_hypotheses) > 0:
        true_discoveries_storey = np.sum(true_signals[storey_result.rejected_hypotheses])
        print(f"   True discoveries: {true_discoveries_storey}")
        fdr_storey = 1 - np.mean(true_signals[storey_result.rejected_hypotheses])
        print(f"   Actual FDR: {fdr_storey:.3f}")
    
    # 3. Adaptive FDR with Bootstrap estimation
    print("\n3. Adaptive FDR (Bootstrap Method):")
    adaptive_bootstrap = AdaptiveFDRProcedure(
        alpha=0.05,
        adaptation_method='bootstrap',
        random_state=42
    )
    bootstrap_result = adaptive_bootstrap.adaptive_fdr_control(p_values)
    print(f"   Estimated π₀: {bootstrap_result.estimated_pi0:.3f}")
    print(f"   Adaptive threshold: {bootstrap_result.adaptive_threshold:.4f}")
    print(f"   Rejections: {len(bootstrap_result.rejected_hypotheses)}")
    
    # 4. Sequential Adaptive FDR
    print("\n4. Sequential Adaptive FDR:")
    sequential_result = adaptive_fdr.adaptive_fdr_control(
        p_values, 
        sequential=True, 
        stopping_criterion='fixed_horizon'
    )
    print(f"   Sequential rejections: {len(sequential_result.rejected_hypotheses)}")
    print(f"   Final π₀ estimate: {sequential_result.estimated_pi0:.3f}")
    print(f"   Stopping time: {sequential_result.stopping_time}")
    
    return {
        'standard_fdr': fdr_result,
        'adaptive_storey': storey_result,
        'adaptive_bootstrap': bootstrap_result,
        'sequential': sequential_result
    }


def demonstrate_bayesian_multiple_testing():
    """Demonstrate Bayesian approaches to multiple testing."""
    print("\n" + "="*60)
    print("BAYESIAN MULTIPLE TESTING DEMONSTRATION")
    print("="*60)
    
    # Generate test statistics with known mixture structure
    n_hypotheses = 30
    true_null_proportion = 0.7
    
    # Generate test statistics from mixture of null and alternative
    test_statistics = []
    true_states = []  # True if null, False if alternative
    
    for i in range(n_hypotheses):
        if np.random.random() < true_null_proportion:
            # Null hypothesis: N(0, 1)
            test_stat = np.random.normal(0, 1)
            true_states.append(True)
        else:
            # Alternative hypothesis: N(2, 1) or N(-2, 1)
            effect_size = np.random.choice([-2, 2])
            test_stat = np.random.normal(effect_size, 1)
            true_states.append(False)
        
        test_statistics.append(test_stat)
    
    test_statistics = np.array(test_statistics)
    true_states = np.array(true_states)
    
    print(f"Testing {n_hypotheses} hypotheses")
    print(f"True null proportion: {np.mean(true_states):.2f}")
    print(f"Test statistics range: [{np.min(test_statistics):.2f}, {np.max(test_statistics):.2f}]")
    
    # Compare different Bayesian approaches
    print("\nBayesian Method Comparison:")
    
    # 1. Empirical Bayes (simple approximation)
    print("\n1. Empirical Bayes (Beta-Uniform Prior):")
    bayes_empirical = BayesianMultipleTesting(
        alpha=0.05,
        prior_type='beta_uniform',
        random_state=42
    )
    empirical_result = bayes_empirical.bayesian_fdr_control(test_statistics)
    print(f"   Rejections: {len(empirical_result['rejected_hypotheses'])}")
    print(f"   Bayesian FDR: {empirical_result['bayesian_fdr']:.3f}")
    print(f"   Mean posterior null prob: {np.mean(empirical_result['posterior_null_probabilities']):.3f}")
    
    # Show posterior probabilities for most extreme cases
    sorted_indices = np.argsort(np.abs(test_statistics))[::-1]
    print("\n   Strongest Evidence (Posterior Null Probabilities):")
    print("   Test Stat | True State | Posterior P(H₀)")
    print("   " + "-"*35)
    for i in sorted_indices[:5]:
        true_state_str = "NULL" if true_states[i] else "ALT"
        post_prob = empirical_result['posterior_null_probabilities'][i]
        print(f"   {test_statistics[i]:8.2f} | {true_state_str:>8} | {post_prob:>11.3f}")
    
    # 2. Spike-and-Slab Prior (MCMC)
    print("\n2. Spike-and-Slab Prior (MCMC):")
    bayes_mcmc = BayesianMultipleTesting(
        alpha=0.05,
        prior_type='spike_slab',
        random_state=42
    )
    mcmc_result = bayes_mcmc.bayesian_fdr_control(
        test_statistics, 
        n_mcmc=2000, 
        burnin=500
    )
    print(f"   Rejections: {len(mcmc_result['rejected_hypotheses'])}")
    print(f"   Bayesian FDR: {mcmc_result['bayesian_fdr']:.3f}")
    
    # 3. Normal Mixture Model (EM Algorithm)
    print("\n3. Normal Mixture Model (EM Algorithm):")
    bayes_mixture = BayesianMultipleTesting(
        alpha=0.05,
        prior_type='normal_mixture',
        random_state=42
    )
    mixture_result = bayes_mixture.bayesian_fdr_control(test_statistics)
    print(f"   Rejections: {len(mixture_result['rejected_hypotheses'])}")
    print(f"   Bayesian FDR: {mixture_result['bayesian_fdr']:.3f}")
    
    # Evaluate performance
    print("\nPerformance Evaluation:")
    for method_name, result in [
        ("Empirical Bayes", empirical_result),
        ("Spike-and-Slab", mcmc_result),
        ("Normal Mixture", mixture_result)
    ]:
        if len(result['rejected_hypotheses']) > 0:
            rejected_indices = result['rejected_hypotheses']
            true_discoveries = np.sum(~true_states[rejected_indices])  # Non-nulls correctly rejected
            false_discoveries = np.sum(true_states[rejected_indices])   # Nulls incorrectly rejected
            
            precision = true_discoveries / len(rejected_indices) if len(rejected_indices) > 0 else 0
            recall = true_discoveries / np.sum(~true_states) if np.sum(~true_states) > 0 else 0
            
            print(f"   {method_name}:")
            print(f"     True discoveries: {true_discoveries}")
            print(f"     False discoveries: {false_discoveries}")
            print(f"     Precision: {precision:.3f}")
            print(f"     Recall: {recall:.3f}")
    
    return {
        'empirical_bayes': empirical_result,
        'spike_slab': mcmc_result,
        'normal_mixture': mixture_result
    }


def demonstrate_performance_optimization():
    """Demonstrate performance optimization for large hypothesis sets."""
    print("\n" + "="*60)
    print("PERFORMANCE OPTIMIZATION DEMONSTRATION")
    print("="*60)
    
    # Test different problem sizes
    problem_sizes = [100, 500, 1000, 2000]
    
    print("Computational Complexity Analysis:")
    print("Problem Size | Estimated Runtime | Memory (MB) | Parallel Rec. | Approx Rec.")
    print("-" * 75)
    
    for n_hypotheses in problem_sizes:
        complexity = estimate_computational_complexity(
            n_hypotheses=n_hypotheses,
            n_bootstrap=1000,
            method='westfall_young'
        )
        
        print(f"{n_hypotheses:11} | {complexity['estimated_runtime_seconds']:13.2f}s | "
              f"{complexity['estimated_memory_mb']:9.1f} | "
              f"{'Yes' if complexity['recommended_parallel'] else 'No':>11} | "
              f"{'Yes' if complexity['recommended_approximation'] else 'No':>9}")
    
    # Demonstrate automatic configuration
    print(f"\nAutomatic Configuration for {problem_sizes[-1]} hypotheses:")
    auto_config = auto_optimize_config(
        n_hypotheses=problem_sizes[-1],
        n_bootstrap=1000,
        available_memory_gb=8.0
    )
    
    print(f"  Use parallel: {auto_config.use_parallel}")
    print(f"  Chunk size: {auto_config.chunk_size}")
    print(f"  Use approximation: {auto_config.use_approximation}")
    print(f"  Approximation threshold: {auto_config.approximation_threshold}")
    print(f"  Memory limit: {auto_config.memory_limit_gb:.1f} GB")
    
    # Demonstrate parallel bootstrap engine
    print(f"\nParallel Bootstrap Engine Test (n={problem_sizes[1]}):")
    
    # Generate synthetic data
    n_samples = 250
    n_hypotheses = problem_sizes[1]
    synthetic_data = np.random.normal(0, 1, (n_samples, n_hypotheses))
    
    # Add signal to some hypotheses
    signal_indices = np.random.choice(n_hypotheses, size=n_hypotheses//4, replace=False)
    synthetic_data[:, signal_indices] += np.random.normal(0.002, 0.0005, (n_samples, len(signal_indices)))
    
    # Test statistic function
    def mean_statistic(x):
        return np.mean(x)
    
    # Compare sequential vs parallel
    config_sequential = OptimizationConfig(use_parallel=False, random_state=42)
    config_parallel = OptimizationConfig(use_parallel=True, max_workers=4, random_state=42)
    
    # Sequential timing
    parallel_engine_seq = ParallelBootstrapEngine(config_sequential)
    start_time = time.time()
    bootstrap_results_seq = parallel_engine_seq.parallel_bootstrap_resampling(
        synthetic_data[:, :50],  # Use smaller subset for timing comparison
        n_bootstrap=500,
        statistic_func=mean_statistic
    )
    sequential_time = time.time() - start_time
    
    # Parallel timing
    parallel_engine_par = ParallelBootstrapEngine(config_parallel)
    start_time = time.time()
    bootstrap_results_par = parallel_engine_par.parallel_bootstrap_resampling(
        synthetic_data[:, :50],
        n_bootstrap=500,
        statistic_func=mean_statistic
    )
    parallel_time = time.time() - start_time
    
    speedup = sequential_time / parallel_time if parallel_time > 0 else 1
    
    print(f"  Sequential time: {sequential_time:.2f}s")
    print(f"  Parallel time: {parallel_time:.2f}s")
    print(f"  Speedup: {speedup:.1f}x")
    
    # Demonstrate GPU acceleration (if available)
    gpu_accel = GPUAcceleration()
    print(f"\nGPU Acceleration Available: {gpu_accel.is_available()}")
    
    if gpu_accel.is_available():
        print("  GPU acceleration is available but not tested in this demo")
        print("  (requires actual GPU hardware and CuPy installation)")
    
    return {
        'complexity_analysis': {size: estimate_computational_complexity(size, 1000) 
                              for size in problem_sizes},
        'auto_config': auto_config,
        'timing': {'sequential': sequential_time, 'parallel': parallel_time, 'speedup': speedup}
    }


def demonstrate_streaming_multiple_testing():
    """Demonstrate streaming algorithms for online multiple testing."""
    print("\n" + "="*60)
    print("STREAMING MULTIPLE TESTING DEMONSTRATION")
    print("="*60)
    
    # Simulate streaming p-value scenario
    def p_value_stream_generator(n_p_values: int = 100) -> Iterator[float]:
        """Generate streaming p-values with time-varying signal strength."""
        for i in range(n_p_values):
            # Signal strength decreases over time (early discoveries)
            signal_strength = max(0, 3.0 - i * 0.05)
            
            if np.random.random() < 0.2:  # 20% have signal
                # Generate p-value with signal
                t_stat = np.random.normal(signal_strength, 1)
                p_val = 2 * (1 - abs(t_stat) / 3)  # Approximate p-value
            else:
                # Pure noise (uniform p-values under null)
                p_val = np.random.uniform(0, 1)
            
            yield max(0.001, min(0.999, p_val))
    
    # Test different streaming methods
    streaming_methods = ['alpha_investing', 'lord', 'addis']
    
    print("Streaming Method Comparison:")
    print("Processing 100 sequential p-values with early signal concentration...")
    
    for method in streaming_methods:
        print(f"\n{method.upper()} Procedure:")
        
        # Initialize streaming engine
        config = OptimizationConfig(cache_size=50, random_state=42)
        streaming_engine = StreamingMultipleTesting(config)
        
        # Process stream
        p_value_iterator = p_value_stream_generator(100)
        results = list(streaming_engine.online_fdr_control(
            p_value_iterator, 
            alpha=0.05, 
            method=method
        ))
        
        # Analyze results
        rejections = [result[0] for result in results]
        final_stats = results[-1][1] if results else {}
        
        total_rejections = sum(rejections)
        rejection_times = [i for i, rejected in enumerate(rejections) if rejected]
        
        print(f"   Total rejections: {total_rejections}")
        print(f"   Final FDR estimate: {final_stats.get('current_fdr_estimate', 0):.3f}")
        print(f"   Alpha spent: {final_stats.get('alpha_spent', 0):.3f}")
        
        if rejection_times:
            print(f"   First rejection at: p-value {rejection_times[0] + 1}")
            print(f"   Last rejection at: p-value {rejection_times[-1] + 1}")
            
            # Show early vs late rejection pattern
            early_rejections = sum(1 for t in rejection_times if t < 50)
            late_rejections = sum(1 for t in rejection_times if t >= 50)
            print(f"   Early rejections (1-50): {early_rejections}")
            print(f"   Late rejections (51-100): {late_rejections}")
    
    # Demonstrate memory-efficient caching
    print(f"\nMemory-Efficient Caching Test:")
    cache = MemoryEfficientCache(max_cache_size_mb=10.0)
    
    # Store some test arrays
    test_arrays = [
        np.random.normal(0, 1, (100, 10)),
        np.random.normal(0, 1, (200, 5)),
        np.random.normal(0, 1, (50, 20))
    ]
    
    for i, array in enumerate(test_arrays):
        success = cache.put(f"test_array_{i}", array)
        print(f"   Cached array {i}: {'Success' if success else 'Failed'}")
        print(f"   Current cache size: {cache.current_size_mb:.2f} MB")
    
    # Test retrieval
    retrieved = cache.get("test_array_0")
    print(f"   Retrieved array 0: {'Success' if retrieved is not None else 'Failed'}")
    
    return {
        'streaming_results': {method: final_stats for method in streaming_methods},
        'cache_test': {'size_mb': cache.current_size_mb, 'entries': len(cache.cache)}
    }


def main():
    """Run comprehensive Phase 6.3 demonstration."""
    print("PHASE 6.3 ADVANCED SIMULATION METHODS")
    print("=" * 60)
    print("Comprehensive demonstration of advanced statistical simulation methods")
    print("for large-scale multiple testing in trading strategy validation.")
    
    # Suppress warnings for cleaner output
    warnings.filterwarnings('ignore', category=UserWarning)
    
    results = {}
    
    try:
        # 1. Westfall-Young Procedures
        results['westfall_young'] = demonstrate_westfall_young_procedures()
        
        # 2. Adaptive FDR Methods
        results['adaptive_fdr'] = demonstrate_adaptive_fdr_methods()
        
        # 3. Bayesian Multiple Testing
        results['bayesian'] = demonstrate_bayesian_multiple_testing()
        
        # 4. Performance Optimization
        results['optimization'] = demonstrate_performance_optimization()
        
        # 5. Streaming Multiple Testing
        results['streaming'] = demonstrate_streaming_multiple_testing()
        
    except Exception as e:
        print(f"\nError during demonstration: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Summary
    print("\n" + "="*60)
    print("PHASE 6.3 DEMONSTRATION SUMMARY")
    print("="*60)
    
    print("Successfully demonstrated:")
    print("✓ Westfall-Young step-down and step-up procedures")
    print("✓ Adaptive FDR control with multiple π₀ estimation methods")
    print("✓ Bayesian multiple testing (Empirical Bayes, MCMC, EM)")
    print("✓ Performance optimization for large hypothesis sets")
    print("✓ Streaming algorithms for online multiple testing")
    print("✓ Memory-efficient caching and parallel processing")
    
    print(f"\nPhase 6.3 provides powerful extensions to the Phase 6.2 framework,")
    print(f"enabling efficient analysis of large strategy universes with")
    print(f"enhanced statistical power and computational performance.")
    
    return results


if __name__ == "__main__":
    # Run the comprehensive demonstration
    demo_results = main()
    
    if demo_results:
        print(f"\nDemo completed successfully!")
        print(f"Results stored in demo_results dictionary for further analysis.")
    else:
        print(f"\nDemo encountered errors. Check the output above for details.") 