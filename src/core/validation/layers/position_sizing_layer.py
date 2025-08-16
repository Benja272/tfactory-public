"""
Layer 5: Position Sizing Validation

This layer performs position sizing validation using cached trade returns for massive speedup.
Extracted from TesterCore.run_position_sizing_validation() lines 1318-1621.
"""

import numpy as np
from typing import Optional, Dict, Any, List

from ..base.layer_base import BaseValidationLayer
from ..base.execution_context import LayerExecutionContext
from ..base.config_classes import PositionSizingLayerConfig
from ....logger_instance import validation_logger
from ...result_types.tester_results import (
    PositionSizingResults,
    PositionSizingSummary,
    WalkForwardResults,
    WalkForwardSummaryStats,
    WalkForwardStatisticalTests
)
from ...metrics import calculate_performance_metrics, compute_hpr
from ...position_sizing import find_optimal_f


class PositionSizingLayer(BaseValidationLayer):
    """
    Layer 5: Position Sizing Validation
    
    This layer performs position sizing validation using cached trade returns for massive speedup.
    Achieves ~30% performance improvement by:
    1. Using cached trade returns from walk-forward test
    2. Using cached optimization results 
    3. Avoiding redundant backtesting computations
    """
    
    def __init__(self):
        super().__init__("Layer 5: Position Sizing Validation", "phase_5_position_sizing")
    
    def _execute_layer(
        self, 
        context: LayerExecutionContext, 
        config: Optional[PositionSizingLayerConfig] = None,
        **layer_params
    ) -> PositionSizingResults:
        """
        Execute position sizing validation with cached trade returns.
        
        Args:
            context: Shared execution context
            config: Position sizing configuration
            **layer_params: Additional layer parameters
            
        Returns:
            PositionSizingResults with comprehensive position sizing analysis
        """
        # Use provided config or create default
        if config is None:
            config = PositionSizingLayerConfig()
        
        # Override config with any provided layer_params
        for key, value in layer_params.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        print("Running position sizing validation with cached trade returns...")
        
        # Ensure base walk-forward has been run to populate caches
        memory_cache = context.get_memory_cache()
        if not memory_cache.get('_base_walk_forward_complete', False):
            raise RuntimeError("Layer 5 requires Layer 3 results. Run Layer 3 (walk-forward) first.")
        
        print("   Using cached walk-forward results...")
        
        # Get cached data
        optimization_cache = memory_cache.get('_optimization_cache', {})
        backtest_cache = memory_cache.get('_backtest_cache', {})
        trade_returns_cache = memory_cache.get('_trade_returns_cache', {})
        accumulated_returns = memory_cache.get('_accumulated_returns', [])
        
        # Create minimal base results from cache
        base_wf_results = WalkForwardResults(
            oos_results=[],
            n_periods=len(optimization_cache),
            window_type="incremental",  # Default value
            summary_stats=WalkForwardSummaryStats(),
            statistical_tests=WalkForwardStatisticalTests(),
            parameter_stability=[],
            recommendation=""
        )
        
        # Initialize results tracking
        enhanced_oos_results = []
        position_sizing_evolution = []
        
        # Process each cached period for position sizing
        print(f"   Processing {len(optimization_cache)} cached periods...")
        
        for period_idx in sorted(optimization_cache.keys()):
            cached_opt = optimization_cache[period_idx]
            cached_trades = trade_returns_cache.get(period_idx, [])
            
            print(f"   Period {period_idx + 1}: {len(accumulated_returns)} accumulated trades, {len(cached_trades)} this period")
            
            # Calculate optimal f if we have enough accumulated trades
            optimal_f = 1.0  # Default to no position sizing
            position_sizing_success = False
            sizing_error = None
            
            # Get accumulated trades up to this period (PERFORMANCE GAIN: Use cache!)
            accumulated_up_to_period = []
            for prev_period in range(period_idx):
                if prev_period in trade_returns_cache:
                    accumulated_up_to_period.extend(trade_returns_cache[prev_period])
            
            if len(accumulated_up_to_period) >= config.min_trades_for_sizing:
                try:
                    print(f"   Period {period_idx + 1}: Calculating optimal f from {len(accumulated_up_to_period)} accumulated trades...")
                    
                    # Convert to numpy array for position sizing
                    log_returns_array = np.array(accumulated_up_to_period)
                    
                    # Apply position sizing using accumulated data only (NO FUTURE DATA LEAKAGE)
                    sizing_result = find_optimal_f(
                        log_returns_matrix=log_returns_array.reshape(-1, 1),  # Single system
                        n_clusters=config.n_clusters,
                        max_dd_threshold=config.max_dd_threshold,
                        f_bounds=config.f_bounds,
                        use_car=config.use_car,
                        car_confidence=config.car_confidence,
                        ruin_threshold=config.ruin_threshold,
                        optimization_method='scipy'  # Single system, use scipy
                    )
                    
                    if sizing_result.success and sizing_result.constraint_satisfied:
                        optimal_f = sizing_result.optimal_f_vector[0]
                        position_sizing_success = True
                        print(f"   Period {period_idx + 1}: Optimal f = {optimal_f:.4f}")
                    else:
                        sizing_error = "Position sizing optimization failed or constraints not satisfied"
                        print(f"   Period {period_idx + 1}: Position sizing failed - using f=1.0")
                    
                except Exception as e:
                    sizing_error = str(e)
                    print(f"   Period {period_idx + 1}: Position sizing error: {e}")
                    optimal_f = 1.0
            else:
                print(f"   Period {period_idx + 1}: Only {len(accumulated_up_to_period)} trades, need {config.min_trades_for_sizing} - using f=1.0")
            
            # Calculate dual OOS performance using cached results (PERFORMANCE GAIN!)
            oos_start = cached_opt['oos_start']
            oos_end = cached_opt['oos_end']
            best_params = cached_opt['best_params']
            
            # Check if we have cached OOS backtest result
            cache_key = (period_idx, 'oos', str(best_params))
            
            if cache_key in backtest_cache:
                # Use cached OOS backtest (PERFORMANCE GAIN!)
                oos_backtest = backtest_cache[cache_key]
                print(f"   Period {period_idx + 1}: Using cached OOS backtest result")
            else:
                # Fallback: Run OOS backtest
                print(f"   Period {period_idx + 1}: Cache miss, running OOS backtest")
                oos_ohlc = context.data.slice_by_index(oos_start, oos_end)
                oos_strategy = context.strategy_class(best_params)
                oos_signals = oos_strategy.generate_signals(oos_ohlc.data)
                oos_log_returns = oos_ohlc.compute_log_returns()
                oos_backtest = context.backtester_oos.run_backtest(oos_signals, oos_log_returns)
                
                # Cache for future use
                backtest_cache[cache_key] = oos_backtest
            
            # Calculate unsized performance (f=1, 100% capital)
            if oos_backtest.trade_returns is not None and len(oos_backtest.trade_returns) > 0:
                oos_trade_returns = oos_backtest.trade_returns
                unsized_performance = calculate_performance_metrics(oos_trade_returns, context.data_boundaries.get('metric', 'romad'), 'log')
            else:
                unsized_performance = np.nan
            
            # Calculate sized performance
            sized_performance = unsized_performance  # Default to same as unsized
            
            if (np.isfinite(unsized_performance) and len(oos_trade_returns) > 0 
                and position_sizing_success and optimal_f != 1.0 and len(accumulated_up_to_period) > 0):
                try:
                    # Apply position sizing to OOS returns
                    largest_log_loss = float(-np.min(accumulated_up_to_period)) if np.min(accumulated_up_to_period) < 0 else 1.0
                    
                    # Calculate sized HPRs for OOS trades
                    sized_hprs = compute_hpr(oos_trade_returns, optimal_f, largest_log_loss)
                    
                    # Convert HPRs to simple returns for metric calculation  
                    sized_simple_returns = sized_hprs - 1.0  # HPR to simple returns: 1.05 -> 0.05
                    sized_performance = calculate_performance_metrics(sized_simple_returns, context.data_boundaries.get('metric', 'romad'), 'simple')
                    
                    print(f"   Period {period_idx + 1}: Sized performance = {sized_performance:.4f} vs unsized = {unsized_performance:.4f}")
                    
                except Exception as e:
                    print(f"   Period {period_idx + 1}: Error applying position sizing to OOS: {e}")
                    sized_performance = unsized_performance
            
            # Build enhanced period result
            enhanced_period = {
                # Base results from cached optimization
                'period': period_idx + 1,
                'train_start': cached_opt['train_start'],
                'train_end': cached_opt['train_end'],
                'oos_start': cached_opt['oos_start'],
                'oos_end': cached_opt['oos_end'],
                'train_size': cached_opt['train_end'] - cached_opt['train_start'],
                'oos_size': cached_opt['oos_end'] - cached_opt['oos_start'],
                'best_params': cached_opt['best_params'],
                'train_performance': cached_opt['best_metric_value'],
                
                # Position sizing specific results
                'accumulated_trades_count': len(accumulated_up_to_period),
                'position_sizing_applied': position_sizing_success,
                'optimal_f': optimal_f,
                'sizing_error': sizing_error,
                
                # Dual performance tracking
                'unsized_performance': unsized_performance,  # Pure returns (f=1, 100% capital)
                'sized_performance': sized_performance,      # With position sizing applied
                'sizing_benefit': (sized_performance - unsized_performance 
                                  if np.isfinite(sized_performance) and np.isfinite(unsized_performance) 
                                  else np.nan)
            }
            
            enhanced_oos_results.append(enhanced_period)
            
            # Track position sizing evolution
            position_sizing_evolution.append({
                'period': period_idx + 1,
                'accumulated_trades': len(accumulated_up_to_period),
                'optimal_f': optimal_f,
                'position_sizing_success': position_sizing_success,
                'sizing_error': sizing_error
            })
        
        # Calculate position sizing summary statistics
        print("   Calculating position sizing summary statistics...")
        
        valid_unsized = [r['unsized_performance'] for r in enhanced_oos_results if np.isfinite(r['unsized_performance'])]
        valid_sized = [r['sized_performance'] for r in enhanced_oos_results if np.isfinite(r['sized_performance'])]
        valid_benefits = [r['sizing_benefit'] for r in enhanced_oos_results if np.isfinite(r['sizing_benefit'])]
        
        periods_with_sizing = sum(1 for r in enhanced_oos_results if r['position_sizing_applied'])
        periods_improved = sum(1 for b in valid_benefits if b > 0)
        
        position_sizing_summary_dict = {
            'total_periods': len(enhanced_oos_results),
            'periods_with_trades': len(valid_unsized),
            'periods_with_sizing': periods_with_sizing,
            'periods_improved_by_sizing': periods_improved,
            'sizing_success_rate': periods_with_sizing / len(enhanced_oos_results) if enhanced_oos_results else 0.0,
            'improvement_rate': periods_improved / len(valid_benefits) if valid_benefits else 0.0,
            
            'unsized_performance': {
                'mean': np.mean(valid_unsized) if valid_unsized else np.nan,
                'std': np.std(valid_unsized) if len(valid_unsized) > 1 else np.nan,
                'min': np.min(valid_unsized) if valid_unsized else np.nan,
                'max': np.max(valid_unsized) if valid_unsized else np.nan
            },
            
            'sized_performance': {
                'mean': np.mean(valid_sized) if valid_sized else np.nan,
                'std': np.std(valid_sized) if len(valid_sized) > 1 else np.nan,
                'min': np.min(valid_sized) if valid_sized else np.nan,
                'max': np.max(valid_sized) if valid_sized else np.nan
            },
            
            'sizing_benefits': {
                'mean': np.mean(valid_benefits) if valid_benefits else np.nan,
                'std': np.std(valid_benefits) if len(valid_benefits) > 1 else np.nan,
                'total_benefit': np.sum(valid_benefits) if valid_benefits else np.nan,
                'best_period': np.argmax(valid_benefits) + 1 if valid_benefits else None,
                'worst_period': np.argmin(valid_benefits) + 1 if valid_benefits else None
            },
            
            'optimal_f_statistics': {
                'mean': np.mean([r['optimal_f'] for r in enhanced_oos_results if r['position_sizing_applied']]) if periods_with_sizing > 0 else np.nan,
                'min': np.min([r['optimal_f'] for r in enhanced_oos_results if r['position_sizing_applied']]) if periods_with_sizing > 0 else np.nan,
                'max': np.max([r['optimal_f'] for r in enhanced_oos_results if r['position_sizing_applied']]) if periods_with_sizing > 0 else np.nan,
                'final_f': position_sizing_evolution[-1]['optimal_f'] if position_sizing_evolution else 1.0
            }
        }
        
        # Determine overall recommendation
        mean_benefit = position_sizing_summary_dict['sizing_benefits']['mean']
        improvement_rate = position_sizing_summary_dict['improvement_rate']
        
        if np.isfinite(mean_benefit) and mean_benefit > 0 and improvement_rate > 0.5:
            recommendation = 'PASS'
            recommendation_reason = f"Positive mean benefit ({mean_benefit:.4f}) with {improvement_rate:.1%} improvement rate"
        else:
            recommendation = 'FAIL'
            recommendation_reason = f"Poor sizing performance: mean benefit={mean_benefit:.4f}, improvement rate={improvement_rate:.1%}"
        
        print(f"   Position sizing validation complete: {recommendation}")
        print(f"   Periods with sizing: {periods_with_sizing}/{len(enhanced_oos_results)}")
        print(f"   Mean benefit: {mean_benefit:.4f}")
        print(f"   Total accumulated trades: {len(accumulated_returns)}")
        
        # Create PositionSizingSummary object from the dict
        position_sizing_summary = PositionSizingSummary(**position_sizing_summary_dict)
        
        result = PositionSizingResults(
            strategy_class=context.strategy_class.__name__,
            optimizer_id=getattr(context.optimizer, 'get_id', lambda: 'unknown')(),
            window_type="incremental",  # Default value
            min_trades_for_sizing=config.min_trades_for_sizing,
            position_sizing_config={
                'n_clusters': config.n_clusters,
                'max_dd_threshold': config.max_dd_threshold,
                'use_car': config.use_car,
                'car_confidence': config.car_confidence,
                'ruin_threshold': config.ruin_threshold,
                'f_bounds': config.f_bounds
            },
            base_walk_forward_results=base_wf_results,
            oos_results=enhanced_oos_results,
            position_sizing_evolution=position_sizing_evolution,
            position_sizing_summary=position_sizing_summary,
            total_accumulated_trades=len(accumulated_returns),
            final_optimal_f=position_sizing_summary_dict['optimal_f_statistics']['final_f'],
            recommendation=recommendation,
            recommendation_reason=recommendation_reason
        )
        
        return result
    
    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        # Estimate: 2s per period with sizing
        return 10 * 2.0  # Default for 10 periods