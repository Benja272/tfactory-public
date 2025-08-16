"""
Layer 1: In-Sample Optimization

This layer performs parameter optimization on in-sample data (first 10% of dataset).
Extracted from TesterCore.run_comprehensive_validation() lines 1882-1947.
"""

from typing import Dict, Any
from ..base.layer_base import BaseValidationLayer
from ..base.execution_context import LayerExecutionContext
from ..base.config_classes import OptimizationLayerConfig
from ....logger_instance import validation_logger


class OptimizationLayer(BaseValidationLayer):
    """
    Layer 1: In-Sample Optimization
    
    Performs parameter optimization on in-sample data to find the best
    strategy parameters for subsequent validation layers.
    """
    
    def __init__(self):
        super().__init__("Layer 1: In-Sample Optimization", "layer_1_optimization")
    
    def _execute_layer(
        self, 
        context: LayerExecutionContext, 
        config: OptimizationLayerConfig = None,
        **layer_params
    ) -> Dict[str, Any]:
        """
        Execute in-sample optimization.
        
        Args:
            context: Shared execution context
            config: Optimization configuration
            **layer_params: Additional layer parameters
            
        Returns:
            Dictionary with optimization results
        """
        # Use provided config or create default
        if config is None:
            config = OptimizationLayerConfig()
        
        # Override config with any provided layer_params
        for key, value in layer_params.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        with validation_logger.phase(1, "In-Sample Optimization") as phase:
            try:
                # Use in-sample data only (first 10% of dataset - oldest data)
                insample_data = context.get_insample_data()
                validation_logger.log_operation(
                    f"Optimizing {context.strategy_class.__name__} with configured optimizer",
                    f"Using in-sample data: {len(insample_data.data)} rows ({len(insample_data.data)/len(context.data.data)*100:.1f}% of total)"
                )
                
                # Use existing optimizer for in-sample optimization
                optimization_result = context.optimizer.optimize(insample_data)
                
                if optimization_result.error is not None:
                    raise RuntimeError(f"In-sample optimization failed: {optimization_result.error}")
                
                best_in_sample_params = optimization_result.best_params
                best_in_sample_performance = optimization_result.best_metric_value
                
                # Build result dictionary
                result = {
                    'best_params': best_in_sample_params,
                    'best_performance': best_in_sample_performance,
                    'optimization_success': True,
                    'n_parameter_combinations': len(optimization_result.all_results),
                    'metric_used': config.metric.value,
                    'optimization_result': optimization_result  # Store full result for other layers
                }
                
                validation_logger.log_result("Best Parameters", best_in_sample_params)
                validation_logger.log_result(f"Best {config.metric.value}", best_in_sample_performance, True)
                
                return result
                
            except Exception as e:
                validation_logger.log_result("Layer 1", str(e), False)
                
                # Let the error bubble up - don't hide it with defaults
                error_result = {
                    'error': str(e), 
                    'optimization_success': False,
                    'best_params': {},
                    'best_performance': None
                }
                
                # Still return the error result for debugging, but raise the exception
                raise RuntimeError(f"Layer 1 optimization failed: {str(e)}")
    
    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        return 5.0  # Optimization typically takes ~5 seconds