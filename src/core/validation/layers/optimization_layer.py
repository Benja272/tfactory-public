"""
Layer 1: In-Sample Optimization

This layer performs parameter optimization on in-sample data (first 10% of dataset).
Extracted from TesterCore.run_comprehensive_validation() lines 1882-1947.
"""

from typing import Dict, Any, Optional
from pathlib import Path
from ..base.layer_base import BaseValidationLayer
from ..base.execution_context import LayerExecutionContext
from ..base.config_classes import OptimizationLayerConfig
from ....logger_instance import validation_logger
from ....visualization.generators.phase_generators.optimization_report_generator import OptimizationReportGenerator
from src.core.result_types.optimization_results import OptimizationResult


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
        config: OptimizationLayerConfig,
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
                
                # Generate Phase 1 detailed report if enabled and output directory available
                if context.enable_phase_reports and context.output_dir:
                    validation_logger.log_operation("Generating Phase 1 report...")
                    try:
                        report_path = self._generate_phase_report(context, optimization_result)
                        if report_path:
                            validation_logger.log_operation(f"Phase 1 report generated: {report_path}")
                            result['detailed_report_path'] = str(report_path)  # Store full path for debugging
                        else:
                            validation_logger.log_operation("Phase 1 report generation returned None")
                    except Exception as e:
                        validation_logger.log_operation(f"Phase 1 report generation failed with error: {e}")
                        print(f"DEBUG: Report generation exception: {e}")
                        import traceback
                        traceback.print_exc()
                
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
    
    def _generate_phase_report(
        self, 
        context: LayerExecutionContext, 
        optimization_result: OptimizationResult
    ) -> Optional[Path]:
        """
        Generate detailed Phase 1 optimization report.
        
        Args:
            context: Execution context with strategy info
            optimization_result: Results from optimization
            
        Returns:
            Path to generated report or None if failed
        """
        try:
            # Create report generator
            report_generator = OptimizationReportGenerator()
            
            # Build strategy info for report
            strategy_info = {
                'name': context.strategy_name or 'Unknown Strategy',
                'description': f'Phase 1 optimization using {context.optimizer.__class__.__name__}',
                'parameters': optimization_result.best_params
            }
            
            # Generate report path
            strategy_safe_name = strategy_info['name'].replace(' ', '_').lower()
            if context.output_dir is None:
                raise ValueError("Output directory is not set")
            report_path = context.output_dir / f"{strategy_safe_name}_phase1_optimization.html"
            
            # Generate the report
            generated_path = report_generator.generate_phase_report(
                optimization_result=optimization_result,
                output_path=report_path,
                strategy_info=strategy_info,
                ohlc_data=context.data,  # Original data for price charts
                title=f"{strategy_info['name']} - Phase 1: In-Sample Optimization"
            )
            
            validation_logger.log_operation(f"Generated Phase 1 report: {generated_path.name}")
            return generated_path
            
        except Exception as e:
            print(f"DEBUG: Exception caught in _generate_phase_report: {e}")
            print(f"DEBUG: Exception type: {type(e)}")
            import traceback
            traceback.print_exc()
            validation_logger.log_operation(f"Failed to generate Phase 1 report: {str(e)}")
            return None
    
    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        return 5.0  # Optimization typically takes ~5 seconds