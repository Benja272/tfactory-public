"""
Abstract base class for validation layers.

This module provides the BaseValidationLayer class that defines the
common interface and behavior for all validation layers.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional, Dict
from .execution_context import LayerExecutionContext


class BaseValidationLayer(ABC):
    """
    Abstract base class for validation layers.
    
    Each layer is responsible for:
    1. Checking cache for existing results
    2. Executing validation logic
    3. Saving results to cache
    4. Returning standardized results
    """
    
    def __init__(self, layer_name: str, cache_key: str):
        self.layer_name = layer_name
        self.cache_key = cache_key
    
    def execute(
        self, 
        context: LayerExecutionContext, 
        **layer_params
    ) -> Any:
        """
        Execute validation layer with caching.
        
        Args:
            context: Shared execution context
            **layer_params: Layer-specific parameters
            
        Returns:
            Layer-specific validation results
        """
        if context.enable_logging:
            print(f"🔍 Executing {self.layer_name}...")
        
        # Check persistent cache first
        cached_result = self._check_persistent_cache(context)
        if cached_result is not None:
            if context.enable_logging:
                print(f"   ✅ Loaded from persistent cache")
            return cached_result
        
        # Check memory cache
        memory_cache = context.get_memory_cache()
        if self.cache_key in memory_cache:
            if context.enable_logging:
                print(f"   ⚡ Loaded from memory cache")
            return memory_cache[self.cache_key]
        
        # Execute layer logic
        result = self._execute_layer(context, **layer_params)
        
        # Cache the result
        memory_cache[self.cache_key] = result
        self._save_to_persistent_cache(context, result)
        
        if context.enable_logging:
            print(f"   ✅ {self.layer_name} completed")
        
        return result
    
    @abstractmethod
    def _execute_layer(
        self, 
        context: LayerExecutionContext, 
        **layer_params
    ) -> Any:
        """Execute the core validation logic for this layer."""
        pass
    
    def _check_persistent_cache(
        self, 
        context: LayerExecutionContext
    ) -> Optional[Any]:
        """Check persistent cache for existing results."""
        if (context.persistent_cache is None or 
            context.strategy_fingerprint is None):
            return None
        
        return context.persistent_cache.load_phase_result(
            context.strategy_fingerprint, 
            self.cache_key
        )
    
    def _save_to_persistent_cache(
        self, 
        context: LayerExecutionContext, 
        result: Any
    ):
        """Save result to persistent cache."""
        if (context.persistent_cache is None or 
            context.strategy_fingerprint is None):
            return
        
        # Estimate computation time (can be overridden by subclasses)
        computation_time = self._estimate_computation_time()
        
        context.persistent_cache.save_phase_result(
            context.strategy_fingerprint,
            self.cache_key,
            result,
            computation_time
        )
    
    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        return 1.0  # Default 1 second, override in subclasses