"""
Modular Validation Framework

This module provides a modular validation framework that replaces the monolithic TesterCore.
Enables dependency-aware execution of individual validation layers with custom parameters.
"""

# Core orchestrator
from .orchestrator import ValidationOrchestrator

# Base infrastructure
from .base import *

# Layer implementations
from .layers import *

# Backward compatibility alias (will be deprecated later)
TesterCore = ValidationOrchestrator

__all__ = [
    # Core orchestrator
    'ValidationOrchestrator',
    'TesterCore',  # Backward compatibility
    
    # Base classes
    'LayerExecutionContext',
    'BaseValidationLayer',
    
    # Configuration classes
    'OptimizationLayerConfig',
    'PermutationLayerConfig', 
    'WalkForwardLayerConfig',
    'WFPermutationLayerConfig',
    'PositionSizingLayerConfig',
    'MonkeyTestLayerConfig',
    'WindowType',
    
    # Layer implementations
    'OptimizationLayer',
    'PermutationLayer',
    'WalkForwardLayer', 
    'WFPermutationLayer',
    'PositionSizingLayer',
    'MonkeyTestLayer'
]