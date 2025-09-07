"""
Phase-specific report generators for modular validation reporting.

Each validation phase can generate its own detailed report that provides
immediate feedback to users without waiting for all phases to complete.
"""

from .base_phase_generator import BasePhaseGenerator
from .optimization_report_generator import OptimizationReportGenerator

__all__ = [
    'BasePhaseGenerator',
    'OptimizationReportGenerator'
]