"""
Phase-specific report generators for modular validation reporting.

Each validation phase can generate its own detailed report that provides
immediate feedback to users without waiting for all phases to complete.
"""

from src.visualization.generators.phase_generators.base_phase_generator import BasePhaseGenerator
from src.visualization.generators.phase_generators.optimization_report_generator import OptimizationReportGenerator
from src.visualization.generators.phase_generators.permutation_report_generator import PermutationReportGenerator
from src.visualization.generators.phase_generators.position_sizing_report_generator import PositionSizingReportGenerator
from src.visualization.generators.phase_generators.walk_forward_report_generator import WalkForwardReportGenerator
from src.visualization.generators.phase_generators.wf_permutation_report_generator import WFPermutationReportGenerator

__all__ = [
    "BasePhaseGenerator",
    "OptimizationReportGenerator",
    "PermutationReportGenerator",
    "WalkForwardReportGenerator",
    "WFPermutationReportGenerator",
    "PositionSizingReportGenerator",
]
