"""
Statistical Simulation Module for Trading Strategy Validation

This module provides comprehensive statistical testing and simulation capabilities
for trading strategy validation, including:

Phase 6.1: Bootstrap Engine and Statistical Tests
- Distribution-free bootstrap testing with autocorrelation detection
- Confidence intervals (percentile, bias-corrected, BCa)
- Statistical tests integration with SciPy

Phase 6.2: Romano-Wolf FWER and Multiple Testing
- Romano-Wolf step-down procedure for Family-Wise Error Rate control
- Benjamini-Hochberg FDR control as alternative
- Multiple hypothesis families (returns vs zero, pairwise, best vs rest)
- Unified strategy validation interface

Phase 6.3: Advanced Simulation Methods
- Westfall-Young procedures for enhanced FWER control
- Adaptive FDR methods for sequential testing
- Bayesian multiple testing approaches
- Performance optimization for large hypothesis sets
- Streaming algorithms and GPU acceleration
"""

from dataclasses import dataclass
from typing import List

from src.simulation.advanced_optimization import (
    GPUAcceleration,
    MemoryEfficientCache,
    OptimizationConfig,
    ParallelBootstrapEngine,
    PerformanceMetrics,
    auto_optimize_config,
    estimate_computational_complexity,
)
from src.simulation.autocorr_detection import AutocorrelationDetector
from src.simulation.block_bootstrap_aggregator import BlockBootstrapAggregateResult, BlockBootstrapAggregator

# Phase 6.1: Bootstrap Engine and Core Testing
from src.simulation.bootstrap_engine import BootstrapEngine, BootstrapResult
from src.simulation.hypothesis_families import BootstrapNullGenerator, HypothesisFamily

# Phase 6.1.5: Monte Carlo Engine for Trading-Specific Permutation Testing
from src.simulation.monte_carlo_engine import MonteCarloEngine, MonteCarloResult
from src.simulation.multiple_testing import StrategyValidationResult, StrategyValidator

# P7b: White's Reality Check / Hansen's SPA — its OWN construction, never blended
# with the Eq-5 panel (see the module docstring).
from src.simulation.reality_check import RealityCheckResult, reality_check_p_value

# Phase 6.2: Romano-Wolf FWER and Multiple Testing
from src.simulation.romano_wolf import (
    BenjaminiHochbergFDR,
    FDRResult,
    MultipleTestingController,
    MultipleTestingResult,
    RomanoWolfProcedure,
    RomanoWolfResult,
    StepdownDecision,
    romano_wolf_stepdown,
)

# Phase 6.3: Advanced Simulation Methods
from src.simulation.westfall_young import (
    AdaptiveFDRProcedure,
    AdaptiveFDRResult,
    BayesianMultipleTesting,
    WestfallYoungProcedure,
    WestfallYoungResult,
)

# Convenience functions and high-level interfaces
__all__ = [
    # P0_FOUNDATION: Block Bootstrap Aggregator
    "BlockBootstrapAggregator",
    "BlockBootstrapAggregateResult",
    # Phase 6.1: Bootstrap Engine
    "BootstrapEngine",
    "BootstrapResult",
    "AutocorrelationDetector",
    # Phase 6.1.5: Monte Carlo Engine
    "MonteCarloEngine",
    "MonteCarloResult",
    # Phase 6.2: Multiple Testing
    "RomanoWolfProcedure",
    "BenjaminiHochbergFDR",
    "MultipleTestingController",
    "RomanoWolfResult",
    "FDRResult",
    "MultipleTestingResult",
    "StepdownDecision",
    "romano_wolf_stepdown",
    # P7b: White's Reality Check / Hansen's SPA (its own construction)
    "RealityCheckResult",
    "reality_check_p_value",
    "BootstrapNullGenerator",
    "HypothesisFamily",
    "StrategyValidator",
    "StrategyValidationResult",
    # Phase 6.3: Advanced Methods
    "WestfallYoungProcedure",
    "WestfallYoungResult",
    "AdaptiveFDRProcedure",
    "AdaptiveFDRResult",
    "BayesianMultipleTesting",
    "ParallelBootstrapEngine",
    "MemoryEfficientCache",
    "GPUAcceleration",
    "OptimizationConfig",
    "PerformanceMetrics",
    "estimate_computational_complexity",
    "auto_optimize_config",
]

# Version and metadata
__version__ = "6.3.0"
__author__ = "Trading Factory Development Team"
__description__ = "Advanced statistical simulation and multiple testing for trading strategies"

# Configuration and defaults
DEFAULT_CONFIG = {
    "alpha": 0.05,
    "n_bootstrap": 1000,
    "method": "auto",
    "random_state": None,
    "optimization": {"use_parallel": True, "memory_limit_gb": 8.0, "approximation_threshold": 10000},
}


def get_version() -> str:
    """Get the current module version."""
    return __version__


@dataclass(frozen=True)
class AvailableMethods:
    """Statistical methods offered by this package, by category."""

    bootstrap_methods: List[str]
    multiple_testing: List[str]
    adaptive_fdr: List[str]
    bayesian_methods: List[str]
    streaming_methods: List[str]
    optimization: List[str]


def list_available_methods() -> AvailableMethods:
    """List all available statistical methods by category."""
    return AvailableMethods(
        bootstrap_methods=["simple", "block", "stationary", "moving_block"],
        multiple_testing=["romano_wolf", "fdr_bh", "westfall_young"],
        adaptive_fdr=["storey", "bootstrap", "two_stage"],
        bayesian_methods=["beta_uniform", "spike_slab", "normal_mixture"],
        streaming_methods=["alpha_investing", "lord", "addis"],
        optimization=["parallel", "gpu", "streaming", "approximation"],
    )


def create_default_validator(alpha: float = 0.05, method: str = "auto", **kwargs) -> StrategyValidator:
    """Create a strategy validator with sensible defaults."""
    return StrategyValidator(
        alpha=alpha,
        method=method,
        n_bootstrap=DEFAULT_CONFIG["n_bootstrap"],
        random_state=DEFAULT_CONFIG["random_state"],
        **kwargs,
    )


# D3 cache-token registration (P3). Runs AFTER every submodule above has loaded, so the
# src.core import inside these helpers can no longer re-enter a partially initialized
# src.simulation (the cycle that poisoned sys.modules when a test imported
# src.simulation.* first). Any import path into this package registers the P3 tokens
# before a fingerprint can be computed, preserving the D3 stale-hit guarantee.
from src.simulation.autocorr_detection import ensure_autocorr_tokens_registered as _ensure_autocorr_tokens
from src.simulation.hypothesis_families import (
    ensure_shared_index_null_token_registered as _ensure_shared_index_null_token,
)
from src.simulation.monte_carlo_engine import ensure_gap_permutation_token_registered as _ensure_gap_token
from src.simulation.monte_carlo_engine import (
    ensure_portfolio_permutation_token_registered as _ensure_portfolio_permutation_token,
)
from src.simulation.reality_check import ensure_reality_check_token_registered as _ensure_reality_check_token
from src.simulation.resampling import ensure_resampling_pvalue_token_registered as _ensure_resampling_pvalue_token
from src.simulation.romano_wolf import ensure_rw_studentized_token_registered as _ensure_rw_studentized_token
from src.simulation.westfall_young import ensure_wy_maxt_token_registered as _ensure_wy_maxt_token

_ensure_resampling_pvalue_token()
_ensure_autocorr_tokens()
_ensure_gap_token()
_ensure_portfolio_permutation_token()
_ensure_shared_index_null_token()
_ensure_rw_studentized_token()
_ensure_wy_maxt_token()
_ensure_reality_check_token()
