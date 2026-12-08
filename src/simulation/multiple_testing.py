"""
Multiple Testing Integration Module

This module provides a unified interface for multiple testing procedures,
integrating Romano-Wolf FWER control, Benjamini-Hochberg FDR control,
and various hypothesis families for trading strategy validation.
"""

import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.simulation.advanced_optimization import OptimizationConfig, ParallelBootstrapEngine, auto_optimize_config
from src.simulation.bootstrap_engine import BootstrapEngine
from src.simulation.hypothesis_families import (
    BootstrapNullGenerator,
    HypothesisFamilies,
    HypothesisFamily,
    SharedIndexNullPanel,
)
from src.simulation.romano_wolf import MultipleTestingController, MultipleTestingResult


@dataclass
class StrategyValidationResult:
    """Complete validation results for multiple strategies."""

    original_result: MultipleTestingResult
    significant_strategies: List[str]
    insignificant_strategies: List[str]
    summary_statistics: Dict[str, Any]
    recommendations: List[str]


class StrategyValidator:
    """
    High-level validator for multiple trading strategies with GPU acceleration.

    Provides a simple interface for validating multiple strategies with
    automatic hypothesis family creation and multiple testing correction.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        method: str = "auto",
        n_bootstrap: int = 5000,
        use_gpu: bool = True,
        random_state: Optional[int] = None,
    ):
        """
        Initialize strategy validator.

        Args:
            alpha: Significance level (default 0.05)
            method: Multiple testing method ('romano_wolf', 'fdr_bh', 'auto')
            n_bootstrap: Number of bootstrap samples
            use_gpu: Whether to use GPU acceleration
            random_state: Random seed for reproducibility
        """
        self.alpha = alpha
        self.method = method
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state

        # Initialize components
        self.controller = MultipleTestingController(alpha=alpha, method=method, random_state=random_state)

        # Use new bootstrap engine with GPU support
        self.bootstrap_engine = BootstrapEngine(use_gpu=use_gpu, random_state=random_state)

        self.null_generator = BootstrapNullGenerator(random_state=random_state, use_gpu=use_gpu)

        # Last null panel produced by validate_strategy_returns: the Eq-5
        # ingredients a step-down procedure consumes instead of forking its own null.
        self.last_null_panel: Optional[SharedIndexNullPanel] = None

        # Optimization engine, kept for auto_optimize_for_problem_size only. Null
        # generation never routes through it (see validate_strategy_returns).
        self.optimization_config = OptimizationConfig(use_gpu=use_gpu, random_state=random_state)
        self.parallel_engine = ParallelBootstrapEngine(self.optimization_config)

    def validate_strategy_returns(
        self,
        returns_matrix: Union[np.ndarray, Dict[str, np.ndarray]],
        strategy_names: Optional[List[str]] = None,
        hypothesis_family: str = "returns_vs_zero",
        null_mean: float = 0.0,
    ) -> StrategyValidationResult:
        """
        Validate multiple trading strategy returns.

        Args:
            returns_matrix: Strategy returns as matrix (N x S) or dict of arrays
            strategy_names: Optional names for strategies
            hypothesis_family: Type of hypothesis family ('returns_vs_zero', 'pairwise', 'best_vs_rest')
            null_mean: Null hypothesis mean for returns_vs_zero family

        Returns:
            StrategyValidationResult with comprehensive validation results
        """
        # Cleared FIRST, before anything can raise. Publishing it only on success
        # was not enough: a run that failed anywhere — in generation, in the
        # correction, or on the input guards below — left the PREVIOUS run's panel
        # in place, and a caller reading `last_null_panel` after the failure would
        # take a stale panel for the current one. `None` is the honest answer to
        # "what did the run that just failed produce".
        self.last_null_panel = None

        # Convert input to standard format
        if isinstance(returns_matrix, dict):
            strategy_names = list(returns_matrix.keys())
            returns_matrix = np.column_stack([returns_matrix[name] for name in strategy_names])

        if returns_matrix.ndim == 1:
            returns_matrix = returns_matrix.reshape(-1, 1)

        n_obs, n_strategies = returns_matrix.shape

        # Minimum sample size validation for reliable strategy validation
        if n_obs < 30:
            raise ValueError(
                f"Strategy validation requires minimum 30 observations per strategy for statistical reliability, "
                f"got {n_obs}. Multiple testing procedures become unreliable with insufficient data."
            )

        if n_obs < 50:
            warnings.warn(
                f"Strategy validation with {n_obs} observations may produce unreliable results. "
                f"Statistical power and FWER control improve with larger samples (recommended minimum: 50+).",
                UserWarning,
                stacklevel=2,
            )

        # Minimum strategies validation for meaningful multiple testing
        if n_strategies < 2:
            raise ValueError(
                f"Multiple strategy validation requires minimum 2 strategies, got {n_strategies}. "
                f"Single strategy testing does not require multiple testing correction."
            )

        if strategy_names is None:
            strategy_names = [f"Strategy_{i + 1}" for i in range(n_strategies)]

        family = self._build_family(hypothesis_family, returns_matrix, strategy_names, null_mean)
        result = self._run_correction(returns_matrix, family)

        significant_strategies, insignificant_strategies = self._split_strategies(
            result, family, hypothesis_family, strategy_names, n_strategies
        )

        # Compute summary statistics
        summary_stats = self._compute_summary_statistics(returns_matrix, strategy_names, result)

        # Generate recommendations
        recommendations = self._generate_recommendations(
            result, significant_strategies, insignificant_strategies, summary_stats
        )

        return StrategyValidationResult(
            original_result=result,
            significant_strategies=significant_strategies,
            insignificant_strategies=insignificant_strategies,
            summary_statistics=summary_stats,
            recommendations=recommendations,
        )

    def _build_family(
        self,
        hypothesis_family: str,
        returns_matrix: np.ndarray,
        strategy_names: List[str],
        null_mean: float,
    ) -> HypothesisFamily:
        """Construct the named hypothesis family over the strategy returns."""
        if hypothesis_family == "returns_vs_zero":
            return HypothesisFamilies.returns_vs_zero(returns_matrix, strategy_names, null_mean)
        elif hypothesis_family == "pairwise":
            return HypothesisFamilies.pairwise_comparisons(returns_matrix, strategy_names, "all_pairs")
        elif hypothesis_family == "best_vs_rest":
            return HypothesisFamilies.best_vs_rest(returns_matrix, strategy_names, "mean")
        else:
            raise ValueError(f"Unknown hypothesis family: {hypothesis_family}")

    def _run_correction(self, returns_matrix: np.ndarray, family: HypothesisFamily) -> MultipleTestingResult:
        """Generate the shared-index null panel and apply the multiple-testing correction to it."""
        # One shared-index null panel for every problem size (D6, registry item
        # 15.1). The former `n_strategies * n_bootstrap > 5000` branch switched to
        # per-column resampling, which silently manufactured independence between
        # strategies and made the same portfolio get a different answer depending
        # on how many strategies were passed.
        #
        # The RAW matrix goes in. The generator owns the null: it imposes mean = 0
        # itself, at the studentization step. Centering here as well subtracted the
        # mean twice and left the panel's whole observed side at 0, which is the
        # side P7b's step-down needs.
        null_panel = self.null_generator.generate_null_panel(
            returns_matrix=returns_matrix,
            hypothesis_family=family,
            n_bootstrap=self.n_bootstrap,
            method="residual_bootstrap",
        )

        # The panel IS the correction's input, both sides of it (P7b task 7b.5).
        # Romano-Wolf reads `observed_statistics` and `studentized_null_statistics`
        # off it rather than being handed two loose arrays, so the studentization
        # and the null cannot come from different places. `test_statistics` and
        # `bootstrap_null_distributions` are still passed for the FDR branch, which
        # needs per-hypothesis p-values rather than a step-down.
        result = self.controller.control_error_rate(
            test_statistics=family.test_statistics,
            bootstrap_null_distributions=null_panel.null_statistics,
            hypothesis_descriptions=family.descriptions,
            alternative="two-sided",
            null_panel=null_panel,
        )

        # Published only once the correction it fed has succeeded.
        self.last_null_panel = null_panel

        return result

    def _split_strategies(
        self,
        result: MultipleTestingResult,
        family: HypothesisFamily,
        hypothesis_family: str,
        strategy_names: List[str],
        n_strategies: int,
    ) -> Tuple[List[str], List[str]]:
        """Partition strategy names into (significant, insignificant) from the rejected hypotheses."""
        if hypothesis_family == "returns_vs_zero":
            significant_strategies = [strategy_names[i] for i in result.rejected_hypotheses]
            insignificant_strategies = [
                strategy_names[i] for i in range(n_strategies) if i not in result.rejected_hypotheses
            ]
        else:
            # For pairwise or best_vs_rest, extract strategy names from descriptions
            significant_strategies = self._extract_significant_strategies(
                result.rejected_hypotheses, family.descriptions, strategy_names
            )
            insignificant_strategies = [name for name in strategy_names if name not in significant_strategies]
        return significant_strategies, insignificant_strategies

    def auto_optimize_for_problem_size(
        self, n_strategies: int, n_observations: int, available_memory_gb: float = 8.0
    ) -> None:
        """
        Automatically optimize configuration for problem size.

        Args:
            n_strategies: Number of strategies to test
            n_observations: Number of observations per strategy
            available_memory_gb: Available memory in GB
        """
        self.optimization_config = auto_optimize_config(n_strategies, self.n_bootstrap, available_memory_gb)
        self.parallel_engine = ParallelBootstrapEngine(self.optimization_config)

    def _extract_significant_strategies(
        self, rejected_indices: List[int], descriptions: List[str], strategy_names: List[str]
    ) -> List[str]:
        """Extract strategy names from rejected hypothesis descriptions."""
        significant = set()
        for idx in rejected_indices:
            description = descriptions[idx]
            for name in strategy_names:
                if name in description:
                    significant.add(name)
        return list(significant)

    def _compute_summary_statistics(
        self, returns_matrix: np.ndarray, strategy_names: List[str], result: MultipleTestingResult
    ) -> Dict[str, Any]:
        """Compute summary statistics for the validation."""
        n_strategies = len(strategy_names)
        n_rejected = len(result.rejected_hypotheses)

        stats = {
            "num_strategies": n_strategies,
            "num_significant": n_rejected,
            "num_insignificant": n_strategies - n_rejected,
            "rejection_rate": n_rejected / result.num_hypotheses if result.num_hypotheses > 0 else 0.0,
            "alpha_level": result.alpha,
            "method_used": result.method_used,
        }

        # Add power analysis if available
        if result.power_analysis:
            stats.update(result.power_analysis)

        # Add strategy performance metrics
        for i, name in enumerate(strategy_names):
            if i < returns_matrix.shape[1]:
                strategy_returns = returns_matrix[:, i]
                stats[f"{name}_mean"] = float(np.mean(strategy_returns))
                stats[f"{name}_std"] = float(np.std(strategy_returns))
                stats[f"{name}_sharpe"] = (
                    float(np.mean(strategy_returns) / np.std(strategy_returns)) if np.std(strategy_returns) > 0 else 0.0
                )

        return stats

    def _generate_recommendations(
        self,
        result: MultipleTestingResult,
        significant_strategies: List[str],
        insignificant_strategies: List[str],
        summary_stats: Dict[str, Any],
    ) -> List[str]:
        """Generate actionable recommendations based on results."""
        recommendations = []

        if significant_strategies:
            recommendations.append(
                f"✓ {len(significant_strategies)} strategies show statistically significant returns: "
                f"{', '.join(significant_strategies)}"
            )

        if insignificant_strategies:
            recommendations.append(
                f"⚠ {len(insignificant_strategies)} strategies lack statistical significance: "
                f"{', '.join(insignificant_strategies)}"
            )

        # Method-specific recommendations
        if result.method_used == "romano_wolf":
            recommendations.append(
                f"📊 Romano-Wolf FWER control ensures ≤{result.alpha:.1%} chance of any false positives"
            )
        elif result.method_used == "fdr_bh":
            fdr_level = summary_stats.get("fdr_level", 0.0)
            recommendations.append(f"📊 Benjamini-Hochberg FDR control with {fdr_level:.1%} estimated FDR")

        # No power recommendation. The key it read can never be written: the
        # Romano-Wolf branch emits an empty power_analysis (D8 — the procedure only
        # ever sees a null, so any power number would be a size wearing power's
        # name) and the FDR branch emits fdr_level. A dead branch that LOOKS like it
        # warns about low power is worse than no warning: a reader trusts it to fire.

        # Sample size recommendations
        rejection_rate = summary_stats.get("rejection_rate", 0.0)
        if rejection_rate == 0.0:
            recommendations.append(
                "❌ No significant strategies found. Consider: "
                "(1) Longer observation period, (2) Strategy refinement, (3) Lower significance threshold"
            )
        elif rejection_rate > 0.8:
            recommendations.append(
                "🎯 High rejection rate suggests strong performance. "
                "Consider out-of-sample validation to confirm robustness."
            )

        return recommendations


def quick_validate_strategies(
    strategy_returns: Dict[str, np.ndarray], alpha: float = 0.05, method: str = "auto", use_gpu: bool = True
) -> StrategyValidationResult:
    """
    Quick validation function for multiple strategies.

    Args:
        strategy_returns: Dictionary of strategy name -> returns array
        alpha: Significance level
        method: Multiple testing method
        use_gpu: Whether to use GPU acceleration

    Returns:
        StrategyValidationResult with validation results
    """
    # Basic validation before creating validator
    if len(strategy_returns) < 2:
        raise ValueError(
            f"Quick strategy validation requires minimum 2 strategies, "
            f"got {len(strategy_returns)}. Single strategy does not require multiple testing."
        )

    # Check minimum observations per strategy
    min_obs = min(len(returns) for returns in strategy_returns.values())
    if min_obs < 30:
        raise ValueError(
            f"Quick strategy validation requires minimum 30 observations per strategy, "
            f"minimum found: {min_obs}. Insufficient data for reliable statistical inference."
        )

    validator = StrategyValidator(alpha=alpha, method=method, use_gpu=use_gpu)

    return validator.validate_strategy_returns(returns_matrix=strategy_returns, hypothesis_family="returns_vs_zero")
