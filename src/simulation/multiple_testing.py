"""
Multiple Testing Integration Module

This module provides a unified interface for multiple testing procedures,
integrating Romano-Wolf FWER control, Benjamini-Hochberg FDR control,
and various hypothesis families for trading strategy validation.
"""

import numpy as np
from typing import List, Optional, Dict, Union, Tuple, Any
from dataclasses import dataclass

from .romano_wolf import (
    MultipleTestingController, 
    MultipleTestingResult,
    RomanoWolfProcedure,
    BenjaminiHochbergFDR
)
from .hypothesis_families import HypothesisFamilies, HypothesisFamily, BootstrapNullGenerator
from .bootstrap_engine import BootstrapEngine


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
    High-level validator for multiple trading strategies.
    
    Provides a simple interface for validating multiple strategies with
    automatic hypothesis family creation and multiple testing correction.
    """
    
    def __init__(
        self,
        alpha: float = 0.05,
        method: str = 'auto',
        bootstrap_method: str = 'auto',
        n_bootstrap: int = 5000,
        random_state: Optional[int] = None
    ):
        """
        Initialize strategy validator.
        
        Args:
            alpha: Significance level (default 0.05)
            method: Multiple testing method ('romano_wolf', 'fdr_bh', 'auto')
            bootstrap_method: Bootstrap method ('simple', 'block', 'auto')
            n_bootstrap: Number of bootstrap samples
            random_state: Random seed for reproducibility
        """
        self.alpha = alpha
        self.method = method
        self.bootstrap_method = bootstrap_method
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state
        
        # Initialize components
        self.controller = MultipleTestingController(
            alpha=alpha, 
            method=method, 
            random_state=random_state
        )
        self.bootstrap_engine = BootstrapEngine(
            use_scipy=True,
            random_state=random_state
        )
        self.null_generator = BootstrapNullGenerator(random_state=random_state)
    
    def validate_strategy_returns(
        self,
        returns_matrix: Union[np.ndarray, Dict[str, np.ndarray]],
        strategy_names: Optional[List[str]] = None,
        hypothesis_family: str = 'returns_vs_zero',
        null_mean: float = 0.0,
        confidence_level: float = 0.95
    ) -> StrategyValidationResult:
        """
        Validate multiple trading strategy returns.
        
        Args:
            returns_matrix: Strategy returns as matrix (N x S) or dict of arrays
            strategy_names: Optional names for strategies
            hypothesis_family: Type of hypothesis family ('returns_vs_zero', 'pairwise', 'best_vs_rest')
            null_mean: Null hypothesis mean for returns_vs_zero family
            confidence_level: Confidence level for analysis
            
        Returns:
            StrategyValidationResult with comprehensive validation results
        """
        # Convert input to standard format
        if isinstance(returns_matrix, dict):
            strategy_names = list(returns_matrix.keys())
            returns_matrix = np.column_stack([returns_matrix[name] for name in strategy_names])
        
        if returns_matrix.ndim == 1:
            returns_matrix = returns_matrix.reshape(-1, 1)
        
        n_obs, n_strategies = returns_matrix.shape
        
        if strategy_names is None:
            strategy_names = [f"Strategy_{i+1}" for i in range(n_strategies)]
        
        # Create hypothesis family
        if hypothesis_family == 'returns_vs_zero':
            family = HypothesisFamilies.returns_vs_zero(
                returns_matrix, strategy_names, null_mean
            )
        elif hypothesis_family == 'pairwise':
            family = HypothesisFamilies.pairwise_comparisons(
                returns_matrix, strategy_names, 'all_pairs'
            )
        elif hypothesis_family == 'best_vs_rest':
            family = HypothesisFamilies.best_vs_rest(
                returns_matrix, strategy_names, 'mean'
            )
        else:
            raise ValueError(f"Unknown hypothesis family: {hypothesis_family}")
        
        # Generate bootstrap null distributions
        bootstrap_nulls = self.null_generator.generate_null_distribution(
            returns_matrix=returns_matrix,
            hypothesis_family=family,
            n_bootstrap=self.n_bootstrap,
            method='permutation'
        )
        
        # Apply multiple testing correction
        result = self.controller.control_error_rate(
            test_statistics=family.test_statistics,
            bootstrap_null_distributions=bootstrap_nulls,
            hypothesis_descriptions=family.descriptions,
            alternative='two-sided'
        )
        
        # Analyze results
        if hypothesis_family == 'returns_vs_zero':
            significant_strategies = [strategy_names[i] for i in result.rejected_hypotheses]
            insignificant_strategies = [
                strategy_names[i] for i in range(n_strategies) 
                if i not in result.rejected_hypotheses
            ]
        else:
            # For pairwise or best_vs_rest, extract strategy names from descriptions
            significant_strategies = self._extract_significant_strategies(
                result.rejected_hypotheses, family.descriptions, strategy_names
            )
            insignificant_strategies = [
                name for name in strategy_names 
                if name not in significant_strategies
            ]
        
        # Compute summary statistics
        summary_stats = self._compute_summary_statistics(
            returns_matrix, strategy_names, result
        )
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            result, significant_strategies, insignificant_strategies, summary_stats
        )
        
        return StrategyValidationResult(
            original_result=result,
            significant_strategies=significant_strategies,
            insignificant_strategies=insignificant_strategies,
            summary_statistics=summary_stats,
            recommendations=recommendations
        )
    
    def compare_multiple_strategies(
        self,
        strategy_returns: Dict[str, np.ndarray],
        comparison_type: str = 'all_pairs',
        method_override: Optional[str] = None
    ) -> StrategyValidationResult:
        """
        Compare multiple strategies using pairwise testing.
        
        Args:
            strategy_returns: Dictionary of strategy name -> returns array
            comparison_type: 'all_pairs' or 'vs_first'
            method_override: Override default multiple testing method
            
        Returns:
            StrategyValidationResult with pairwise comparison results
        """
        strategy_names = list(strategy_returns.keys())
        returns_matrix = np.column_stack([strategy_returns[name] for name in strategy_names])
        
        # Use pairwise hypothesis family
        family = HypothesisFamilies.pairwise_comparisons(
            returns_matrix, strategy_names, comparison_type
        )
        
        # Generate bootstrap null distributions
        bootstrap_nulls = self.null_generator.generate_null_distribution(
            returns_matrix=returns_matrix,
            hypothesis_family=family,
            n_bootstrap=self.n_bootstrap,
            method='permutation'
        )
        
        # Override method if specified
        if method_override:
            original_method = self.controller.method
            self.controller.method = method_override
        
        try:
            # Apply multiple testing correction
            result = self.controller.control_error_rate(
                test_statistics=family.test_statistics,
                bootstrap_null_distributions=bootstrap_nulls,
                hypothesis_descriptions=family.descriptions,
                alternative='two-sided'
            )
        finally:
            # Restore original method
            if method_override:
                self.controller.method = original_method
        
        # Extract significant pairs
        significant_pairs = [
            family.descriptions[i] for i in result.rejected_hypotheses
        ]
        
        # For pairwise comparisons, all strategies might be involved
        all_strategies = set(strategy_names)
        mentioned_strategies = set()
        for pair in significant_pairs:
            # Extract strategy names from descriptions
            for name in strategy_names:
                if name in pair:
                    mentioned_strategies.add(name)
        
        significant_strategies = list(mentioned_strategies)
        insignificant_strategies = list(all_strategies - mentioned_strategies)
        
        # Compute summary statistics
        summary_stats = self._compute_summary_statistics(
            returns_matrix, strategy_names, result
        )
        summary_stats['significant_pairs'] = significant_pairs
        
        # Generate recommendations
        recommendations = self._generate_pairwise_recommendations(
            significant_pairs, strategy_names, summary_stats
        )
        
        return StrategyValidationResult(
            original_result=result,
            significant_strategies=significant_strategies,
            insignificant_strategies=insignificant_strategies,
            summary_statistics=summary_stats,
            recommendations=recommendations
        )
    
    def validate_significance_levels(
        self,
        strategy_returns: Dict[str, np.ndarray],
        significance_thresholds: List[float] = [0.01, 0.02, 0.03]
    ) -> StrategyValidationResult:
        """
        Test strategies against multiple significance levels.
        
        Args:
            strategy_returns: Dictionary of strategy name -> returns array
            significance_thresholds: List of return thresholds to test
            
        Returns:
            StrategyValidationResult with multi-level significance testing
        """
        strategy_names = list(strategy_returns.keys())
        returns_matrix = np.column_stack([strategy_returns[name] for name in strategy_names])
        
        # Use significance levels hypothesis family
        family = HypothesisFamilies.significance_levels(
            returns_matrix, strategy_names, significance_thresholds
        )
        
        # Generate bootstrap null distributions
        bootstrap_nulls = self.null_generator.generate_null_distribution(
            returns_matrix=returns_matrix,
            hypothesis_family=family,
            n_bootstrap=self.n_bootstrap,
            method='permutation'
        )
        
        # Apply multiple testing correction
        result = self.controller.control_error_rate(
            test_statistics=family.test_statistics,
            bootstrap_null_distributions=bootstrap_nulls,
            hypothesis_descriptions=family.descriptions,
            alternative='greater'  # Testing if returns > threshold
        )
        
        # Analyze which strategies meet which thresholds
        significant_tests = [family.descriptions[i] for i in result.rejected_hypotheses]
        
        # Group by strategy and threshold
        strategy_threshold_map = {}
        for test in significant_tests:
            for name in strategy_names:
                if name in test:
                    if name not in strategy_threshold_map:
                        strategy_threshold_map[name] = []
                    # Extract threshold from description
                    for threshold in significance_thresholds:
                        if str(threshold) in test:
                            strategy_threshold_map[name].append(threshold)
                            break
        
        significant_strategies = list(strategy_threshold_map.keys())
        insignificant_strategies = [
            name for name in strategy_names 
            if name not in significant_strategies
        ]
        
        # Compute summary statistics
        summary_stats = self._compute_summary_statistics(
            returns_matrix, strategy_names, result
        )
        summary_stats['strategy_thresholds'] = strategy_threshold_map
        summary_stats['tested_thresholds'] = significance_thresholds
        
        # Generate recommendations
        recommendations = self._generate_threshold_recommendations(
            strategy_threshold_map, significance_thresholds, summary_stats
        )
        
        return StrategyValidationResult(
            original_result=result,
            significant_strategies=significant_strategies,
            insignificant_strategies=insignificant_strategies,
            summary_statistics=summary_stats,
            recommendations=recommendations
        )
    
    def _extract_significant_strategies(
        self,
        rejected_indices: List[int],
        descriptions: List[str],
        strategy_names: List[str]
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
        self,
        returns_matrix: np.ndarray,
        strategy_names: List[str],
        result: MultipleTestingResult
    ) -> Dict[str, Any]:
        """Compute summary statistics for the validation."""
        n_strategies = len(strategy_names)
        n_rejected = len(result.rejected_hypotheses)
        
        stats = {
            'num_strategies': n_strategies,
            'num_significant': n_rejected,
            'num_insignificant': n_strategies - n_rejected,
            'rejection_rate': n_rejected / result.num_hypotheses if result.num_hypotheses > 0 else 0.0,
            'alpha_level': result.alpha,
            'method_used': result.method_used
        }
        
        # Add power analysis if available
        if result.power_analysis:
            stats.update(result.power_analysis)
        
        # Add strategy performance metrics
        for i, name in enumerate(strategy_names):
            if i < returns_matrix.shape[1]:
                strategy_returns = returns_matrix[:, i]
                stats[f'{name}_mean'] = float(np.mean(strategy_returns))
                stats[f'{name}_std'] = float(np.std(strategy_returns))
                stats[f'{name}_sharpe'] = (
                    float(np.mean(strategy_returns) / np.std(strategy_returns))
                    if np.std(strategy_returns) > 0 else 0.0
                )
        
        return stats
    
    def _generate_recommendations(
        self,
        result: MultipleTestingResult,
        significant_strategies: List[str],
        insignificant_strategies: List[str],
        summary_stats: Dict[str, Any]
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
        if result.method_used == 'romano_wolf':
            recommendations.append(
                f"📊 Romano-Wolf FWER control ensures ≤{result.alpha:.1%} chance of any false positives"
            )
        elif result.method_used == 'fdr_bh':
            fdr_level = summary_stats.get('fdr_level', 0.0)
            recommendations.append(
                f"📊 Benjamini-Hochberg FDR control with {fdr_level:.1%} estimated FDR"
            )
        
        # Power recommendations
        if 'estimated_power' in summary_stats:
            power = summary_stats['estimated_power']
            if power < 0.8:
                recommendations.append(
                    f"⚡ Low statistical power ({power:.1%}). Consider: "
                    f"(1) Collecting more data, (2) Using FDR instead of FWER, (3) Focusing on strongest signals"
                )
        
        # Sample size recommendations
        rejection_rate = summary_stats.get('rejection_rate', 0.0)
        if rejection_rate == 0.0:
            recommendations.append(
                "❌ No significant strategies found. Consider: "
                "(1) Longer observation period, (2) Strategy refinement, (3) Lower significance threshold"
            )
        elif rejection_rate > 0.8:
            recommendations.append(
                "🎯 High rejection rate suggests strong strategy performance. "
                "Consider out-of-sample validation to confirm robustness."
            )
        
        return recommendations
    
    def _generate_pairwise_recommendations(
        self,
        significant_pairs: List[str],
        strategy_names: List[str],
        summary_stats: Dict[str, Any]
    ) -> List[str]:
        """Generate recommendations for pairwise comparisons."""
        recommendations = []
        
        if significant_pairs:
            recommendations.append(
                f"🔄 {len(significant_pairs)} strategy pairs show significant differences"
            )
            for pair in significant_pairs[:3]:  # Show first 3
                recommendations.append(f"   • {pair}")
            if len(significant_pairs) > 3:
                recommendations.append(f"   ... and {len(significant_pairs) - 3} more")
        else:
            recommendations.append(
                "⚖️ No significant differences between strategies detected"
            )
        
        # Recommend focusing on best performers
        best_strategy = None
        best_sharpe = -np.inf
        for name in strategy_names:
            sharpe_key = f'{name}_sharpe'
            if sharpe_key in summary_stats:
                sharpe = summary_stats[sharpe_key]
                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_strategy = name
        
        if best_strategy:
            recommendations.append(
                f"⭐ Consider focusing on {best_strategy} (Sharpe: {best_sharpe:.3f})"
            )
        
        return recommendations
    
    def _generate_threshold_recommendations(
        self,
        strategy_threshold_map: Dict[str, List[float]],
        tested_thresholds: List[float],
        summary_stats: Dict[str, Any]
    ) -> List[str]:
        """Generate recommendations for threshold testing."""
        recommendations = []
        
        if strategy_threshold_map:
            for strategy, thresholds in strategy_threshold_map.items():
                max_threshold = max(thresholds)
                recommendations.append(
                    f"🎯 {strategy} significantly exceeds {max_threshold:.1%} return threshold"
                )
        else:
            min_threshold = min(tested_thresholds)
            recommendations.append(
                f"❌ No strategies significantly exceed {min_threshold:.1%} threshold"
            )
        
        # Suggest threshold adjustments
        num_significant = len(strategy_threshold_map)
        total_strategies = summary_stats.get('num_strategies', 1)
        
        if num_significant / total_strategies < 0.2:
            recommendations.append(
                "💡 Consider lowering thresholds or extending observation period"
            )
        elif num_significant / total_strategies > 0.8:
            recommendations.append(
                "💡 Consider raising thresholds to identify truly exceptional strategies"
            )
        
        return recommendations 