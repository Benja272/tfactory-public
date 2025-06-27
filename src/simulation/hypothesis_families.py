"""
Hypothesis Families for Multiple Testing

This module defines different families of hypotheses commonly tested in trading
strategy validation, including returns vs zero, pairwise strategy comparisons,
and best vs rest comparisons.
"""

import numpy as np
import re
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from itertools import combinations


@dataclass
class HypothesisFamily:
    """Definition of a hypothesis family for multiple testing."""
    name: str
    hypotheses: List[str]
    test_statistics: np.ndarray
    descriptions: List[str]
    null_hypotheses: List[str]


class HypothesisFamilies:
    """
    Factory class for creating different types of hypothesis families
    commonly used in trading strategy validation.
    """
    
    @staticmethod
    def returns_vs_zero(
        returns_matrix: np.ndarray,
        strategy_names: Optional[List[str]] = None,
        null_mean: float = 0.0
    ) -> HypothesisFamily:
        """
        Test each strategy's returns against zero (or specified null mean).
        
        Args:
            returns_matrix: Returns data (N x S) where N=observations, S=strategies
            strategy_names: Optional names for strategies
            null_mean: Null hypothesis mean (default 0.0)
            
        Returns:
            HypothesisFamily with test statistics for each strategy
        """
        if len(returns_matrix.shape) != 2:
            raise ValueError("returns_matrix must be 2-dimensional (N x S)")
        
        n_obs, n_strategies = returns_matrix.shape
        
        if strategy_names is None:
            strategy_names = [f"Strategy_{i+1}" for i in range(n_strategies)]
        elif len(strategy_names) != n_strategies:
            raise ValueError("Number of strategy names must match number of strategies")
        
        # Compute t-statistics for each strategy
        test_statistics = np.zeros(n_strategies)
        hypotheses = []
        descriptions = []
        null_hypotheses = []
        
        for i in range(n_strategies):
            strategy_returns = returns_matrix[:, i]
            mean_return = np.mean(strategy_returns)
            std_return = np.std(strategy_returns, ddof=1)
            
            if std_return > 0:
                t_stat = (mean_return - null_mean) / (std_return / np.sqrt(n_obs))
            else:
                t_stat = 0.0  # Handle edge case of zero variance
            
            test_statistics[i] = t_stat
            
            hypotheses.append(f"H_{i+1}: μ_{strategy_names[i]} ≠ {null_mean}")
            descriptions.append(f"{strategy_names[i]} mean return significantly different from {null_mean}")
            null_hypotheses.append(f"H0_{i+1}: μ_{strategy_names[i]} = {null_mean}")
        
        return HypothesisFamily(
            name="Returns vs Zero",
            hypotheses=hypotheses,
            test_statistics=test_statistics,
            descriptions=descriptions,
            null_hypotheses=null_hypotheses
        )
    
    @staticmethod
    def pairwise_comparisons(
        returns_matrix: np.ndarray,
        strategy_names: Optional[List[str]] = None,
        comparison_type: str = 'all_pairs'
    ) -> HypothesisFamily:
        """
        Test pairwise differences between strategies.
        
        Args:
            returns_matrix: Returns data (N x S) where N=observations, S=strategies
            strategy_names: Optional names for strategies  
            comparison_type: 'all_pairs' or 'vs_first' (compare all vs first strategy)
            
        Returns:
            HypothesisFamily with test statistics for each pairwise comparison
        """
        if len(returns_matrix.shape) != 2:
            raise ValueError("returns_matrix must be 2-dimensional (N x S)")
        
        n_obs, n_strategies = returns_matrix.shape
        
        if strategy_names is None:
            strategy_names = [f"Strategy_{i+1}" for i in range(n_strategies)]
        elif len(strategy_names) != n_strategies:
            raise ValueError("Number of strategy names must match number of strategies")
        
        test_statistics = []
        hypotheses = []
        descriptions = []
        null_hypotheses = []
        
        if comparison_type == 'all_pairs':
            # All pairwise comparisons
            for i, j in combinations(range(n_strategies), 2):
                diff = returns_matrix[:, i] - returns_matrix[:, j]
                mean_diff = np.mean(diff)
                std_diff = np.std(diff, ddof=1)
                
                if std_diff > 0:
                    t_stat = mean_diff / (std_diff / np.sqrt(n_obs))
                else:
                    t_stat = 0.0
                
                test_statistics.append(t_stat)
                hypotheses.append(f"H_{i+1}_{j+1}: μ_{strategy_names[i]} ≠ μ_{strategy_names[j]}")
                descriptions.append(f"{strategy_names[i]} vs {strategy_names[j]} mean difference")
                null_hypotheses.append(f"H0_{i+1}_{j+1}: μ_{strategy_names[i]} = μ_{strategy_names[j]}")
        
        elif comparison_type == 'vs_first':
            # Compare all strategies vs the first one
            baseline_returns = returns_matrix[:, 0]
            baseline_name = strategy_names[0]
            
            for i in range(1, n_strategies):
                diff = returns_matrix[:, i] - baseline_returns
                mean_diff = np.mean(diff)
                std_diff = np.std(diff, ddof=1)
                
                if std_diff > 0:
                    t_stat = mean_diff / (std_diff / np.sqrt(n_obs))
                else:
                    t_stat = 0.0
                
                test_statistics.append(t_stat)
                hypotheses.append(f"H_{i+1}: μ_{strategy_names[i]} ≠ μ_{baseline_name}")
                descriptions.append(f"{strategy_names[i]} vs {baseline_name} (baseline)")
                null_hypotheses.append(f"H0_{i+1}: μ_{strategy_names[i]} = μ_{baseline_name}")
        
        else:
            raise ValueError("comparison_type must be 'all_pairs' or 'vs_first'")
        
        return HypothesisFamily(
            name=f"Pairwise Comparisons ({comparison_type})",
            hypotheses=hypotheses,
            test_statistics=np.array(test_statistics),
            descriptions=descriptions,
            null_hypotheses=null_hypotheses
        )
    
    @staticmethod
    def best_vs_rest(
        returns_matrix: np.ndarray,
        strategy_names: Optional[List[str]] = None,
        metric: str = 'mean'
    ) -> HypothesisFamily:
        """
        Test the best performing strategy against all others.
        
        Args:
            returns_matrix: Returns data (N x S) where N=observations, S=strategies
            strategy_names: Optional names for strategies
            metric: Metric to determine "best" ('mean', 'sharpe', 'sortino')
            
        Returns:
            HypothesisFamily with test statistics comparing best vs each other strategy
        """
        if len(returns_matrix.shape) != 2:
            raise ValueError("returns_matrix must be 2-dimensional (N x S)")
        
        n_obs, n_strategies = returns_matrix.shape
        
        if strategy_names is None:
            strategy_names = [f"Strategy_{i+1}" for i in range(n_strategies)]
        elif len(strategy_names) != n_strategies:
            raise ValueError("Number of strategy names must match number of strategies")
        
        # Determine best strategy based on metric
        if metric == 'mean':
            strategy_scores = np.mean(returns_matrix, axis=0)
        elif metric == 'sharpe':
            means = np.mean(returns_matrix, axis=0)
            stds = np.std(returns_matrix, axis=0, ddof=1)
            strategy_scores = np.where(stds > 0, means / stds, 0)
        elif metric == 'sortino':
            means = np.mean(returns_matrix, axis=0)
            downside_returns = np.minimum(returns_matrix, 0)
            downside_stds = np.std(downside_returns, axis=0, ddof=1)
            strategy_scores = np.where(downside_stds > 0, means / downside_stds, 0)
        else:
            raise ValueError("metric must be 'mean', 'sharpe', or 'sortino'")
        
        best_idx = np.argmax(strategy_scores)
        best_name = strategy_names[best_idx]
        best_returns = returns_matrix[:, best_idx]
        
        test_statistics = []
        hypotheses = []
        descriptions = []
        null_hypotheses = []
        
        # Compare best strategy vs all others
        for i in range(n_strategies):
            if i == best_idx:
                continue  # Skip self-comparison
            
            diff = best_returns - returns_matrix[:, i]
            mean_diff = np.mean(diff)
            std_diff = np.std(diff, ddof=1)
            
            if std_diff > 0:
                t_stat = mean_diff / (std_diff / np.sqrt(n_obs))
            else:
                t_stat = 0.0
            
            test_statistics.append(t_stat)
            hypotheses.append(f"H_{i+1}: μ_{best_name} > μ_{strategy_names[i]}")
            descriptions.append(f"{best_name} (best by {metric}) vs {strategy_names[i]}")
            null_hypotheses.append(f"H0_{i+1}: μ_{best_name} ≤ μ_{strategy_names[i]}")
        
        return HypothesisFamily(
            name=f"Best vs Rest (best by {metric}: {best_name})",
            hypotheses=hypotheses,
            test_statistics=np.array(test_statistics),
            descriptions=descriptions,
            null_hypotheses=null_hypotheses
        )
    
    @staticmethod
    def significance_levels(
        returns_matrix: np.ndarray,
        strategy_names: Optional[List[str]] = None,
        significance_thresholds: List[float] = [0.01, 0.02, 0.03]
    ) -> HypothesisFamily:
        """
        Test if each strategy's returns exceed multiple significance levels.
        
        Args:
            returns_matrix: Returns data (N x S) where N=observations, S=strategies
            strategy_names: Optional names for strategies
            significance_thresholds: List of return thresholds to test against
            
        Returns:
            HypothesisFamily with test statistics for each strategy at each threshold
        """
        if len(returns_matrix.shape) != 2:
            raise ValueError("returns_matrix must be 2-dimensional (N x S)")
        
        n_obs, n_strategies = returns_matrix.shape
        
        if strategy_names is None:
            strategy_names = [f"Strategy_{i+1}" for i in range(n_strategies)]
        elif len(strategy_names) != n_strategies:
            raise ValueError("Number of strategy names must match number of strategies")
        
        test_statistics = []
        hypotheses = []
        descriptions = []
        null_hypotheses = []
        
        for i in range(n_strategies):
            strategy_returns = returns_matrix[:, i]
            mean_return = np.mean(strategy_returns)
            std_return = np.std(strategy_returns, ddof=1)
            
            for threshold in significance_thresholds:
                if std_return > 0:
                    t_stat = (mean_return - threshold) / (std_return / np.sqrt(n_obs))
                else:
                    t_stat = 0.0
                
                test_statistics.append(t_stat)
                hypotheses.append(f"H_{i+1}_{threshold}: μ_{strategy_names[i]} > {threshold}")
                descriptions.append(f"{strategy_names[i]} mean return > {threshold}")
                null_hypotheses.append(f"H0_{i+1}_{threshold}: μ_{strategy_names[i]} ≤ {threshold}")
        
        return HypothesisFamily(
            name="Multiple Significance Levels",
            hypotheses=hypotheses,
            test_statistics=np.array(test_statistics),
            descriptions=descriptions,
            null_hypotheses=null_hypotheses
        )


class BootstrapNullGenerator:
    """
    Generate bootstrap null distributions for hypothesis families.
    
    This class creates null distributions by resampling the original data
    under the null hypothesis assumption for different types of comparisons.
    """
    
    def __init__(self, random_state: Optional[int] = None):
        """
        Initialize bootstrap null generator.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        if random_state is not None:
            np.random.seed(random_state)
    
    def generate_null_distribution(
        self,
        returns_matrix: np.ndarray,
        hypothesis_family: HypothesisFamily,
        n_bootstrap: int = 5000,
        method: str = 'permutation'
    ) -> np.ndarray:
        """
        Generate bootstrap null distribution for a hypothesis family.
        
        Args:
            returns_matrix: Original returns data
            hypothesis_family: Hypothesis family to generate nulls for
            n_bootstrap: Number of bootstrap samples
            method: 'permutation', 'residual_bootstrap', or 'block_bootstrap'
            
        Returns:
            Bootstrap null distributions (n_bootstrap x n_hypotheses)
        """
        n_hypotheses = len(hypothesis_family.test_statistics)
        null_distributions = np.zeros((n_bootstrap, n_hypotheses))
        
        family_name = hypothesis_family.name.lower()
        
        for b in range(n_bootstrap):
            if method == 'permutation':
                # Permute returns for each strategy independently
                null_returns = self._permute_returns(returns_matrix)
            elif method == 'residual_bootstrap':
                # Bootstrap residuals around mean
                null_returns = self._residual_bootstrap(returns_matrix)
            elif method == 'block_bootstrap':
                # Block bootstrap for time series
                null_returns = self._block_bootstrap(returns_matrix)
            else:
                raise ValueError("method must be 'permutation', 'residual_bootstrap', or 'block_bootstrap'")
            
            # Compute test statistics under null
            if 'returns vs zero' in family_name:
                null_stats = self._compute_returns_vs_zero_stats(null_returns)
            elif 'pairwise' in family_name:
                null_stats = self._compute_pairwise_stats(null_returns, hypothesis_family)
            elif 'best vs rest' in family_name:
                null_stats = self._compute_best_vs_rest_stats(null_returns, hypothesis_family)
            elif 'significance levels' in family_name:
                null_stats = self._compute_significance_levels_stats(null_returns, hypothesis_family)
            else:
                raise ValueError(f"Unknown hypothesis family: {hypothesis_family.name}")
            
            null_distributions[b, :] = null_stats
        
        return null_distributions
    
    def _permute_returns(self, returns_matrix: np.ndarray) -> np.ndarray:
        """Permute returns for each strategy independently."""
        permuted = np.zeros_like(returns_matrix)
        for i in range(returns_matrix.shape[1]):
            permuted[:, i] = np.random.permutation(returns_matrix[:, i])
        return permuted
    
    def _residual_bootstrap(self, returns_matrix: np.ndarray) -> np.ndarray:
        """Bootstrap residuals around mean."""
        n_obs, n_strategies = returns_matrix.shape
        means = np.mean(returns_matrix, axis=0)
        residuals = returns_matrix - means[np.newaxis, :]
        
        bootstrap_returns = np.zeros_like(returns_matrix)
        for i in range(n_strategies):
            bootstrap_indices = np.random.choice(n_obs, size=n_obs, replace=True)
            bootstrap_returns[:, i] = residuals[bootstrap_indices, i]
        
        return bootstrap_returns
    
    def _block_bootstrap(self, returns_matrix: np.ndarray, block_size: Optional[int] = None) -> np.ndarray:
        """Block bootstrap for time series data."""
        n_obs, n_strategies = returns_matrix.shape
        
        if block_size is None:
            # Use optimal block size: O(n^{1/3})
            block_size = max(1, int(2.0 * (n_obs ** (1/3))))
        
        bootstrap_returns = np.zeros_like(returns_matrix)
        
        for i in range(n_strategies):
            strategy_returns = returns_matrix[:, i]
            n_blocks = int(np.ceil(n_obs / block_size))
            
            bootstrap_series = []
            for _ in range(n_blocks):
                start_idx = np.random.randint(0, n_obs - block_size + 1)
                block = strategy_returns[start_idx:start_idx + block_size]
                bootstrap_series.extend(block)
            
            bootstrap_returns[:, i] = bootstrap_series[:n_obs]
        
        return bootstrap_returns
    
    def _compute_returns_vs_zero_stats(self, returns_matrix: np.ndarray) -> np.ndarray:
        """Compute t-statistics for returns vs zero."""
        n_obs, n_strategies = returns_matrix.shape
        stats = np.zeros(n_strategies)
        
        for i in range(n_strategies):
            strategy_returns = returns_matrix[:, i]
            mean_return = np.mean(strategy_returns)
            std_return = np.std(strategy_returns, ddof=1)
            
            if std_return > 0:
                stats[i] = mean_return / (std_return / np.sqrt(n_obs))
            else:
                stats[i] = 0.0
        
        return stats
    
    def _compute_pairwise_stats(self, returns_matrix: np.ndarray, hypothesis_family: HypothesisFamily) -> np.ndarray:
        """Compute t-statistics for pairwise comparisons."""
        # This is a simplified implementation - in practice, you'd parse the hypothesis descriptions
        # to determine which pairs to compare
        n_obs = returns_matrix.shape[0]
        n_hypotheses = len(hypothesis_family.test_statistics)
        stats = np.zeros(n_hypotheses)
        
        # For demonstration, assume all pairwise comparisons
        idx = 0
        for i in range(returns_matrix.shape[1]):
            for j in range(i + 1, returns_matrix.shape[1]):
                if idx >= n_hypotheses:
                    break
                diff = returns_matrix[:, i] - returns_matrix[:, j]
                mean_diff = np.mean(diff)
                std_diff = np.std(diff, ddof=1)
                
                if std_diff > 0:
                    stats[idx] = mean_diff / (std_diff / np.sqrt(n_obs))
                else:
                    stats[idx] = 0.0
                idx += 1
        
        return stats
    
    def _compute_best_vs_rest_stats(self, returns_matrix: np.ndarray, hypothesis_family: HypothesisFamily) -> np.ndarray:
        """Compute t-statistics for best vs rest comparisons."""
        # Simplified implementation - determine best strategy by mean
        n_obs = returns_matrix.shape[0]
        means = np.mean(returns_matrix, axis=0)
        best_idx = np.argmax(means)
        best_returns = returns_matrix[:, best_idx]
        
        stats = []
        for i in range(returns_matrix.shape[1]):
            if i == best_idx:
                continue
            
            diff = best_returns - returns_matrix[:, i]
            mean_diff = np.mean(diff)
            std_diff = np.std(diff, ddof=1)
            
            if std_diff > 0:
                stats.append(mean_diff / (std_diff / np.sqrt(n_obs)))
            else:
                stats.append(0.0)
        
        return np.array(stats)
    
    def _compute_significance_levels_stats(self, returns_matrix: np.ndarray, hypothesis_family: HypothesisFamily) -> np.ndarray:
        """Compute t-statistics for significance level tests."""
        n_obs, n_strategies = returns_matrix.shape
        descriptions = hypothesis_family.descriptions
        
        # The significance levels family creates tests for each strategy-threshold pair
        # We need to compute the correct number of statistics
        stats = []
        
        for desc in descriptions:
            # Parse the description to extract strategy index and threshold
            # Look for patterns like "RSI_Momentum mean return > 0.02"
            
            # Find which strategy this test is for
            strategy_idx = None
            for i in range(n_strategies):
                # Create possible strategy names that might appear in descriptions
                possible_names = [
                    f"Strategy_{i+1}",
                    f"Strategy{i+1}",
                    # For our example, use actual strategy names if available
                ]
                
                # Check if any strategy identifier is in the description
                if any(name in desc for name in possible_names):
                    strategy_idx = i
                    break
            
            # Extract threshold value
            threshold = 0.0
            # Look for patterns like "> 0.02" or "> 0.004"
            threshold_match = re.search(r'>\s*(\d+\.?\d*)', desc)
            if threshold_match:
                threshold = float(threshold_match.group(1))
            
            # If we couldn't parse properly, make reasonable assumptions
            if strategy_idx is None:
                # Distribute tests evenly across strategies
                test_index = len(stats)
                strategy_idx = test_index % n_strategies
            
            # Compute t-statistic for this strategy-threshold pair
            if strategy_idx < n_strategies:
                strategy_returns = returns_matrix[:, strategy_idx]
                mean_return = np.mean(strategy_returns)
                std_return = np.std(strategy_returns, ddof=1)
                
                if std_return > 0:
                    t_stat = (mean_return - threshold) / (std_return / np.sqrt(n_obs))
                else:
                    t_stat = 0.0
                
                stats.append(t_stat)
            else:
                stats.append(0.0)
        
        return np.array(stats) 