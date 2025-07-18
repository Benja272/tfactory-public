"""
Hypothesis Families for Multiple Testing

This module defines different families of hypotheses commonly tested in trading
strategy validation, including returns vs zero, pairwise strategy comparisons,
and best vs rest comparisons.
"""

import numpy as np
import cupy as cp
from typing import List, Optional, Union
from dataclasses import dataclass
from itertools import combinations
import scipy.stats as stats
import re

# Type alias for arrays that can be on CPU or GPU
ArrayLike = Union[np.ndarray, cp.ndarray]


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
    def _to_numpy(array: ArrayLike) -> np.ndarray:
        """Convert array to numpy for final results."""
        if hasattr(array, 'get'):
            return array.get()  # type: ignore
        return np.asarray(array)
    
    @staticmethod
    def returns_vs_zero(
        returns_matrix: ArrayLike,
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
        # Convert to numpy for processing
        returns_matrix = HypothesisFamilies._to_numpy(returns_matrix)
        
        if len(returns_matrix.shape) != 2:
            raise ValueError("returns_matrix must be 2-dimensional (N x S)")
        
        n_obs, n_strategies = returns_matrix.shape
        
        if strategy_names is None:
            strategy_names = [f"Strategy_{i+1}" for i in range(n_strategies)]
        elif len(strategy_names) != n_strategies:
            raise ValueError("Number of strategy names must match number of strategies")
        
        # Compute t-statistics for each strategy using scipy
        test_statistics = np.zeros(n_strategies)
        hypotheses = []
        descriptions = []
        null_hypotheses = []
        
        for i in range(n_strategies):
            strategy_returns = returns_matrix[:, i]
            
            # Use scipy.stats for t-test
            t_stat = stats.ttest_1samp(strategy_returns, null_mean)
            test_statistics[i] = t_stat.__getattribute__('statistic')
            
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
        returns_matrix: ArrayLike,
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
        # Convert to numpy for processing
        returns_matrix = HypothesisFamilies._to_numpy(returns_matrix)
        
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
                
                # Use scipy.stats for paired t-test
                t_stat, p_value = stats.ttest_1samp(diff, 0.0)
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
                
                # Use scipy.stats for paired t-test
                t_stat, p_value = stats.ttest_1samp(diff, 0.0)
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
        returns_matrix: ArrayLike,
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
        # Convert to numpy for processing
        returns_matrix = HypothesisFamilies._to_numpy(returns_matrix)
        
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
            
            # Use scipy.stats for one-sided t-test
            t_stat, p_value = stats.ttest_1samp(diff, 0.0)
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
        returns_matrix: ArrayLike,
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
        # Convert to numpy for processing
        returns_matrix = HypothesisFamilies._to_numpy(returns_matrix)
        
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
            
            for threshold in significance_thresholds:
                # Use scipy.stats for one-sample t-test against threshold
                t_stat, p_value = stats.ttest_1samp(strategy_returns, threshold)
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
    
    def __init__(self, random_state: Optional[int] = None, use_gpu: bool = True):
        """
        Initialize bootstrap null generator.
        
        Args:
            random_state: Random seed for reproducibility
            use_gpu: Whether to use GPU acceleration
        """
        self.random_state = random_state
        self.use_gpu = use_gpu
        
        if random_state is not None:
            np.random.seed(random_state)
            if use_gpu:
                cp.random.seed(random_state)
    
    def _to_device(self, array: np.ndarray) -> ArrayLike:
        """Move array to appropriate device."""
        if self.use_gpu:
            return cp.asarray(array)
        return array
    
    def _to_cpu(self, array: ArrayLike) -> np.ndarray:
        """Move array back to CPU."""
        if hasattr(array, 'get'):
            return array.get()  # type: ignore
        return np.asarray(array)
    
    def generate_null_distribution(
        self,
        returns_matrix: ArrayLike,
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
        # Convert to numpy for processing
        returns_matrix = self._to_cpu(returns_matrix)
        n_hypotheses = len(hypothesis_family.test_statistics)
        null_distributions = np.zeros((n_bootstrap, n_hypotheses))
        
        family_name = hypothesis_family.name.lower()
        
        for b in range(n_bootstrap):
            if method == 'permutation':
                null_returns = self._permute_returns(returns_matrix)
            elif method == 'residual_bootstrap':
                null_returns = self._residual_bootstrap(returns_matrix)
            elif method == 'block_bootstrap':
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
        """Permute returns for each strategy independently under null hypothesis."""
        n_obs, n_strategies = returns_matrix.shape
        permuted = np.zeros_like(returns_matrix)
        
        # Center returns around 0 for null hypothesis (mean = 0)
        means = np.mean(returns_matrix, axis=0)
        centered_returns = returns_matrix - means[np.newaxis, :]
        
        for i in range(n_strategies):
            permuted[:, i] = np.random.permutation(centered_returns[:, i])
        
        return permuted
    
    def _residual_bootstrap(self, returns_matrix: np.ndarray) -> np.ndarray:
        """Bootstrap residuals around mean."""
        n_obs, n_strategies = returns_matrix.shape
        
        # If data is already centered (mean ≈ 0), use it directly
        # Otherwise, center it around the mean
        means = np.mean(returns_matrix, axis=0)
        if np.allclose(means, 0, atol=1e-10):
            # Data is already centered
            residuals = returns_matrix
        else:
            # Center around mean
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
        """Compute t-statistics for returns vs zero using scipy."""
        n_obs, n_strategies = returns_matrix.shape
        stats_array = np.zeros(n_strategies)
        
        for i in range(n_strategies):
            strategy_returns = returns_matrix[:, i]
            t_stat = stats.ttest_1samp(strategy_returns, 0.0)
            stats_array[i] = t_stat.__getattribute__('statistic')
        
        return stats_array
    
    def _compute_pairwise_stats(self, returns_matrix: np.ndarray, hypothesis_family: HypothesisFamily) -> np.ndarray:
        """Compute t-statistics for pairwise comparisons using scipy."""
        n_strategies = returns_matrix.shape[1]
        stats_list = []
        
        # Determine comparison type from family name
        family_name = hypothesis_family.name.lower()
        
        if 'all_pairs' in family_name:
            # All pairwise comparisons - use combinations to ensure correct order
            for i in range(n_strategies):
                for j in range(i + 1, n_strategies):
                    diff = returns_matrix[:, i] - returns_matrix[:, j]
                    t_stat = stats.ttest_1samp(diff, 0.0)
                    stats_list.append(t_stat)
                    
        elif 'vs_first' in family_name:
            # Compare all strategies vs the first one
            baseline_returns = returns_matrix[:, 0]
            for i in range(1, n_strategies):
                diff = returns_matrix[:, i] - baseline_returns
                t_stat = stats.ttest_1samp(diff, 0.0)
                stats_list.append(t_stat)
                
        else:
            # Try to infer from the number of hypotheses
            n_hypotheses = len(hypothesis_family.test_statistics)
            
            # If n_hypotheses matches all pairs combination: C(n_strategies, 2)
            expected_all_pairs = n_strategies * (n_strategies - 1) // 2
            if n_hypotheses == expected_all_pairs:
                # All pairwise comparisons
                for i in range(n_strategies):
                    for j in range(i + 1, n_strategies):
                        diff = returns_matrix[:, i] - returns_matrix[:, j]
                        t_stat = stats.ttest_1samp(diff, 0.0)
                        stats_list.append(t_stat)
                        
            elif n_hypotheses == n_strategies - 1:
                # Likely vs_first comparison
                baseline_returns = returns_matrix[:, 0]
                for i in range(1, n_strategies):
                    diff = returns_matrix[:, i] - baseline_returns
                    t_stat = stats.ttest_1samp(diff, 0.0)
                    stats_list.append(t_stat)
                    
            else:
                # Fallback: assume all pairs if we can't determine
                for i in range(n_strategies):
                    for j in range(i + 1, n_strategies):
                        diff = returns_matrix[:, i] - returns_matrix[:, j]
                        t_stat = stats.ttest_1samp(diff, 0.0)
                        stats_list.append(t_stat)
                        if len(stats_list) >= n_hypotheses:
                            break
                    if len(stats_list) >= n_hypotheses:
                        break
        
        return np.array(stats_list)
    
    def _compute_best_vs_rest_stats(self, returns_matrix: np.ndarray, hypothesis_family: HypothesisFamily) -> np.ndarray:
        """Compute t-statistics for best vs rest comparisons using scipy."""
        # Extract metric from hypothesis family name
        family_name = hypothesis_family.name.lower()
        if 'mean' in family_name:
            metric = 'mean'
        elif 'sharpe' in family_name:
            metric = 'sharpe'
        elif 'sortino' in family_name:
            metric = 'sortino'
        else:
            # Default to mean if not specified
            metric = 'mean'
        
        # Determine best strategy using the same logic as HypothesisFamilies.best_vs_rest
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
        
        best_idx = np.argmax(strategy_scores)
        best_returns = returns_matrix[:, best_idx]
        
        stats_list = []
        for i in range(returns_matrix.shape[1]):
            if i == best_idx:
                continue
            
            diff = best_returns - returns_matrix[:, i]
            t_stat = stats.ttest_1samp(diff, 0.0)
            stats_list.append(t_stat)
        
        return np.array(stats_list)
    
    def _compute_significance_levels_stats(self, returns_matrix: np.ndarray, hypothesis_family: HypothesisFamily) -> np.ndarray:
        """Compute t-statistics for significance level tests using scipy."""
        # Extract thresholds from hypothesis descriptions
        n_strategies = returns_matrix.shape[1]
        stats_list = []
        
        # Parse thresholds from hypothesis descriptions
        # Format: "H_i_threshold: μ_Strategy_i > threshold"
        thresholds_per_strategy = {}
        for i, hypothesis in enumerate(hypothesis_family.hypotheses):
            # Extract strategy index and threshold from hypothesis string
            # Example: "H_1_0.01: μ_Strategy_1 > 0.01"
            try:
                parts = hypothesis.split(':')[0].split('_')  # Get "H_1_0.01" part
                if len(parts) >= 3:
                    strategy_idx = int(parts[1]) - 1  # Convert to 0-based index
                    threshold = float(parts[2])
                    
                    if strategy_idx not in thresholds_per_strategy:
                        thresholds_per_strategy[strategy_idx] = []
                    thresholds_per_strategy[strategy_idx].append(threshold)
            except (ValueError, IndexError):
                # If parsing fails, fall back to extracting from description
                desc = hypothesis_family.descriptions[i]
                # Look for pattern like "return > 0.01"
                match = re.search(r'> ([\d.]+)', desc)
                if match:
                    threshold = float(match.group(1))
                    # Assume sequential ordering for strategy index
                    strategy_idx = i // len(set(re.findall(r'> ([\d.]+)', ' '.join(hypothesis_family.descriptions))))
                    
                    if strategy_idx not in thresholds_per_strategy:
                        thresholds_per_strategy[strategy_idx] = []
                    thresholds_per_strategy[strategy_idx].append(threshold)
        
        # If parsing failed completely, fall back to standard thresholds
        if not thresholds_per_strategy:
            thresholds = [0.01, 0.02, 0.03]
            for i in range(n_strategies):
                strategy_returns = returns_matrix[:, i]
                for threshold in thresholds:
                    t_stat = stats.ttest_1samp(strategy_returns, threshold)
                    stats_list.append(t_stat)
        else:
            # Use extracted thresholds
            for strategy_idx in sorted(thresholds_per_strategy.keys()):
                if strategy_idx < n_strategies:
                    strategy_returns = returns_matrix[:, strategy_idx]
                    for threshold in sorted(thresholds_per_strategy[strategy_idx]):
                        t_stat = stats.ttest_1samp(strategy_returns, threshold)
                        stats_list.append(t_stat)
        
        return np.array(stats_list) 