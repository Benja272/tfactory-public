"""
Tester Result Objects

This module defines proper typed result objects to replace dictionary returns
from tester functions, providing type safety and clear interfaces.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Union, Any, Tuple
import numpy as np
import pandas as pd
from enum import Enum


@dataclass
class StatisticalTestResult:
    """Individual statistical test result."""
    
    statistic: Optional[float]
    p_value: Optional[float] 
    is_significant: bool
    interpretation: str
    
    def __post_init__(self):
        """Validate statistical test result fields."""
        if self.p_value is not None and not (0.0 <= self.p_value <= 1.0):
            raise ValueError("p_value must be between 0 and 1")


@dataclass
class StatisticalResult:
    """Container for statistical test results"""
    test_statistic: float
    p_value: float
    confidence_interval: Tuple[float, float]
    effect_size: float
    is_significant: bool
    n_samples: int
    method: str


@dataclass
class EnhancedStatisticalResult(StatisticalResult):
    """Enhanced statistical result with simulation module features"""
    statistical_power: float = 0.0
    sample_size_recommendation: int = 0
    bootstrap_confidence_interval: Optional[Tuple[float, float]] = None
    effect_size_confidence_interval: Optional[Tuple[float, float]] = None
    autocorrelation: float = 0.0
    computation_device: str = 'cpu'


@dataclass
class OOSPeriodResult:
    """Results from a single out-of-sample period."""
    
    # Period identification
    period: int
    train_start: int
    train_end: int
    oos_start: int
    oos_end: int
    train_size: int
    oos_size: int
    
    # Parameters and performance
    best_params: Dict[str, Any]
    oos_performance: float
    train_performance: float
    
    # Optional fields for enhanced results
    accumulated_trades_count: Optional[int] = None
    position_sizing_applied: Optional[bool] = None
    optimal_f: Optional[float] = None
    sizing_error: Optional[str] = None
    unsized_performance: Optional[float] = None
    sized_performance: Optional[float] = None
    sizing_benefit: Optional[float] = None
    
    def __post_init__(self):
        """Validate period result fields."""
        if self.period <= 0:
            raise ValueError("period must be positive")
        if self.train_start < 0 or self.oos_start < 0:
            raise ValueError("Start indices must be non-negative")
        if self.train_end <= self.train_start:
            raise ValueError("train_end must be after train_start")
        if self.oos_end <= self.oos_start:
            raise ValueError("oos_end must be after oos_start")
        if self.train_size != (self.train_end - self.train_start):
            raise ValueError("train_size must match calculated size")
        if self.oos_size != (self.oos_end - self.oos_start):
            raise ValueError("oos_size must match calculated size")
    
    @property
    def has_position_sizing(self) -> bool:
        """Check if position sizing was applied to this period."""
        return self.position_sizing_applied is True
    
    @property
    def performance_improvement(self) -> Optional[float]:
        """Calculate performance improvement from position sizing."""
        if (self.sized_performance is not None and 
            self.unsized_performance is not None and
            np.isfinite(self.sized_performance) and 
            np.isfinite(self.unsized_performance)):
            return self.sized_performance - self.unsized_performance
        return None


@dataclass
class WalkForwardSummaryStats:
    """Summary statistics from walk-forward testing."""
    
    mean_oos_performance: float = 0.0
    std_oos_performance: float = 0.0
    min_oos_performance: float = 0.0
    max_oos_performance: float = 0.0
    positive_periods: int = 0
    total_periods: int = 0
    valid_periods: int = 0
    nan_periods: int = 0
    
    def __post_init__(self):
        """Validate summary statistics."""
        if self.total_periods <= 0:
            raise ValueError("total_periods must be positive")
        if self.valid_periods < 0 or self.valid_periods > self.total_periods:
            raise ValueError("valid_periods must be between 0 and total_periods")
        if self.positive_periods < 0 or self.positive_periods > self.valid_periods:
            raise ValueError("positive_periods must be between 0 and valid_periods")
        if self.nan_periods != (self.total_periods - self.valid_periods):
            raise ValueError("nan_periods must equal total_periods - valid_periods")
    
    @property
    def success_rate(self) -> float:
        """Percentage of positive periods."""
        return self.positive_periods / self.valid_periods if self.valid_periods > 0 else 0.0
    
    @property
    def data_completeness(self) -> float:
        """Percentage of periods with valid data."""
        return self.valid_periods / self.total_periods
    


@dataclass
class WalkForwardStatisticalTests:
    """Statistical tests from walk-forward analysis."""
    
    consistency_test: Optional[StatisticalTestResult] = None
    stability_test: Optional[StatisticalTestResult] = None
    trend_test: Optional[StatisticalTestResult] = None
    
    @property
    def any_significant(self) -> bool:
        """Check if any test is significant."""
        tests = [self.consistency_test, self.stability_test, self.trend_test]
        return any(test and test.is_significant for test in tests if test is not None)
    
    @property
    def all_significant(self) -> bool:
        """Check if all available tests are significant."""
        tests = [test for test in [self.consistency_test, self.stability_test, self.trend_test] if test is not None]
        return len(tests) > 0 and all(test.is_significant for test in tests)


@dataclass
class WalkForwardResults:
    """Results from walk-forward testing."""
    oos_results: List[OOSPeriodResult]
    n_periods: int
    window_type: str
    summary_stats: WalkForwardSummaryStats
    statistical_tests: WalkForwardStatisticalTests
    parameter_stability: List[Dict[str, Any]]  # Keep as dict for now (parameter combinations)
    recommendation: str


@dataclass
class PermutationResults:
    """Results from permutation testing."""
    test_statistic: float
    p_value: float
    confidence_interval: Tuple[float, float]
    effect_size: float
    is_significant: bool
    n_samples: int
    method: str


@dataclass
class PermutationPeriodResult:
    """Results from permutation testing for a single period."""
    
    period: int
    original_oos_performance: float
    permuted_performances: List[float]
    permuted_mean: float
    permuted_std: float
    p_value: float
    effect_size: float
    is_significant: bool
    n_permutations: int
    failed_permutations: int
    
    def __post_init__(self):
        """Validate permutation period result fields."""
        if self.period <= 0:
            raise ValueError("period must be positive")
        if not (0.0 <= self.p_value <= 1.0):
            raise ValueError("p_value must be between 0 and 1")
        if self.n_permutations <= 0:
            raise ValueError("n_permutations must be positive")
        if self.failed_permutations < 0:
            raise ValueError("failed_permutations must be non-negative")
    
    @property
    def success_rate(self) -> float:
        """Percentage of successful permutations."""
        return (self.n_permutations - self.failed_permutations) / self.n_permutations


@dataclass
class AggregateAnalysis:
    """Aggregate analysis results from walk-forward permutation testing."""
    
    total_periods_tested: int
    significant_periods: int
    significance_rate: float
    mean_p_value: float
    corrected_p_values: List[float]
    recommendation: str
    alpha_level: float
    n_permutations_per_period: int
    
    def __post_init__(self):
        """Validate aggregate analysis fields."""
        if self.total_periods_tested <= 0:
            raise ValueError("total_periods_tested must be positive")
        if self.significant_periods < 0:
            raise ValueError("significant_periods must be non-negative")
        if not (0.0 <= self.significance_rate <= 1.0):
            raise ValueError("significance_rate must be between 0 and 1")
        if not (0.0 <= self.mean_p_value <= 1.0):
            raise ValueError("mean_p_value must be between 0 and 1")
        if not (0.0 <= self.alpha_level <= 1.0):
            raise ValueError("alpha_level must be between 0 and 1")
    
    @property
    def is_robust(self) -> bool:
        """Determine if results show robust performance."""
        return self.significance_rate > 0.5 and self.mean_p_value < self.alpha_level


@dataclass
class PermutationInterpretation:
    """Interpretation of permutation test results."""
    
    recommendation: str
    interpretation: str
    robustness_score: float
    statistical_confidence: float
    
    def __post_init__(self):
        """Validate interpretation fields."""
        if not (0.0 <= self.robustness_score <= 1.0):
            raise ValueError("robustness_score must be between 0 and 1")
        if not (0.0 <= self.statistical_confidence <= 1.0):
            raise ValueError("statistical_confidence must be between 0 and 1")
    
    @property
    def confidence_level(self) -> str:
        """Classify confidence level."""
        if self.statistical_confidence >= 0.95:
            return "VERY_HIGH"
        elif self.statistical_confidence >= 0.8:
            return "HIGH"
        elif self.statistical_confidence >= 0.6:
            return "MODERATE"
        else:
            return "LOW"


@dataclass
class WalkForwardPermutationResults:
    """Results from walk-forward permutation testing."""
    original_walk_forward: WalkForwardResults
    permutation_results: List[PermutationPeriodResult]
    aggregate_analysis: AggregateAnalysis
    interpretation: PermutationInterpretation


@dataclass
class PositionSizingEvolution:
    """Position sizing evolution over periods."""
    
    period: int
    accumulated_trades: int
    optimal_f: float
    position_sizing_success: bool
    sizing_error: Optional[str] = None
    
    def __post_init__(self):
        """Validate position sizing evolution fields."""
        if self.period <= 0:
            raise ValueError("period must be positive")
        if self.accumulated_trades < 0:
            raise ValueError("accumulated_trades must be non-negative")
        if not (0.0 <= self.optimal_f <= 1.0):
            raise ValueError("optimal_f must be between 0 and 1")


@dataclass
class PerformanceStatistics:
    """Performance statistics for unsized/sized comparisons."""
    
    mean: float
    std: float
    min: float
    max: float
    
    def __post_init__(self):
        """Validate performance statistics."""
        if self.std < 0:
            raise ValueError("std must be non-negative")
    
    @property
    def coefficient_of_variation(self) -> float:
        """Calculate coefficient of variation."""
        return abs(self.std / self.mean) if self.mean != 0 else float('inf')


@dataclass
class SizingBenefitStatistics:
    """Statistics for position sizing benefits."""
    
    mean: float
    std: float
    total_benefit: float
    best_period: Optional[int]
    worst_period: Optional[int]
    
    def __post_init__(self):
        """Validate sizing benefit statistics."""
        if self.std < 0:
            raise ValueError("std must be non-negative")
    
    @property
    def is_beneficial(self) -> bool:
        """Check if position sizing provides net benefit."""
        return self.mean > 0 and self.total_benefit > 0


@dataclass
class OptimalFStatistics:
    """Statistics for optimal f values."""
    
    mean: float
    min: float
    max: float
    final_f: float
    
    def __post_init__(self):
        """Validate optimal f statistics."""
        for f_val in [self.mean, self.min, self.max, self.final_f]:
            if not (0.0 <= f_val <= 1.0):
                raise ValueError(f"All f values must be between 0 and 1, got {f_val}")
    
    @property
    def f_stability(self) -> float:
        """Calculate stability of f values (lower is more stable)."""
        return self.max - self.min


@dataclass
class PositionSizingSummary:
    """Summary of position sizing validation results."""
    
    total_periods: int
    periods_with_trades: int
    periods_with_sizing: int
    periods_improved_by_sizing: int
    sizing_success_rate: float
    improvement_rate: float
    
    unsized_performance: PerformanceStatistics
    sized_performance: PerformanceStatistics
    sizing_benefits: SizingBenefitStatistics
    optimal_f_statistics: OptimalFStatistics
    
    def __post_init__(self):
        """Validate position sizing summary."""
        if self.total_periods <= 0:
            raise ValueError("total_periods must be positive")
        if not (0.0 <= self.sizing_success_rate <= 1.0):
            raise ValueError("sizing_success_rate must be between 0 and 1")
        if not (0.0 <= self.improvement_rate <= 1.0):
            raise ValueError("improvement_rate must be between 0 and 1")
    
    @property
    def overall_success(self) -> bool:
        """Determine if position sizing was overall successful."""
        return (self.sizing_success_rate > 0.5 and 
                self.improvement_rate > 0.5 and 
                self.sizing_benefits.is_beneficial)


@dataclass
class PositionSizingResults:
    """Results from position sizing validation."""
    strategy_class: str
    param_grid: Dict[str, List]
    window_type: str
    min_trades_for_sizing: int
    position_sizing_config: Dict[str, Any]  # Keep as dict for config
    base_walk_forward_results: WalkForwardResults
    oos_results: List[OOSPeriodResult]
    position_sizing_evolution: List[PositionSizingEvolution]
    position_sizing_summary: PositionSizingSummary
    total_accumulated_trades: int
    final_optimal_f: float
    recommendation: str
    recommendation_reason: str


@dataclass
class RandomDistributionStats:
    """Statistics for random strategy distribution."""
    
    mean: float
    std: float
    min: float
    max: float
    p5: float
    p95: float
    skewness: float
    kurtosis: float
    
    def __post_init__(self):
        """Validate random distribution statistics."""
        if self.std < 0:
            raise ValueError("std must be non-negative")
        if not (self.min <= self.p5 <= self.mean <= self.p95 <= self.max):
            raise ValueError("Percentiles must be ordered correctly")
    
    @property
    def distribution_quality(self) -> str:
        """Assess quality of random distribution."""
        if abs(self.skewness) < 0.5 and abs(self.kurtosis) < 3:
            return "NORMAL"
        elif abs(self.skewness) < 1.0 and abs(self.kurtosis) < 5:
            return "ACCEPTABLE"
        else:
            return "SKEWED"


@dataclass
class MonkeyTestResults:
    """Results from monkey testing."""
    original_performance: float
    percentile_rank: float
    p_value: float
    is_significant: bool
    random_distribution: RandomDistributionStats
    n_random_strategies: int
    recommendation: str


@dataclass
class ComprehensiveResults:
    """Comprehensive results from all validation layers."""
    
    # Core results from each validation layer
    in_sample_optimization: Dict[str, Any]
    in_sample_permutation_test: Optional[PermutationResults] = None
    walk_forward_test: Optional[WalkForwardResults] = None
    walk_forward_permutation_test: Optional[WalkForwardPermutationResults] = None
    position_sizing_results: Optional[PositionSizingResults] = None
    monkey_test: Optional[MonkeyTestResults] = None
    
    # Overall assessment
    layers_passed: int = 0
    total_layers: int = 5
    robustness_rating: str = "FAILED"
    deployment_ready: bool = False
    
    # Individual layer results
    layer_1_in_sample_optimization: str = "FAIL"
    layer_2_in_sample_permutation: str = "FAIL"
    layer_3_walk_forward: str = "FAIL"
    layer_4_walk_forward_permutation: str = "FAIL"
    layer_5_walk_forward_position_sizing: str = "FAIL"
    optional_monkey_test: str = "SKIPPED"
    
    # Configuration used
    strategy_class: str = ""
    param_grid: Dict[str, List] = field(default_factory=dict)
    best_parameters_used: Dict[str, Any] = field(default_factory=dict) 