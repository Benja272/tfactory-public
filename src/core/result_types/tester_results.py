"""
Tester Result Objects

This module defines proper typed result objects to replace dictionary returns
from tester functions, providing type safety and clear interfaces.
"""

from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.core.result_types.optimization_results import OptimizationLayerResult
from src.core.return_series import ReturnSeriesKind

if TYPE_CHECKING:
    # `src.core.validation.results` imports THIS module (PooledPermutationResult),
    # so a runtime import here would close the cycle. Same TYPE_CHECKING +
    # string-annotation treatment `cache/fingerprint.py` already uses for the
    # config classes; dataclasses never resolve their annotations at runtime.
    from src.core.validation.results.walk_forward_results import ConsistencyPanel
    from src.core.validation.results.wf_permutation_results import PooledOOSVerdict, WindowNullResult

# =============================================================================
# VALIDATION VISUALIZATION DATA OBJECTS
# =============================================================================

DESCRIPTIVE_LAYER_STATUS = "DESCRIPTIVE"
"""The status a layer reports when it DESCRIBES instead of deciding (P4b).

A third state beside PASS and FAIL, not a soft FAIL: a descriptive layer runs no
gate, so it can neither pass one nor fail one. Every consumer that branches on
"did this layer pass" has to treat it as its own case, or the pipeline reports a
failure nobody tested for. Defined here rather than in
`validation/results/walk_forward_results.py` (which re-exports it as
`L3_PANEL_STATUS`) because that package imports THIS module, and the reporting
chain needs the constant without closing the cycle."""

LAYERS_PASSED_NOTE = (
    "Only the four formal gates (Layers 1, 2, 4, 5) can count as passed: Layer 3 is descriptive and the "
    "optional monkey test is a diagnostic, so a five-layer run whose every gate passed reads 4/5."
)
"""Printed wherever the passed/total layer ratio is rendered.

The NUMERATOR counts the formal gates that passed and the DENOMINATOR counts
every executed layer, so the ratio has a ceiling of 4 that the denominator can
exceed. Explaining that where it appears is cheaper than re-basing the
denominator, which external consumers read as a layer count."""


@dataclass
class ValidationLayerDetail:
    """Detailed information for a single validation layer."""

    status: str
    description: str
    passed: bool
    metrics: Dict[str, Any] = field(default_factory=dict)
    p_value: Optional[float] = None
    is_significant: Optional[bool] = None
    oos_periods: Optional[int] = None
    mean_oos_performance: Optional[float] = None
    performance_consistency: Optional[float] = None
    sizing_success_rate: Optional[float] = None
    improvement_rate: Optional[float] = None
    final_optimal_f: Optional[float] = None
    percentile_rank: Optional[float] = None

    @property
    def is_descriptive(self) -> bool:
        """Whether this layer describes rather than decides.

        Derived from `status` rather than stored: a second field could drift
        away from the status the orchestrator actually resolved.
        """
        return self.status == DESCRIPTIVE_LAYER_STATUS


@dataclass
class ParameterStabilityMetrics:
    """Parameter stability analysis results."""

    overall_stability: float
    parameter_drift: float
    individual_stabilities: Dict[str, float] = field(default_factory=dict)


@dataclass
class OverfittingIndicators:
    """Overfitting detection metrics."""

    mean_performance_degradation: float
    degradation_consistency: float
    is_oos_correlation: float
    oos_performance_consistency: float
    positive_periods_ratio: float
    overfitting_risk_score: float


@dataclass
class EffectSizeAnalysis:
    """
    Effect size analysis results.

    All numeric fields are None when the underlying observed statistic or
    effect size is non-finite (e.g. -inf from a fully-filtered permutation
    baseline) — not computable, never a faked/capped number.
    """

    cohens_d: Optional[float]
    effect_size_magnitude: str
    practical_significance: Optional[int]
    effect_size_ci_lower: Optional[float]
    effect_size_ci_upper: Optional[float]


@dataclass
class StatisticalPowerAnalysis:
    """
    Statistical power analysis results.

    All numeric fields are None when the underlying observed statistic or
    effect size is non-finite — not computable, never a faked/capped number.
    """

    estimated_power: Optional[float]
    power_assessment: str
    n_for_power_80: Optional[int]
    n_for_power_90: Optional[int]
    n_for_power_95: Optional[int]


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
    computation_device: str = "cpu"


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
    validatable: Optional[bool] = None  # False when OOS trades < min_trades_per_oos_period
    accumulated_trades_count: Optional[int] = None
    position_sizing_applied: Optional[bool] = None
    optimal_f: Optional[float] = None
    sizing_error: Optional[str] = None
    unsized_performance: Optional[float] = None
    sized_performance: Optional[float] = None
    sizing_benefit: Optional[float] = None
    regime_label: Optional[str] = None  # HMM regime label for this OOS period (e.g. "bull", "bear")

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
        if (
            self.sized_performance is not None
            and self.unsized_performance is not None
            and np.isfinite(self.sized_performance)
            and np.isfinite(self.unsized_performance)
        ):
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
    total_periods: int = 1
    valid_periods: int = 1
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
class BootstrapConsistencyResult:
    """Result of a block-bootstrap consistency test on pooled OOS bar returns."""

    statistic: float
    """Observed test statistic (e.g. mean or Sharpe of pooled OOS returns)."""
    p_value: float
    """Bootstrap p-value: fraction of resampled statistics >= observed statistic."""
    ci_lower: float
    """Lower bound of the bootstrap confidence interval."""
    ci_upper: float
    """Upper bound of the bootstrap confidence interval."""
    method_used: str
    """Bootstrap variant used: 'stationary', 'circular', or 'auto'."""
    n_bars: int
    """Number of OOS bars pooled for the test."""
    is_significant: bool
    """True when p_value < alpha."""
    interpretation: str
    """Human-readable interpretation of the test outcome."""


@dataclass
class RegimePerformance:
    """OOS performance statistics for a single HMM regime."""

    regime_label: str
    """Regime identifier (e.g. 'bull', 'bear', 'sideways')."""
    n_periods: int
    """Number of OOS windows where this regime was dominant."""
    mean_oos_performance: float
    """Mean OOS metric value across periods assigned to this regime."""
    std_oos_performance: float
    """Standard deviation of OOS metric values within this regime."""
    positive_periods: int
    """Number of OOS periods with positive performance within this regime."""
    coverage_pct: float
    """Fraction of total OOS periods covered by this regime (0–1)."""


@dataclass
class RegimeBreakdownResult:
    """Per-regime breakdown of OOS performance from walk-forward testing."""

    regime_performances: List[RegimePerformance]
    """One entry per detected regime, sorted by mean_oos_performance descending."""
    n_states_detected: int
    """Number of distinct HMM states detected across all OOS periods."""
    detector_config: str
    """Human-readable summary of the HMM detector configuration used."""


@dataclass
class PooledPermutationResult:
    """Result of the pooled walk-forward permutation test (Layer 4 pooled analysis)."""

    observed_statistic: Optional[float]
    """The real strategy's pooled statistic (e.g. weighted total return across windows).

    `None` when there is no pooled stream to compute it on — every window
    refused, or no testable window at all. `float(np.sum([]))` is 0.0, and a
    rendered "0.0000" is indistinguishable from a measured zero."""
    pooled_p_value: Optional[float]
    """Fraction of permuted pooled statistics >= observed_statistic.

    `None` when the pooled test could not be run. This value is PICKLED into the
    persistent cache, so a placeholder here outlives the run that invented it."""
    n_permutations: int
    """Number of permutation resamples performed."""
    pooled_statistic_name: str
    """Name of the pooled statistic. Always 'total_return' from the validation
    layer (P4b fixed it); the field stays because the report prints it and a
    silent scale is worse than a redundant one."""
    n_windows: int
    """Number of walk-forward windows included in the pooled test."""
    is_significant: Optional[bool]
    """True when pooled_p_value <= alpha, False when it is not, and `None` when
    there is no p-value at all.

    A test that could not run did not reject, but it did not fail to reject
    either: False here is a verdict, and the reporting chain read it as one."""
    null_statistics: List[float] = field(default_factory=list)
    """Null distribution of pooled statistics (one per permutation)."""


@dataclass
class PathRiskDiagnostic:
    """Diagnostic summary of path-level risk from the position sizing Monte Carlo simulation."""

    path_risk_percentile: float
    """Percentile of the realized max drawdown within the simulated distribution (0–1)."""
    realized_max_dd: float
    """Realized maximum drawdown from the OOS equity curve (simple return, positive)."""
    car_95: float
    """95th-percentile Conditional Account Risk across all simulated paths."""
    tuw_p50: float
    """Median time under water (in bars) across simulated paths."""
    tuw_p95: float
    """95th-percentile time under water (in bars) across simulated paths."""
    tuw_max: float
    """Maximum time under water observed across all simulated paths (in bars)."""
    n_simulations: int
    """Number of Monte Carlo paths used to build the distribution."""

    # 11.17: P6's exact-order-statistic confidence intervals for car_95 and
    # max_dd (VinceDrawdownRiskResult.car_ci_lower/upper, max_dd_ci_lower/upper)
    # — previously discarded when this diagnostic was built, keeping only the
    # point estimates. None means the vince result carried no CI (never
    # rendered as 0.0 or the point estimate repeated).
    car_ci_lower: Optional[float] = None
    car_ci_upper: Optional[float] = None
    max_dd_ci_lower: Optional[float] = None
    max_dd_ci_upper: Optional[float] = None

    def __post_init__(self) -> None:
        """Validate field ranges after initialization."""
        if not (0.0 <= self.path_risk_percentile <= 1.0):
            raise ValueError(f"path_risk_percentile must be in [0, 1], got {self.path_risk_percentile}")
        if self.tuw_p50 < 0.0:
            raise ValueError(f"tuw_p50 must be non-negative, got {self.tuw_p50}")
        if self.tuw_p95 < 0.0:
            raise ValueError(f"tuw_p95 must be non-negative, got {self.tuw_p95}")
        if self.tuw_max < 0.0:
            raise ValueError(f"tuw_max must be non-negative, got {self.tuw_max}")
        if self.car_ci_lower is not None and self.car_ci_upper is not None and self.car_ci_lower > self.car_ci_upper:
            raise ValueError(f"car CI is inverted: [{self.car_ci_lower}, {self.car_ci_upper}]")
        if (
            self.max_dd_ci_lower is not None
            and self.max_dd_ci_upper is not None
            and self.max_dd_ci_lower > self.max_dd_ci_upper
        ):
            raise ValueError(f"max_dd CI is inverted: [{self.max_dd_ci_lower}, {self.max_dd_ci_upper}]")


@dataclass
class WalkForwardStatisticalTests:
    """Statistical tests from walk-forward analysis."""

    consistency_test: Optional[StatisticalTestResult] = None
    stability_test: Optional[StatisticalTestResult] = None
    trend_test: Optional[StatisticalTestResult] = None
    bootstrap_test: Optional[BootstrapConsistencyResult] = None
    """Block-bootstrap consistency test on pooled OOS bar returns (None when disabled)."""

    @property
    def any_significant(self) -> bool:
        """Check if any test is significant."""
        tests = [self.consistency_test, self.stability_test, self.trend_test, self.bootstrap_test]
        return any(test and test.is_significant for test in tests if test is not None)

    @property
    def all_significant(self) -> bool:
        """Check if all available tests are significant."""
        tests = [
            test
            for test in [self.consistency_test, self.stability_test, self.trend_test, self.bootstrap_test]
            if test is not None
        ]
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

    # Extended optional fields
    oos_bar_returns_pooled: Optional[np.ndarray] = None
    """Concatenated OOS bar-level log returns across all windows (cached when cache_oos_bar_returns=True)."""
    regime_breakdown: Optional[RegimeBreakdownResult] = None
    """Per-regime OOS performance breakdown (None when enable_regime_breakdown=False)."""
    causality_check_passed: Optional[bool] = None
    """Result of the Granger-causality leakage guard (None when enable_causality_check=False)."""
    alpha: float = 0.05
    """Significance threshold used by the layer's statistical tests (config.alpha). Default
    0.05 is only for legacy pickles created before this field existed; the layer always
    populates it."""
    consistency_panel: Optional["ConsistencyPanel"] = None
    """The four descriptive Layer 3 indicators (P4b/`DG7`). `None` only on the
    legacy `tester.py` walk-forward path, which builds this object without a
    panel; `WalkForwardLayer` always populates it."""

    def get_period_comparison_table(self) -> pd.DataFrame:
        """Get detailed IS vs OOS comparison table."""
        comparison_data = []

        for result in self.oos_results:
            row = {
                "Period": result.period,
                "Train_Start": result.train_start,
                "Train_End": result.train_end,
                "OOS_Start": result.oos_start,
                "OOS_End": result.oos_end,
                "Train_Size": result.train_size,
                "OOS_Size": result.oos_size,
                "IS_Performance": result.train_performance,
                "OOS_Performance": result.oos_performance,
                "Performance_Degradation": result.train_performance - result.oos_performance,
                "Degradation_Pct": ((result.train_performance - result.oos_performance) / abs(result.train_performance))
                * 100
                if result.train_performance != 0
                else 0,
                "Trades_Count": result.accumulated_trades_count or 0,
                "Position_Sizing": "Yes" if result.position_sizing_applied else "No",
                "Optimal_F": result.optimal_f or 0.0,
                "Sizing_Benefit": result.sizing_benefit or 0.0,
                "Best_Parameters": str(result.best_params),
            }
            comparison_data.append(row)

        df = pd.DataFrame(comparison_data)

        # Add summary statistics
        if len(df) > 0:
            summary_row = {
                "Period": "SUMMARY",
                "Train_Start": "-",
                "Train_End": "-",
                "OOS_Start": "-",
                "OOS_End": "-",
                "Train_Size": df["Train_Size"].mean(),
                "OOS_Size": df["OOS_Size"].mean(),
                "IS_Performance": df["IS_Performance"].mean(),
                "OOS_Performance": df["OOS_Performance"].mean(),
                "Performance_Degradation": df["Performance_Degradation"].mean(),
                "Degradation_Pct": df["Degradation_Pct"].mean(),
                "Trades_Count": df["Trades_Count"].sum(),
                "Position_Sizing": f"{df[df['Position_Sizing'] == 'Yes'].shape[0]}/{len(df)}",
                "Optimal_F": df["Optimal_F"].mean(),
                "Sizing_Benefit": df["Sizing_Benefit"].mean(),
                "Best_Parameters": "Various",
            }
            df = pd.concat([df, pd.DataFrame([summary_row])], ignore_index=True)

        return df

    def get_performance_time_series(self) -> pd.DataFrame:
        """Get performance metrics over time."""
        time_series_data = []

        for result in self.oos_results:
            # Create time series entry for this period
            row = {
                "Period": result.period,
                "Period_End": result.oos_end,
                "IS_Performance": result.train_performance,
                "OOS_Performance": result.oos_performance,
                "Cumulative_OOS": 0.0,  # Will be calculated below
                "Performance_Ratio": result.oos_performance / result.train_performance
                if result.train_performance != 0
                else 0,
                "Trades_This_Period": result.accumulated_trades_count or 0,
                "Optimal_F": result.optimal_f or 0.0,
                "Sizing_Applied": 1 if result.position_sizing_applied else 0,
            }
            time_series_data.append(row)

        df = pd.DataFrame(time_series_data)

        # Calculate cumulative OOS performance
        if len(df) > 0:
            df["Cumulative_OOS"] = df["OOS_Performance"].cumsum()

            # Add rolling statistics
            df["Rolling_OOS_Mean"] = df["OOS_Performance"].rolling(window=3, min_periods=1).mean()
            df["Rolling_OOS_Std"] = df["OOS_Performance"].rolling(window=3, min_periods=1).std()
            df["Performance_Trend"] = df["OOS_Performance"].diff()

        return df

    def get_parameter_stability_analysis(self) -> ParameterStabilityMetrics:
        """Get parameter stability metrics."""
        if not self.parameter_stability or len(self.parameter_stability) < 2:
            return ParameterStabilityMetrics(overall_stability=0.0, parameter_drift=1.0)

        individual_stabilities = {}

        # Get all parameter names from first period
        if self.parameter_stability:
            param_names = list(self.parameter_stability[0].keys())

            for param_name in param_names:
                param_values = []
                for period_params in self.parameter_stability:
                    if param_name in period_params:
                        value = period_params[param_name]
                        # Handle different parameter types
                        if isinstance(value, (int, float)):
                            param_values.append(float(value))
                        elif isinstance(value, str):
                            # For categorical parameters, use hash for stability measure
                            param_values.append(float(hash(value) % 1000))

                if len(param_values) > 1:
                    # Calculate coefficient of variation as stability measure
                    mean_val = np.mean(param_values)
                    std_val = np.std(param_values)
                    cv = std_val / abs(mean_val) if mean_val != 0 else float("inf")
                    individual_stabilities[f"{param_name}_stability"] = 1.0 / (1.0 + cv)  # Higher is more stable

        # Overall stability score (average of all parameter stabilities)
        overall_stability = np.mean(list(individual_stabilities.values())) if individual_stabilities else 0.0

        # Parameter drift measure (how much parameters change over time)
        parameter_changes = []
        for i in range(1, len(self.parameter_stability)):
            changes = 0
            total_params = 0
            for param_name in param_names:
                if param_name in self.parameter_stability[i] and param_name in self.parameter_stability[i - 1]:
                    total_params += 1
                    if str(self.parameter_stability[i][param_name]) != str(self.parameter_stability[i - 1][param_name]):
                        changes += 1

            if total_params > 0:
                parameter_changes.append(changes / total_params)

        parameter_drift = np.mean(parameter_changes) if parameter_changes else 0.0

        return ParameterStabilityMetrics(
            overall_stability=overall_stability,
            parameter_drift=parameter_drift,
            individual_stabilities=individual_stabilities,
        )

    def get_overfitting_indicators(self) -> OverfittingIndicators:
        """Get overfitting detection metrics."""
        if not self.oos_results:
            return OverfittingIndicators(
                mean_performance_degradation=0.0,
                degradation_consistency=0.0,
                is_oos_correlation=0.0,
                oos_performance_consistency=0.0,
                positive_periods_ratio=0.0,
                overfitting_risk_score=0.0,
            )

        # Extract IS and OOS performances
        is_performances = [r.train_performance for r in self.oos_results]
        oos_performances = [r.oos_performance for r in self.oos_results]

        if len(is_performances) > 0 and len(oos_performances) > 0:
            # Performance degradation metrics
            degradations = [is_perf - oos_perf for is_perf, oos_perf in zip(is_performances, oos_performances)]

            mean_performance_degradation = np.mean(degradations)
            degradation_consistency = 1.0 - (np.std(degradations) / (abs(np.mean(degradations)) + 1e-8))

            # Correlation between IS and OOS performance (lower correlation indicates overfitting)
            if len(is_performances) > 2:
                correlation = np.corrcoef(is_performances, oos_performances)[0, 1]
                is_oos_correlation = correlation if not np.isnan(correlation) else 0.0
            else:
                is_oos_correlation = 0.0

            # Performance consistency (lower std indicates less overfitting)
            oos_performance_consistency = 1.0 / (1.0 + np.std(oos_performances))

            # Percentage of periods with positive OOS performance
            positive_periods = sum(1 for perf in oos_performances if perf > 0)
            positive_periods_ratio = positive_periods / len(oos_performances)

            # Overall overfitting score (0 = high overfitting risk, 1 = low overfitting risk)
            consistency_weight = 0.3
            correlation_weight = 0.3
            positive_ratio_weight = 0.4

            overfitting_risk_score = (
                oos_performance_consistency * consistency_weight
                + max(0, is_oos_correlation) * correlation_weight
                + positive_periods_ratio * positive_ratio_weight
            )

            return OverfittingIndicators(
                mean_performance_degradation=mean_performance_degradation,
                degradation_consistency=degradation_consistency,
                is_oos_correlation=is_oos_correlation,
                oos_performance_consistency=oos_performance_consistency,
                positive_periods_ratio=positive_periods_ratio,
                overfitting_risk_score=overfitting_risk_score,
            )

        # Return default values if no data
        return OverfittingIndicators(
            mean_performance_degradation=0.0,
            degradation_consistency=0.0,
            is_oos_correlation=0.0,
            oos_performance_consistency=0.0,
            positive_periods_ratio=0.0,
            overfitting_risk_score=0.0,
        )

    @property
    def oos_periods(self) -> List[OOSPeriodResult]:
        """Alias for oos_results for backward compatibility."""
        return self.oos_results

    @property
    def summary_statistics(self) -> WalkForwardSummaryStats:
        """Alias for summary_stats for backward compatibility."""
        return self.summary_stats


@dataclass
class PermutationResults:
    """Results from permutation testing."""

    test_statistic: float
    p_value: float
    confidence_interval: Tuple[float, float]
    effect_size: float
    is_significant: bool
    # VALID replicate count (matches the nan-aware effect_size/CI basis above,
    # DG2/item 16 — failed replicates excluded, never counted). See
    # n_permutations_attempted below for the separate, explicitly-named total.
    n_samples: int
    method: str

    # Phase 1 objective metric reused verbatim as the permutation test statistic's name
    # (e.g. "sharpe_ratio"). None when not populated by the caller.
    observed_metric_name: Optional[str] = None
    # Adaptive minimum-trades threshold used to filter permutation param sets.
    min_trades_threshold: Optional[int] = None
    # Total param sets filtered by the min-trades gate, summed across all permutation iterations.
    n_filtered_param_sets: int = 0
    # Number of permutation iterations where ALL param sets were filtered by the min-trades gate.
    iterations_fully_filtered: int = 0
    # Overall verdict: "PASS" / "FAIL" / "NOT_VALIDATABLE" (mirrors WalkForwardResults /
    # PositionSizingResults convention).
    recommendation: Optional[str] = None
    # Significance threshold used for is_significant (config.alpha). Default 0.05 is only
    # for legacy pickles created before this field existed; the layer always populates it.
    alpha: float = 0.05
    # RS3/VT1 (P2): the named return-series convention this test's statistic ACTUALLY
    # consumes today, inspectable from the result object. Populated by
    # permutation_layer.py's Layer 2 gate and tester.py's run_bar_permutation_test —
    # both score `best_metric_value`, which optimization.py computes from
    # `trade_returns_array` (optimization.py:404-447): PER_TRADE, not IN_MARKET_BARS.
    # Migrating Layer 2's statistic basis to IN_MARKET_BARS (RS4's resampling-family
    # default) is FUTURE scope, not P2's — this field states today's truth so it is
    # never a promise the code doesn't keep. None only for legacy pickles predating it.
    series_kind: Optional[ReturnSeriesKind] = None
    # RS5 (P2): scale-sensitive label for reporting (e.g. "per-trade sharpe_ratio").
    # P11 renders it; P2 only populates the field.
    series_label: Optional[str] = None
    # DG2/item 16 (P2): total replicates ATTEMPTED, including failures excluded from
    # n_samples above. Kept as a separate, explicitly-named field rather than folded
    # into n_samples so the two counts are never ambiguous.
    n_permutations_attempted: Optional[int] = None

    def get_pvalue_distribution(self) -> np.ndarray:
        """Get p-value distribution for visualization."""
        # For single test results, create a synthetic distribution around the actual p-value
        # In practice, this would come from multiple permutation runs
        if hasattr(self, "permutation_statistics") and self.permutation_statistics is not None:
            return np.array(self.permutation_statistics)
        else:
            # Generate synthetic distribution for visualization purposes
            # This should ideally be stored during permutation testing
            np.random.seed(42)  # For reproducibility
            synthetic_distribution = np.random.beta(
                max(0.1, self.p_value * 100), max(0.1, (1 - self.p_value) * 100), size=1000
            )
            return synthetic_distribution

    def get_effect_size_analysis(self) -> EffectSizeAnalysis:
        """Get effect size metrics and confidence intervals."""
        # Not computable when the observed statistic or effect size is non-finite
        # (e.g. -inf baseline from a fully-filtered permutation run). Return an
        # explicit not-computable state instead of a faked/capped number.
        if not np.isfinite(self.test_statistic) or not np.isfinite(self.effect_size):
            return EffectSizeAnalysis(
                cohens_d=None,
                effect_size_magnitude="NOT_COMPUTABLE",
                practical_significance=None,
                effect_size_ci_lower=None,
                effect_size_ci_upper=None,
            )

        # Add effect size confidence interval if available
        if hasattr(self, "effect_size_ci") and self.effect_size_ci is not None:
            ci_lower = self.effect_size_ci[0]
            ci_upper = self.effect_size_ci[1]
        else:
            # Estimate confidence interval using standard error approximation
            # This is a rough approximation - ideally would be calculated during testing
            se_effect = 0.2  # Conservative estimate
            ci_lower = self.effect_size - 1.96 * se_effect
            ci_upper = self.effect_size + 1.96 * se_effect

        return EffectSizeAnalysis(
            cohens_d=self.effect_size,
            effect_size_magnitude=self._classify_effect_size(self.effect_size),
            practical_significance=1 if abs(self.effect_size) > 0.3 else 0,  # Cohen's convention
            effect_size_ci_lower=ci_lower,
            effect_size_ci_upper=ci_upper,
        )

    def get_statistical_power_analysis(self) -> StatisticalPowerAnalysis:
        """Get statistical power and sample size recommendations."""
        # Not computable when the observed statistic or effect size is non-finite
        # (e.g. -inf baseline from a fully-filtered permutation run). Return an
        # explicit not-computable state instead of a faked/capped number.
        if not np.isfinite(self.test_statistic) or not np.isfinite(self.effect_size):
            return StatisticalPowerAnalysis(
                estimated_power=None,
                power_assessment="NOT_COMPUTABLE",
                n_for_power_80=None,
                n_for_power_90=None,
                n_for_power_95=None,
            )

        # Estimate statistical power based on effect size and sample size
        # Using Cohen's power analysis approximations
        if self.n_samples > 0:
            # Rough power estimate for t-test with given effect size and sample size
            # This is a simplified approximation
            delta = abs(self.effect_size) * np.sqrt(self.n_samples / 2)

            # Convert delta to approximate power using normal approximation
            critical_value = stats.norm.ppf(0.975)  # For alpha = 0.05, two-tailed
            power_estimate = 1 - stats.norm.cdf(critical_value - delta) + stats.norm.cdf(-critical_value - delta)

            estimated_power = min(0.99, max(0.01, power_estimate))
        else:
            estimated_power = 0.0

        # Sample size recommendations for different power levels
        n_for_power_80 = 10
        n_for_power_90 = 10
        n_for_power_95 = 10

        if abs(self.effect_size) > 0.01:  # Avoid division by very small numbers
            # Rough sample size calculation for t-test
            # n ≈ 2 * (z_α/2 + z_β)² / δ²
            z_alpha = 1.96  # For alpha = 0.05

            z_beta_80 = stats.norm.ppf(0.8)
            n_for_power_80 = max(10, int(2 * ((z_alpha + z_beta_80) ** 2) / (self.effect_size**2)))

            z_beta_90 = stats.norm.ppf(0.9)
            n_for_power_90 = max(10, int(2 * ((z_alpha + z_beta_90) ** 2) / (self.effect_size**2)))

            z_beta_95 = stats.norm.ppf(0.95)
            n_for_power_95 = max(10, int(2 * ((z_alpha + z_beta_95) ** 2) / (self.effect_size**2)))
        else:
            n_for_power_80 = 10000  # Very large sample needed
            n_for_power_90 = 10000
            n_for_power_95 = 10000

        # Power assessment
        if estimated_power >= 0.8:
            power_assessment = "ADEQUATE"
        elif estimated_power >= 0.6:
            power_assessment = "MODERATE"
        else:
            power_assessment = "LOW"

        return StatisticalPowerAnalysis(
            estimated_power=estimated_power,
            power_assessment=power_assessment,
            n_for_power_80=n_for_power_80,
            n_for_power_90=n_for_power_90,
            n_for_power_95=n_for_power_95,
        )

    def _classify_effect_size(self, effect_size: float) -> str:
        """Classify effect size magnitude using Cohen's conventions."""
        abs_effect = abs(effect_size)
        if abs_effect >= 0.8:
            return "LARGE"
        elif abs_effect >= 0.5:
            return "MEDIUM"
        elif abs_effect >= 0.2:
            return "SMALL"
        else:
            return "NEGLIGIBLE"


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
    robustness_score: Optional[float]
    statistical_confidence: Optional[float]
    """`None` when the test could not be run.

    Both scores are derived from a p-value, and a refused test has none. The
    0.0 that stood in for the absence rendered as "0.0000", a 0%-wide
    confidence bar and a "LOW" grade — a strategy scored at the bottom of a
    scale it never entered."""

    def __post_init__(self):
        """Validate interpretation fields."""
        if self.robustness_score is not None and not (0.0 <= self.robustness_score <= 1.0):
            raise ValueError("robustness_score must be between 0 and 1")
        if self.statistical_confidence is not None and not (0.0 <= self.statistical_confidence <= 1.0):
            raise ValueError("statistical_confidence must be between 0 and 1")

    @property
    def confidence_level(self) -> str:
        """Classify confidence level, or say it was never measured."""
        if self.statistical_confidence is None:
            return "NOT_REPORTED"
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
    aggregate_analysis: Optional[AggregateAnalysis]
    """`None` from the validation layer (P4b): `AggregateAnalysis` carried the
    deleted `significance_rate > 0.5 AND mean_p < alpha` composite gate and the
    FDR-corrected p-value list, and Layer 4 produces neither. Still populated by
    `tester.py`'s legacy walk-forward permutation entry point, which owns the
    type and is re-posed in P11."""
    interpretation: PermutationInterpretation

    # Pooled permutation analysis (new in scaffold)
    pooled_analysis: Optional[PooledPermutationResult] = None
    """Pooled permutation result across all OOS windows.

    ALWAYS populated by the validation layer, including on a refused run: it is
    what carries `verdict`, and dropping it made a computed verdict
    unrecoverable and left the Phase 4 report with nothing to render. `None`
    only on the legacy `tester.py` path, which produces no pooled verdict."""
    window_results: List["WindowNullResult"] = field(default_factory=list)
    """The typed per-window DESCRIPTIVE records behind `permutation_results`
    (P4b). Empty on the legacy `tester.py` path."""

    # RS3/VT1 (P2): populated by tester.py's run_walk_forward_permutation, whose
    # original_oos_performance (tester.py:796/1160) and permuted_performance
    # (tester.py, per-permutation loop) are BOTH `calculate_performance_metrics`
    # applied to per-trade log returns (`trade_returns` / `_oos_trade_returns_cache`)
    # — PER_TRADE, verified by tracing both call sites, not assumed.
    series_kind: Optional[ReturnSeriesKind] = None
    # RS5 (P2): scale-sensitive label for reporting. P11 renders it.
    series_label: Optional[str] = None

    @property
    def pooled_verdict(self) -> Optional["PooledOOSVerdict"]:
        """The single Layer 4 verdict (P4b), or `None` on the legacy path.

        A property rather than a field: the verdict lives on
        `pooled_analysis` and a second copy could drift from it.
        """
        return getattr(self.pooled_analysis, "verdict", None)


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
        return abs(self.std / self.mean) if self.mean != 0 else float("inf")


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
        return self.sizing_success_rate > 0.5 and self.improvement_rate > 0.5 and self.sizing_benefits.is_beneficial


@dataclass
class PositionSizingResults:
    """Results from position sizing validation."""

    strategy_class: str
    optimizer_id: str  # Unique identifier for optimizer configuration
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

    # Path-risk diagnostic (computed when PositionSizingLayerConfig.compute_path_risk_diagnostic=True)
    path_risk_diagnostic: Optional[PathRiskDiagnostic] = None
    """Full path-risk diagnostic including TUW percentiles and CAR distribution summary."""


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
        # Only invariants every sample satisfies: min <= p5 <= p95 <= max and min <= mean <= max.
        # The mean may fall outside [p5, p95] in a skewed sample (49 zeros and one 100: mean 2, p95 0).
        # Checked up to float rounding (relative 1e-12 of the range's magnitude): np.mean of a constant
        # sample can land one ulp off it, e.g. 50 copies of 0.1 average 0.09999999999999998.
        tolerance = 1e-12 * max(abs(self.min), abs(self.max))
        percentiles = [self.min, self.p5, self.p95, self.max]
        if any(lower > upper + tolerance for lower, upper in zip(percentiles, percentiles[1:])):
            raise ValueError("Percentiles must be ordered correctly")
        if not (self.min - tolerance <= self.mean <= self.max + tolerance):
            raise ValueError("mean must lie within [min, max]")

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

    # Scope metadata
    oos_only: bool = True
    """True when the monkey test was run on OOS bars only (recommended default)."""
    # `empirical_hold_prob` was removed with P5: the activity-matched random-signal
    # sampler it configured is gone, and the exposure-segment re-placement null
    # preserves the real trading frequency exactly rather than approximating it with
    # a hold probability. See `MonkeyPlacementResults.time_in_market_layout` for the
    # measured value.

    # RS3/VT1 (P2): populated by TesterCore.run_monkey_test (tester.py), whose
    # monkey_strategy_func scores backtest_result.trade_returns — PER_TRADE, per
    # RS4's win-rate/expectancy family default. Any FUTURE producer of this
    # dataclass (e.g. a redesigned monkey_test_layer.py, P5's scope) owns its own
    # population and may leave this None until it declares its own series.
    series_kind: Optional[ReturnSeriesKind] = None
    # RS5 (P2): scale-sensitive label for reporting. P11 renders it.
    series_label: Optional[str] = None
    # 11.16: path to the rendered detailed HTML report, set by the producing
    # layer when phase reports are enabled. None means no report was generated
    # (reports disabled, no output_dir, or generation failed).
    detailed_report_path: Optional[str] = None


@dataclass
class ComprehensiveResults:
    """Comprehensive results from all validation layers."""

    # Core results from each validation layer
    in_sample_optimization: Optional[OptimizationLayerResult] = None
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
    optimizer_id: str = ""  # Unique identifier for optimizer configuration
    best_parameters_used: Dict[str, Any] = field(default_factory=dict)

    def get_validation_layer_details(self) -> Dict[str, ValidationLayerDetail]:
        """Get detailed metrics for each validation layer."""
        layer_details = {}

        # Layer 1: In-Sample Optimization
        opt_metrics = {}
        if self.in_sample_optimization is not None:
            opt_metrics = {
                "best_params": self.in_sample_optimization.best_params,
                "best_performance": self.in_sample_optimization.best_performance,
                "optimization_success": self.in_sample_optimization.optimization_success,
                "n_parameter_combinations": self.in_sample_optimization.n_parameter_combinations,
                "metric_used": self.in_sample_optimization.metric_used,
            }
        layer_details["layer_1_optimization"] = ValidationLayerDetail(
            status=self.layer_1_in_sample_optimization,
            description="Basic strategy performance optimization",
            passed=self.layer_1_in_sample_optimization == "PASS",
            metrics=opt_metrics,
        )

        # Layer 2: In-Sample Permutation Test
        if self.in_sample_permutation_test:
            layer_details["layer_2_permutation"] = ValidationLayerDetail(
                status=self.layer_2_in_sample_permutation,
                description="Statistical significance of strategy performance",
                passed=self.layer_2_in_sample_permutation == "PASS",
                p_value=self.in_sample_permutation_test.p_value,
                is_significant=self.in_sample_permutation_test.is_significant,
            )
        else:
            layer_details["layer_2_permutation"] = ValidationLayerDetail(
                status="SKIPPED", description="Permutation test not executed", passed=False
            )

        # Layer 3: Walk-Forward Test
        if self.walk_forward_test:
            layer_details["layer_3_walkforward"] = ValidationLayerDetail(
                status=self.layer_3_walk_forward,
                description="Out-of-sample validation across time",
                passed=self.layer_3_walk_forward == "PASS",
                oos_periods=len(self.walk_forward_test.oos_periods),
                mean_oos_performance=self.walk_forward_test.summary_statistics.mean_oos_performance,
                performance_consistency=getattr(self.walk_forward_test.summary_statistics, "consistency_score", 0.0),
            )
        else:
            layer_details["layer_3_walkforward"] = ValidationLayerDetail(
                status="SKIPPED", description="Walk-forward test not executed", passed=False
            )

        # Layer 4: Walk-Forward Permutation
        if self.walk_forward_permutation_test:
            # The validation layer answers with ONE pooled verdict and publishes
            # `aggregate_analysis=None` (P4b). The verdict is the real result, so
            # it is read first; the legacy `tester.py` entry point still fills the
            # aggregate and is read only when no verdict exists. Neither is
            # invented when both are absent.
            pooled_verdict = self.walk_forward_permutation_test.pooled_verdict
            aggregate = self.walk_forward_permutation_test.aggregate_analysis
            if pooled_verdict is not None:
                layer_4_p_value = pooled_verdict.p_value
                layer_4_significant = pooled_verdict.is_significant
            elif aggregate is not None:
                layer_4_p_value = aggregate.mean_p_value
                layer_4_significant = aggregate.is_robust
            else:
                layer_4_p_value = None
                layer_4_significant = None
            layer_details["layer_4_wf_permutation"] = ValidationLayerDetail(
                status=self.layer_4_walk_forward_permutation,
                description="Statistical significance of walk-forward results",
                passed=self.layer_4_walk_forward_permutation == "PASS",
                p_value=layer_4_p_value,
                is_significant=layer_4_significant,
            )
        else:
            layer_details["layer_4_wf_permutation"] = ValidationLayerDetail(
                status="SKIPPED", description="Walk-forward permutation test not executed", passed=False
            )

        # Layer 5: Position Sizing
        if self.position_sizing_results:
            layer_details["layer_5_position_sizing"] = ValidationLayerDetail(
                status=self.layer_5_walk_forward_position_sizing,
                description="Position sizing optimization effectiveness",
                passed=self.layer_5_walk_forward_position_sizing == "PASS",
                sizing_success_rate=self.position_sizing_results.position_sizing_summary.sizing_success_rate,
                improvement_rate=self.position_sizing_results.position_sizing_summary.improvement_rate,
                final_optimal_f=self.position_sizing_results.position_sizing_summary.optimal_f_statistics.final_f,
            )
        else:
            layer_details["layer_5_position_sizing"] = ValidationLayerDetail(
                status="SKIPPED", description="Position sizing validation not executed", passed=False
            )

        # Optional: Monkey Test
        if self.monkey_test:
            layer_details["optional_monkey_test"] = ValidationLayerDetail(
                status=self.optional_monkey_test,
                description="Comparison against random strategies",
                passed=self.optional_monkey_test == "PASS",
                percentile_rank=self.monkey_test.percentile_rank,
                p_value=self.monkey_test.p_value,
                is_significant=self.monkey_test.is_significant,
            )
        else:
            layer_details["optional_monkey_test"] = ValidationLayerDetail(
                status="SKIPPED", description="Monkey test not executed", passed=False
            )

        return layer_details

    def get_failure_analysis(self) -> Dict[str, List[str]]:
        """Get detailed failure reasons for each failed layer.

        A DESCRIPTIVE layer is skipped entirely: it ran no gate, so it failed
        none, and the generic "Failed to meet validation criteria" fallback
        below would attach an invented reason to a layer that never had criteria.
        """
        failure_analysis = {}
        layer_details = self.get_validation_layer_details()

        for layer_name, details in layer_details.items():
            if not details.passed and details.status != "SKIPPED" and not details.is_descriptive:
                reasons = []

                if layer_name == "layer_1_optimization":
                    if details.metrics.get("best_score", 0) <= 0:
                        reasons.append("Strategy shows negative or zero returns")
                    if details.metrics.get("num_trades", 0) < 10:
                        reasons.append("Insufficient number of trades for reliable analysis")

                elif layer_name == "layer_2_permutation":
                    p_val = details.p_value if details.p_value is not None else 1.0
                    if p_val > 0.05:
                        reasons.append(f"P-value ({p_val:.3f}) exceeds significance threshold (0.05)")
                    if not details.is_significant:
                        reasons.append("Strategy performance not statistically significant")

                elif layer_name == "layer_3_walkforward":
                    moos = details.mean_oos_performance if details.mean_oos_performance is not None else 0.0
                    if moos <= 0:
                        reasons.append("Negative mean out-of-sample performance")
                    # performance_consistency not stored in ValidationLayerDetail; skip check

                elif layer_name == "layer_4_wf_permutation":
                    # No p-value means the pooled test could not be RUN
                    # (NOT_VALIDATABLE). Substituting 1.0 would report a measured
                    # non-rejection where there was no measurement at all.
                    if details.p_value is None:
                        reasons.append(
                            "Pooled out-of-sample test could not be run — no p-value was produced "
                            f"(status {details.status})"
                        )
                    elif details.p_value > 0.05:
                        reasons.append(f"Walk-forward p-value ({details.p_value:.3f}) not significant")
                    # `is False`, never `not ...`: a refused verdict carries
                    # `None` here, and a falsy check would put a significance
                    # OUTCOME on a test that produced none.
                    if details.is_significant is False:
                        reasons.append("Walk-forward results not statistically significant")

                elif layer_name == "layer_5_position_sizing":
                    sr = details.sizing_success_rate if details.sizing_success_rate is not None else 0.0
                    if sr < 0.6:
                        reasons.append(f"Low position sizing success rate ({sr:.1%})")
                    ir = details.improvement_rate if details.improvement_rate is not None else 0.0
                    if ir < 0.5:
                        reasons.append("Position sizing improves performance in <50% of periods")

                elif layer_name == "optional_monkey_test":
                    pr = details.percentile_rank if details.percentile_rank is not None else 0.0
                    if pr < 95:
                        reasons.append(f"Strategy ranks below 95th percentile ({pr:.1f}%)")

                if not reasons:
                    reasons.append("Failed to meet validation criteria")

                failure_analysis[layer_name] = reasons

        return failure_analysis

    def get_layer_metrics(self, layer_name: str) -> Dict[str, float]:
        """Get the numeric fields of a validation layer's detail.

        `ValidationLayerDetail` is a dataclass, not a mapping: iterating it with
        `.items()` raised AttributeError for every layer. Booleans are excluded
        along with `passed` — `isinstance(True, int)` is True, and a verdict
        rendered as 1.0 in a metrics dict is a verdict pretending to be a
        measurement.
        """
        layer_details = self.get_validation_layer_details()
        if layer_name not in layer_details:
            return {}

        details = layer_details[layer_name]
        metrics = {}
        for detail_field in fields(details):
            if detail_field.name in ("passed", "metrics"):
                continue
            value = getattr(details, detail_field.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            metrics[detail_field.name] = float(value)

        return metrics

    def get_validation_summary_table(self) -> pd.DataFrame:
        """Get validation summary as structured table."""
        layer_details = self.get_validation_layer_details()
        failure_analysis = self.get_failure_analysis()

        summary_data = []
        for layer_name, details in layer_details.items():
            # A descriptive layer gets neither tick nor cross: it ran no gate to
            # pass or fail, and a cross beside it reads as a failed one.
            if details.is_descriptive:
                passed_mark = "—"
            elif details.passed:
                passed_mark = "✅"
            else:
                passed_mark = "❌"
            row = {
                "Layer": layer_name.replace("_", " ").title(),
                "Status": details.status,
                "Description": details.description,
                "Passed": passed_mark,
                "Key_Metric": "",
                "Failure_Reasons": "",
            }

            # Add key metric based on layer type
            if layer_name == "layer_1_optimization" and details.metrics:
                row["Key_Metric"] = f"Score: {details.metrics.get('best_score', 0):.3f}"
            elif details.p_value is not None:
                row["Key_Metric"] = f"P-value: {details.p_value:.3f}"
            elif details.mean_oos_performance is not None:
                row["Key_Metric"] = f"OOS Performance: {details.mean_oos_performance:.3f}"
            elif details.sizing_success_rate is not None:
                row["Key_Metric"] = f"Success Rate: {details.sizing_success_rate:.1%}"
            elif details.percentile_rank is not None:
                row["Key_Metric"] = f"Percentile: {details.percentile_rank:.1f}%"

            # Add failure reasons
            if layer_name in failure_analysis:
                row["Failure_Reasons"] = "; ".join(failure_analysis[layer_name])

            summary_data.append(row)

        return pd.DataFrame(summary_data)

    @property
    def overall_score(self) -> float:
        """Calculate overall validation score (0-1)."""
        if self.total_layers == 0:
            return 0.0
        return self.layers_passed / self.total_layers

    @property
    def validation_strength(self) -> str:
        """Get validation strength assessment."""
        score = self.overall_score
        if score >= 0.8:
            return "EXCELLENT"
        elif score >= 0.6:
            return "GOOD"
        elif score >= 0.4:
            return "FAIR"
        elif score >= 0.2:
            return "POOR"
        else:
            return "FAILED"
