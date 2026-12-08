"""
Position Sizing Result Objects

This module defines proper typed result objects to replace dictionary returns
from position sizing functions, providing type safety and clear interfaces.
"""

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from src.core.return_series import ReturnSeriesKind


@dataclass
class VinceDrawdownRiskResult:
    """Results from Vince drawdown risk analysis."""

    # Core drawdown metrics
    peaks: np.ndarray
    drawdowns: np.ndarray
    max_dd: float
    car: float  # Current Account Risk
    rrr: float  # Risk-Return Ratio
    ruin_risk: float

    # Additional metadata. R#4c/F7: the single `confidence` knob conflated two
    # different levels, so they are now declared separately.
    quantile_level: float
    """p of the REPORTED CAR quantile (the p-quantile of the per-path max-drawdown
    distribution). Nothing to do with the confidence of any interval."""
    ci_level: float
    """Coverage of the reported order-statistic confidence intervals, and the level
    whose z-score drives the n_simulations sizing formula. Intentionally DECOUPLED
    from the reported quantile (Layer 5's `car_confidence` feeds `quantile_level`
    only), so changing which CAR quantile is reported no longer silently changes
    how many simulations were run."""
    n_simulations: int
    initial_capital: float
    ruin_threshold: float
    returns_mode: bool  # True if input was returns, False if P&L

    # Path-risk distribution diagnostics (populated when compute_path_risk_diagnostic=True)
    path_max_dds_distribution: Optional[np.ndarray] = None
    """Array of per-path maximum drawdowns (simple return, positive) from the simulation."""
    tuw_p50: Optional[float] = None
    """Median time under water (in bars) across simulated paths."""
    tuw_p95: Optional[float] = None
    """95th-percentile time under water (in bars) across simulated paths."""
    tuw_max: Optional[float] = None
    """Maximum time under water observed across all simulated paths (in bars)."""

    # RS3/RS4 (validation-transparency): the series this result was computed
    # from, declared as a typed field rather than a tacit convention. Vince
    # HPRs are ALWAYS per-trade returns.
    series_kind: ReturnSeriesKind = ReturnSeriesKind.PER_TRADE

    # R#4b: max_dd is a quantile of the per-path max-drawdown distribution
    # (not the raw maximum) — this records which quantile, explicitly.
    max_dd_quantile_level: float = 0.99

    # R#4c/VT1: n_simulations is sized per target estimator; these record how.
    n_sims_target_ruin_risk: Optional[int] = None
    """Simulations required for ruin_risk via the proportion-CI formula at p=0.5
    (the variance-maximizing case, since ruin_risk can fall anywhere in [0,1])."""
    n_sims_target_car: Optional[int] = None
    """Simulations required for the CAR quantile at p=quantile_level. This is a
    RANK (probability) precision target: it controls F(car_hat) landing within
    +/- rank_error of quantile_level, NOT the width of car_hat in drawdown units.

    There is deliberately no companion target for the reported max_dd (p99):
    since p(1-p) <= 0.25 for every p, the ruin_risk term at p=0.5 dominates both
    this term and any p99 term for every admissible input, so a p99 "target"
    could never govern n_simulations and would only imply a precision guarantee
    the sizing does not provide. The p99 estimator's value precision is carried
    by max_dd_ci_lower/upper instead."""
    rank_error: Optional[float] = None
    """The RESOLVED rank half-width the sizing was computed for. When the caller
    omits `error` it resolves to min(0.01, (1 - quantile_level)/2), so this field
    records the band [quantile_level - rank_error, quantile_level + rank_error]
    that n_simulations actually targets."""
    n_sims_rationale: Optional[str] = None
    """Plain-language explanation of how n_simulations was derived from the
    per-target counts above, including what the formula does and does not control."""

    # F7/weak-spots verdict C: rank precision is not value precision, so the
    # value-scale uncertainty of each reported quantile is surfaced explicitly as
    # a distribution-free order-statistic interval (no normal approximation, no
    # density estimate) at `ci_level`, with coverage at least nominal.
    #
    # SCOPE (all four bounds): these bracket the quantile of the BOOTSTRAP
    # RESAMPLING DISTRIBUTION conditional on the observed trade multiset — i.e.
    # the Monte Carlo error at this n_simulations. They do NOT capture estimation
    # uncertainty arising from the finite trade sample the paths were drawn from.
    car_ci_lower: Optional[float] = None
    car_ci_upper: Optional[float] = None
    max_dd_ci_lower: Optional[float] = None
    max_dd_ci_upper: Optional[float] = None

    # Round 2, finding 3: rrr = cagr / car, but cagr itself used to be computed and
    # discarded, so the numerator of the reported ratio was unauditable.
    #
    # F7-c: the horizon `cagr` was annualized over used to be `cagr_horizon_trades
    # / periods_per_year` — the trade COUNT, not a clock. A resampled path replays
    # every trade in the array exactly once, but its trades were placed somewhere
    # across the calibration WINDOW (a walk-forward OOS slice, an optimization
    # window, ...): the window's bar span is what elapsed, regardless of how many
    # trades the strategy happened to place in it. `cagr_horizon_bars` /
    # `cagr_horizon_years` now carry that window explicitly, supplied by the
    # caller (never inferred from `n_trades` or `n_simulations`). When the caller
    # does not supply a horizon at all, `cagr`/`rrr` are NaN and both horizon
    # fields are None — an honest "not computed", not a fabricated one.
    cagr: float = float("nan")
    """Annualized growth of the MEAN final equity across simulated paths, over
    `cagr_horizon_years`. NaN when the caller supplied no horizon."""
    cagr_horizon_bars: Optional[int] = None
    """Number of bars the calibration window spans, as supplied by the caller.
    None when the caller specified the horizon via `horizon_years` directly, or
    supplied no horizon at all."""
    cagr_horizon_years: Optional[float] = None
    """The elapsed horizon `cagr` is annualized over, in years. Always populated
    together with a finite `cagr` (and only then) — a typed invariant enforced in
    `__post_init__`, so the two fields can never silently drift apart."""

    def __post_init__(self):
        """Validate result fields after initialization."""
        # Validate ranges
        if not (0 <= self.ruin_risk <= 1):
            raise ValueError(f"Ruin risk must be [0,1], got {self.ruin_risk}")
        if self.max_dd < 0:
            raise ValueError(f"Max drawdown must be >= 0, got {self.max_dd}")
        if self.car < 0:
            raise ValueError(f"CAR must be >= 0, got {self.car}")
        if not (0 < self.quantile_level < 1):
            raise ValueError(f"quantile_level must be (0,1), got {self.quantile_level}")
        if not (0 < self.ci_level < 1):
            raise ValueError(f"ci_level must be (0,1), got {self.ci_level}")
        if self.car_ci_lower is not None and self.car_ci_upper is not None:
            if self.car_ci_lower > self.car_ci_upper:
                raise ValueError(f"car CI is inverted: [{self.car_ci_lower}, {self.car_ci_upper}]")
        if self.max_dd_ci_lower is not None and self.max_dd_ci_upper is not None:
            if self.max_dd_ci_lower > self.max_dd_ci_upper:
                raise ValueError(f"max_dd CI is inverted: [{self.max_dd_ci_lower}, {self.max_dd_ci_upper}]")
        if not (0 < self.max_dd_quantile_level < 1):
            raise ValueError(f"max_dd_quantile_level must be (0,1), got {self.max_dd_quantile_level}")
        if self.n_sims_target_ruin_risk is not None and self.n_sims_target_ruin_risk < 0:
            raise ValueError(f"n_sims_target_ruin_risk must be >= 0, got {self.n_sims_target_ruin_risk}")
        if self.n_sims_target_car is not None and self.n_sims_target_car < 0:
            raise ValueError(f"n_sims_target_car must be >= 0, got {self.n_sims_target_car}")
        if self.rank_error is not None and not (0 < self.rank_error < 1):
            raise ValueError(f"rank_error must be in (0,1), got {self.rank_error}")
        if self.cagr_horizon_bars is not None and self.cagr_horizon_bars <= 0:
            raise ValueError(f"cagr_horizon_bars must be positive, got {self.cagr_horizon_bars}")
        if self.cagr_horizon_years is not None and self.cagr_horizon_years <= 0:
            raise ValueError(f"cagr_horizon_years must be positive, got {self.cagr_horizon_years}")
        if not math.isnan(self.cagr) and self.cagr_horizon_years is None:
            raise ValueError(
                "cagr is finite but cagr_horizon_years is None: a computed CAGR must always carry "
                "the horizon it was annualized over, so a reader can audit the annualization."
            )


@dataclass
class EmpiricalDistributionResult:
    """Results from empirical distribution creation using K-means clustering."""

    # Core clustering results
    centers: np.ndarray  # Cluster centers (representative values)
    probabilities: np.ndarray  # Empirical probabilities P_i for each cluster
    labels: np.ndarray  # Cluster assignments for each data point
    n_clusters_used: int  # Actual number of clusters used

    # Additional metadata
    n_data_points: int
    random_state: int

    def __post_init__(self):
        """Validate result fields after initialization."""
        # Validate array shapes
        if len(self.centers) != len(self.probabilities):
            raise ValueError("Centers and probabilities must have same length")
        if len(self.centers) != self.n_clusters_used:
            raise ValueError("Number of centers must match n_clusters_used")

        # Validate probabilities sum to 1
        prob_sum = np.sum(self.probabilities)
        if not np.isclose(prob_sum, 1.0, rtol=1e-10):
            raise ValueError(f"Probabilities must sum to 1.0, got {prob_sum}")

        # Validate all probabilities are positive
        if np.any(self.probabilities <= 0):
            raise ValueError("All probabilities must be positive")


@dataclass(frozen=True)
class OptimalFPerformanceSummary:
    """Key performance metrics of an optimal-f result."""

    optimal_ghpr: float
    total_return: float
    constraint_value: float
    utilization_ratio: float
    ruin_risk: float


@dataclass
class OptimalFResult:
    """Results from optimal f position sizing optimization."""

    # Core optimization results
    optimal_f_vector: np.ndarray  # Optimal position sizes for each system
    optimal_ghpr: float  # GHPR at optimal f
    success: bool  # Whether optimization succeeded

    # System information
    n_systems: int
    n_scenarios_total: int

    # Performance metrics
    constraint_satisfied: bool
    constraint_value: float
    constraint_threshold: float
    constraint_type: str  # 'MaxDD' or 'CAR(xx%)'

    # Risk metrics
    ruin_risk: Optional[float]  # None if not using CAR
    total_return: float
    f_sum: float  # Sum of all f values

    # Technical details
    empirical_distributions: List[EmpiricalDistributionResult]
    largest_log_loss_vector: np.ndarray
    aggregate_equity_curve: np.ndarray
    optimization_method: str

    # Error handling
    error: Optional[str] = None  # Error message if success=False

    def __post_init__(self):
        """Validate result fields after initialization."""
        # Validate f_vector
        if len(self.optimal_f_vector) != self.n_systems:
            raise ValueError("optimal_f_vector length must match n_systems")

        # Validate f values are non-negative
        if np.any(self.optimal_f_vector < 0):
            raise ValueError("All f values must be non-negative")

        # Validate empirical distributions count
        if len(self.empirical_distributions) != self.n_systems:
            raise ValueError("empirical_distributions length must match n_systems")

        # Validate constraint values
        if self.constraint_value < 0:
            raise ValueError("Constraint value must be non-negative")
        if self.constraint_threshold < 0:
            raise ValueError("Constraint threshold must be non-negative")

        # Validate ruin risk if present
        if self.ruin_risk is not None and not (0 <= self.ruin_risk <= 1):
            raise ValueError(f"Ruin risk must be [0,1], got {self.ruin_risk}")

    @property
    def is_valid(self) -> bool:
        """Check if the optimization result is valid for trading."""
        # Extract numpy comparison to avoid type issues
        all_f_positive = np.all(self.optimal_f_vector >= 0)

        return (
            self.success
            and self.constraint_satisfied
            and bool(all_f_positive)
            and self.f_sum <= 1.0
            and self.error is None
        )

    @property
    def utilization_ratio(self) -> float:
        """Capital utilization ratio (sum of f values)."""
        return self.f_sum

    @property
    def performance_summary(self) -> OptimalFPerformanceSummary:
        """Summary of key performance metrics."""
        return OptimalFPerformanceSummary(
            optimal_ghpr=self.optimal_ghpr,
            total_return=self.total_return,
            constraint_value=self.constraint_value,
            utilization_ratio=self.utilization_ratio,
            ruin_risk=self.ruin_risk or np.nan,
        )


@dataclass
class ScenarioCombination:
    """Single scenario combination for portfolio optimization."""

    scenario_values: np.ndarray  # Return values for each system
    joint_probability: float  # Product of empirical probabilities
    system_indices: List[int]  # Scenario indices per system

    def __post_init__(self):
        """Validate scenario combination."""
        if len(self.scenario_values) != len(self.system_indices):
            raise ValueError("scenario_values and system_indices must have same length")
        if not (0 < self.joint_probability <= 1):
            raise ValueError(f"Joint probability must be (0,1], got {self.joint_probability}")
