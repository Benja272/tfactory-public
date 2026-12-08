"""
Metrics Result Objects

This module defines proper typed result objects to replace dictionary returns
from metrics functions, providing type safety and clear interfaces.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LSMPerformanceSummary:
    """Key performance metrics of a single-system LSM result."""

    ghpr: float
    total_return: float
    max_drawdown: float
    romad: float
    sharpe_ratio: float
    profit_factor: float


@dataclass(frozen=True)
class PortfolioPerformanceSummary:
    """Key performance metrics of a portfolio LSM result."""

    weighted_ghpr: float
    total_return: float
    max_drawdown: float
    romad: float
    utilization_ratio: float
    ruin_risk: float
    risk_metric_name: str
    risk_metric_value: float


@dataclass
class LSMMetricsResult:
    """Results from comprehensive LSM metrics calculation."""

    # Core LSM metrics
    f_fraction: float
    largest_log_loss: float
    n_trades: int
    hpr_mean: float
    ghpr: float
    twr: float
    egm: float
    max_drawdown: float
    romad: float
    profit_factor: float
    sharpe_ratio: float
    total_return: float

    # Configuration metadata
    use_permutations: bool
    confidence: float

    # Extended metrics (optional — nan when not computable)
    romad_car: float = float("nan")
    """CAGR divided by CAR (Conditional Account Risk at confidence level).
    NaN when CAR is zero or undefined (e.g. no drawdown in simulation)."""

    def __post_init__(self):
        """Validate result fields after initialization."""
        if self.n_trades < 0:
            raise ValueError("Number of trades must be non-negative")
        if not (0 < self.f_fraction <= 1):
            raise ValueError("f_fraction must be between 0 and 1")
        if self.largest_log_loss < 0:
            raise ValueError("largest_log_loss must be non-negative")
        if self.max_drawdown < 0:
            raise ValueError("max_drawdown must be non-negative")
        if not (0 < self.confidence < 1):
            raise ValueError("confidence must be between 0 and 1")

    @property
    def is_profitable(self) -> bool:
        """Check if the strategy is profitable."""
        return self.total_return > 0 and self.ghpr > 1.0

    @property
    def performance_summary(self) -> LSMPerformanceSummary:
        """Summary of key performance metrics."""
        return LSMPerformanceSummary(
            ghpr=self.ghpr,
            total_return=self.total_return,
            max_drawdown=self.max_drawdown,
            romad=self.romad,
            sharpe_ratio=self.sharpe_ratio,
            profit_factor=self.profit_factor,
        )

    def to_dataframe(self) -> pd.DataFrame:
        """Convert LSM metrics to DataFrame for visualization."""
        metrics_data = {
            "Metric": [
                "GHPR",
                "Total Return (%)",
                "Max Drawdown (%)",
                "RoMaD",
                "Sharpe Ratio",
                "Profit Factor",
                "Optimal f",
                "Trades",
            ],
            "Value": [
                self.ghpr,
                self.total_return * 100,
                self.max_drawdown * 100,
                self.romad,
                self.sharpe_ratio,
                self.profit_factor,
                self.f_fraction,
                self.n_trades,
            ],
        }
        return pd.DataFrame(metrics_data)


@dataclass(frozen=True)
class DeflatedSharpeResult:
    """PSR/DSR per Bailey & Lopez de Prado (2014), D9.

    All Sharpe values are NON-ANNUALIZED (per-period mean/std, ddof=1).
    `kurtosis_raw` is RAW (Pearson) kurtosis, normal = 3 -- NEVER pass excess
    kurtosis here (that defect disqualified quantstats / quantstats-lumi /
    vectorbt as PSR/DSR oracles). `sr_variance` is V[SR_hat] in the SAME
    per-period units as `sr_hat`, used to scale `expected_max_sr` (E_N) into
    `sr0`; `dsr` is PSR evaluated at that `sr0` benchmark.
    """

    sr_hat: float
    skew: float
    kurtosis_raw: float
    n_periods: int
    n_trials: int
    sr_variance: float
    expected_max_sr: float
    sr0: float
    dsr: float

    def __post_init__(self):
        if self.n_periods < 2:
            raise ValueError("n_periods must be >= 2")
        if self.n_trials <= 1:
            raise ValueError("n_trials must be > 1")
        if self.sr_variance <= 0:
            raise ValueError("sr_variance must be positive")
        if not (0.0 <= self.dsr <= 1.0):
            raise ValueError(f"dsr must be a probability in [0, 1], got {self.dsr}")


@dataclass(frozen=True)
class MinBtlResult:
    """Minimum Backtest Length (M3), Bailey/Borwein/Lopez de Prado/Zhu Thm 3.1 Eq 3.2.

    `min_btl_years` is the estimate `(E_N / SR_target) ** 2`; `upper_bound_years`
    is the paper's LOOSE bound `2 * ln(N) / SR_target ** 2` (the estimate is
    always <= the bound). Reporting only -- MinBTL is a WARNING, never a gate.
    """

    n_trials: int
    sr_target: float
    expected_max_sr: float
    min_btl_years: float
    upper_bound_years: float

    def __post_init__(self):
        if self.n_trials <= 1:
            raise ValueError("n_trials must be > 1")
        if self.sr_target <= 0:
            raise ValueError("sr_target must be positive")
        if self.min_btl_years > self.upper_bound_years + 1e-9:
            raise ValueError("min_btl_years must not exceed the closed-form upper bound")


@dataclass(frozen=True)
class ParticipationRatioResult:
    """N_eff = participation ratio of a grid correlation matrix (D5), computed in
    the Frobenius form N_eff = (sum lambda) ** 2 / sum(lambda ** 2) = tr(R) ** 2 /
    ||R||_F ** 2 -- no eigendecomposition. This is the PARTICIPATION RATIO, not the
    Roy-Vetterli "effective rank" (a different, Shannon-entropy quantity)."""

    n_eff: float
    n_measured: int
    avg_pairwise_correlation: float

    def __post_init__(self):
        if self.n_measured < 1:
            raise ValueError("n_measured must be >= 1")
        if not (0.0 < self.n_eff <= self.n_measured + 1e-9):
            raise ValueError(f"n_eff={self.n_eff} must be in (0, n_measured={self.n_measured}]")


@dataclass
class PortfolioLSMMetricsResult:
    """Results from portfolio-level LSM metrics calculation."""

    # Core portfolio metrics
    weighted_ghpr: float
    max_drawdown: float
    romad: float
    total_return: float

    # Portfolio composition
    n_scenarios: int
    n_systems: int
    f_vector: np.ndarray
    largest_log_loss_vector: np.ndarray

    # Risk metrics
    vince_rrr: float  # Can be NaN if not using CAR
    ruin_risk: float  # Can be NaN if not using CAR

    # Risk constraint details
    risk_metric_value: float  # Either CAR or MaxDD value
    risk_metric_name: str  # 'car' or 'max_dd'

    # Configuration metadata
    use_permutations: bool
    confidence: float

    def __post_init__(self):
        """Validate result fields after initialization."""
        if self.n_scenarios < 0:
            raise ValueError("Number of scenarios must be non-negative")
        if self.n_systems < 1:
            raise ValueError("Number of systems must be positive")
        if len(self.f_vector) != self.n_systems:
            raise ValueError("f_vector length must match n_systems")
        if len(self.largest_log_loss_vector) != self.n_systems:
            raise ValueError("largest_log_loss_vector length must match n_systems")
        if self.max_drawdown < 0:
            raise ValueError("max_drawdown must be non-negative")
        if not (0 < self.confidence < 1):
            raise ValueError("confidence must be between 0 and 1")
        if self.risk_metric_name not in ["car", "max_dd"]:
            raise ValueError("risk_metric_name must be 'car' or 'max_dd'")

    @property
    def is_profitable(self) -> bool:
        """Check if the portfolio is profitable."""
        return self.total_return > 0 and self.weighted_ghpr > 1.0

    @property
    def utilization_ratio(self) -> float:
        """Capital utilization ratio (sum of f values)."""
        return float(np.sum(self.f_vector))

    @property
    def performance_summary(self) -> PortfolioPerformanceSummary:
        """Summary of key performance metrics."""
        return PortfolioPerformanceSummary(
            weighted_ghpr=self.weighted_ghpr,
            total_return=self.total_return,
            max_drawdown=self.max_drawdown,
            romad=self.romad,
            utilization_ratio=self.utilization_ratio,
            ruin_risk=self.ruin_risk,
            risk_metric_name=self.risk_metric_name,
            risk_metric_value=self.risk_metric_value,
        )
