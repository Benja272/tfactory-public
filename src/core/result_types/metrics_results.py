"""
Metrics Result Objects

This module defines proper typed result objects to replace dictionary returns
from metrics functions, providing type safety and clear interfaces.
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd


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
    def performance_summary(self) -> Dict[str, float]:
        """Summary of key performance metrics."""
        return {
            "ghpr": self.ghpr,
            "total_return": self.total_return,
            "max_drawdown": self.max_drawdown,
            "romad": self.romad,
            "sharpe_ratio": self.sharpe_ratio,
            "profit_factor": self.profit_factor,
        }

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
    def performance_summary(self) -> Dict[str, float]:
        """Summary of key performance metrics."""
        return {
            "weighted_ghpr": self.weighted_ghpr,
            "total_return": self.total_return,
            "max_drawdown": self.max_drawdown,
            "romad": self.romad,
            "utilization_ratio": self.utilization_ratio,
            "ruin_risk": self.ruin_risk,
            f"{self.risk_metric_name}": self.risk_metric_value,
        }
