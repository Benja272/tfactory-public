"""
Configuration classes for validation layers.

This module provides dataclass configurations for each validation layer,
extracted from the original WalkForwardConfig and PositionSizingConfig.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from ....preprocessing import MetricType


class WindowType(Enum):
    """Window type for walk-forward testing"""

    FIXED = "fixed"  # Sliding window with fixed size
    INCREMENTAL = "incremental"  # Expanding window


@dataclass
class OptimizationLayerConfig:
    """Configuration for Layer 1: In-sample optimization."""

    # Optimization configuration
    metric: MetricType = MetricType.SHARPE_RATIO
    commission_type: str = "percentage"

    # Caching
    enable_cache: bool = True


@dataclass
class PermutationLayerConfig:
    """Configuration for Layer 2: In-sample permutation test."""

    # Permutation configuration
    n_permutations: int = 1000
    preserve_trend: bool = False

    # Statistical testing
    metric: MetricType = MetricType.SHARPE_RATIO
    alpha: float = 0.05

    # Caching
    enable_cache: bool = True


@dataclass
class WalkForwardLayerConfig:
    """Configuration for Layer 3: Walk-forward testing."""

    # Window configuration
    train_size: int = 150
    step_size: int = 80
    window_type: WindowType = WindowType.INCREMENTAL
    min_oos_size: int = 60

    # Backtesting configuration
    dynamic_stepping: bool = True
    commission_type: str = "percentage"

    # Statistical testing
    metric: MetricType = MetricType.ROMAD
    alpha: float = 0.05

    # Indicator warm-up configuration
    warmup_bars: int = 250  # Pre-OOS bars to feed strategy for indicator warm-up (clamped to oos_start)

    # Minimum trades filter: OOS periods with fewer trades are marked not validatable
    min_trades_per_oos_period: int = 1

    # Optional per-run direction overrides (None = use strategy.ALLOW_LONG / ALLOW_SHORT)
    allow_long: Optional[bool] = None
    allow_short: Optional[bool] = None

    # Data splitting configuration for temporal separation
    oos_start_ratio: float = 0.10  # Walk-forward starts at 10% point for Layers 3-5
    minimum_oos_periods: int = 5  # Ensure minimum number of OOS periods for validation

    # Caching
    enable_cache: bool = True


@dataclass
class WFPermutationLayerConfig:
    """Configuration for Layer 4: Walk-forward permutation test."""

    # Permutation configuration
    n_permutations: int = 1000
    preserve_trend: bool = False

    # Statistical testing
    metric: MetricType = MetricType.ROMAD
    alpha: float = 0.05

    # Caching
    enable_cache: bool = True


@dataclass
class PositionSizingLayerConfig:
    """Configuration for Layer 5: Position sizing validation."""

    # LSM optimization parameters
    min_trades_for_sizing: int = 30
    n_clusters: int = 10
    max_dd_threshold: float = 0.15
    f_bounds: Tuple[float, float] = (0.01, 1.0)

    # Risk management
    use_car: bool = True
    car_confidence: float = 0.95
    ruin_threshold: float = 0.5

    # Performance metric
    metric: MetricType = MetricType.ROMAD

    # Optimization method
    optimization_method: str = "genetic"

    # Caching
    enable_cache: bool = True


@dataclass
class MonkeyTestLayerConfig:
    """Configuration for optional Monkey test layer."""

    # Monkey test configuration
    n_monkey_strategies: int = 1000
    metric: MetricType = MetricType.ROMAD
    alpha: float = 0.05

    # Advanced sampling configuration
    sampling_method: str = "quasi_monte_carlo"
    advanced_sampling: bool = True

    # Caching
    enable_cache: bool = True
