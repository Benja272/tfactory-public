"""
Configuration classes for validation layers.

This module provides dataclass configurations for each validation layer,
extracted from the original WalkForwardConfig and PositionSizingConfig.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from src.core.validation.results.monkey_test_results import PlacementAlgorithm
from src.preprocessing import MetricType
from src.simulation.permutation_scheme import PermutationScheme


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

    # Opt-in Besag-Clifford sequential stopping (panel Layer 2 only, GP4)
    sequential_stop_h: Optional[int] = None
    """None (default): all `n_permutations` replicates run and p = (g+1)/(R+1).
    An int h >= 1: replicates run in seed order and stop at the first L with h
    valid exceedances, reporting p = h / n_valid(L), where n_valid(L) counts the
    valid replicates among the first L (invalid ones still count in n_attempted
    but leave the denominator); every attempted replicate still re-searches
    the FULL grid. Refused on the single-asset path."""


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

    # OOS bar-level return caching (used by block-bootstrap and regime breakdown)
    cache_oos_bar_returns: bool = True

    # Bootstrap test configuration
    enable_bootstrap_test: bool = True
    """Run a block-bootstrap consistency test on the pooled OOS bar returns."""
    n_bootstrap: int = 5000
    """Number of bootstrap resamples for the block-bootstrap test."""
    bootstrap_seed: Optional[int] = None
    """Random seed for reproducibility; None = non-deterministic."""
    bootstrap_ci_method: str = "percentile"
    """CI construction method: 'percentile', 'bca', or 'basic'."""

    # Regime breakdown
    enable_regime_breakdown: bool = False
    """Compute per-regime OOS performance breakdown using the HMM detector."""

    # Look-ahead causality guard
    enable_causality_check: bool = True
    """Run a 1-bar lookahead guardrail (re-run with a 1-bar-shifted signal and
    compare) to detect strategies that peek at future data."""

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
    """DISPLAY metric for the per-window descriptive panel only.

    Layer 4's verdict is computed on `POOLED_STATISTIC` (TOTAL_RETURN), never
    on this. It selects what the report's per-window observed-vs-null panel is
    drawn in, which is why it is still validated against the lower-is-better
    and irreproducible-metric guards: a panel drawn in an inverted or
    unreproducible criterion misleads a reader exactly as a test would.
    """
    alpha: float = 0.05

    # P4b deleted `aggregation_method`, `pooled_statistic` and
    # `window_weighting`. There is one aggregation now (the pooled OOS stream),
    # its statistic is fixed at TOTAL_RETURN, and log-return additivity means a
    # concatenated stream needs no weighting scheme — each window contributes
    # in proportion to its own bars because its bars are literally in the sum.
    # The FDR-BH branch those switches selected between is gone with them.

    # Caching
    enable_cache: bool = True


@dataclass
class PositionSizingLayerConfig:
    """Configuration for Layer 5: Position sizing validation."""

    # LSM optimization parameters
    min_trades_for_sizing: int = 30
    n_clusters: int = 10
    max_dd_threshold: float = 0.15  # optimal f is feasible when the sized account's CAR (use_car) or MaxDD <= this
    f_bounds: Tuple[float, float] = (0.01, 1.0)

    # Risk management
    use_car: bool = True
    car_confidence: float = 0.95
    ruin_threshold: float = 0.5

    # Performance metric (ROMAD_CAR = CAGR/CAR, preferred for position-sizing layer). SHARPE_RATIO is not
    # meaningful here: Sharpe is invariant to the linear Vince HPR scaling, so its sizing benefit is 0 by
    # construction (docs/KNOWN_ISSUES.md).
    metric: MetricType = MetricType.ROMAD_CAR

    # Optimization method
    optimization_method: str = "genetic"

    # Path-risk diagnostic
    compute_path_risk_diagnostic: bool = True
    """Compute the full path-risk diagnostic (TUW percentiles, CAR distribution) after sizing."""

    # Caching
    enable_cache: bool = True


@dataclass
class PortfolioValidationConfig:
    """Panel-wide configuration threaded through every layer's panel branch
    (design §1: `LayerExecutionContext.universe` + `portfolio_config`).

    `param_grid` is the flat global grid searched by panel L1, every L2
    replicate and every L3 TRAIN slice; PS1 applies (never asset-keyed, no
    per-asset override). Layer 3 re-selects its parameters in each walk-forward
    window from this same grid on the window's TRAIN span only; Layers 4 and 5
    read those per-window selections and never Layer 1. A fixed parameter set
    is a single-value grid. `objective` is the ONE metric used by every
    argmax, because DG17 requires L2's null to search with the same procedure
    as the observed run -- v1 accepts only `TOTAL_RETURN` over `ALL_BARS` and
    raises on anything else (design §3, Open question 3).
    """

    param_grid: Dict[str, List[Any]]
    objective: MetricType = MetricType.TOTAL_RETURN
    scheme: PermutationScheme = PermutationScheme.TIME_ALIGNED_JOINT
    independent_per_asset_justification: Optional[str] = None
    weights: Optional[Dict[str, float]] = None
    per_asset_lookback: Optional[Dict[str, int]] = None
    embargo_bars: int = 0

    def __post_init__(self) -> None:
        if self.objective != MetricType.TOTAL_RETURN:
            raise ValueError(
                "PortfolioValidationConfig.objective must be MetricType.TOTAL_RETURN over "
                f"ALL_BARS in v1 (DG17: L1/L2/L3 must search under the same objective); "
                f"got {self.objective!r}."
            )


@dataclass
class MonkeyTestLayerConfig:
    """Configuration for the optional Monkey test layer.

    The B5-era random-signal knobs (`sampling_method`, `advanced_sampling`,
    `match_activity`) are DELETED, not deprecated: the D4 placement null
    re-places the strategy's own exposure segments, so there is no random-signal
    sampler left to configure and nothing to activity-match — n_trades, the
    duration multiset, the long/short bar mix, time in market and the
    transition-cost count are preserved by construction.
    """

    # Monkey test configuration
    n_monkey_strategies: int = 999
    """Replicates B. 999, not 1000, so the attained level is EXACT.

    A permutation-style p-value is `(b+1)/(B+1)`, so a test at level `alpha`
    can only attain `alpha` exactly when `alpha * (B+1)` is an integer. At the
    default alpha=0.05, B=1000 gives 50.05 — the real level is not 0.05 — which
    is why `src/simulation/calibration/tiers.py` lists 1000 in
    `REJECTED_B_VALUES` and both calibration tiers use 99 and 999. B=999 gives
    exactly 50 at the same order of runtime."""
    metric: MetricType = MetricType.ROMAD
    alpha: float = 0.05

    # Placement null (D4, revised 2026-08-24)
    placement: PlacementAlgorithm = PlacementAlgorithm.SEGMENT_REPLACEMENT
    """Exposure-segment re-placement is the primary null. Circular rotation is
    available as an explicit opt-in variant only — its permutation space has
    just T members, so its Phipson-Smyth gap is not negligible (T45 evidence),
    and it splits any segment that wraps the window boundary."""

    # OOS-only comparison (avoids in-sample contamination)
    use_oos_only: bool = True
    """Restrict the monkey test to OOS bars only, excluding IS data from the comparison."""

    # Caching
    enable_cache: bool = True
