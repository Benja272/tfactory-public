"""
Optimization Result Objects

This module defines proper typed result objects to replace dictionary returns
from optimization functions, providing type safety and clear interfaces.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.result_types.backtest_results import BacktestResult
from src.core.result_types.metrics_results import DeflatedSharpeResult, MinBtlResult, ParticipationRatioResult

if TYPE_CHECKING:
    # Deferred to break the cache/validation import cycle: `panel_grid_evaluator.py`
    # imports `.optimization`, which imports THIS module (`optimization_results.py`)
    # for `OptimizationResult`/`OptimizationTimings` -- a runtime import of
    # `PanelParameterGrid` here would close that loop (same pattern as
    # `fingerprint.py`'s `TYPE_CHECKING` use for config class types).
    from src.core.panel_grid_evaluator import PanelParameterGrid


@dataclass
class OptimizationTimings:
    """Timing breakdown for optimization pipeline phases."""

    signal_generation_s: float = 0.0
    backtesting_s: float = 0.0
    trade_extraction_s: float = 0.0
    metrics_calculation_s: float = 0.0
    position_sizing_s: float = 0.0
    total_s: float = 0.0

    @property
    def bottleneck(self) -> str:
        """Return the name of the slowest phase."""
        phases = {
            "signal_generation": self.signal_generation_s,
            "backtesting": self.backtesting_s,
            "trade_extraction": self.trade_extraction_s,
            "metrics_calculation": self.metrics_calculation_s,
            "position_sizing": self.position_sizing_s,
        }
        return max(phases, key=phases.get)

    @property
    def bottleneck_pct(self) -> float:
        """Percentage of total time spent in the bottleneck phase."""
        if self.total_s == 0:
            return 0.0
        phases = [
            self.signal_generation_s,
            self.backtesting_s,
            self.trade_extraction_s,
            self.metrics_calculation_s,
            self.position_sizing_s,
        ]
        return max(phases) / self.total_s * 100

    def summary(self, n_params: int = 0, n_bars: int = 0) -> str:
        """Format timing breakdown as a human-readable string."""
        header = "Optimization timing"
        if n_params or n_bars:
            parts = []
            if n_params:
                parts.append(f"{n_params} params")
            if n_bars:
                parts.append(f"{n_bars} bars")
            header += f" ({', '.join(parts)})"

        lines = [f"{header}:"]
        phases = [
            ("Signal generation", "signal_generation", self.signal_generation_s),
            ("Backtesting", "backtesting", self.backtesting_s),
            ("Trade extraction", "trade_extraction", self.trade_extraction_s),
            ("Metrics/assembly", "metrics_calculation", self.metrics_calculation_s),
            ("Position sizing", "position_sizing", self.position_sizing_s),
        ]
        for label, key, duration in phases:
            pct = (duration / self.total_s * 100) if self.total_s > 0 else 0
            marker = " <- bottleneck" if key == self.bottleneck else ""
            lines.append(f"  {label:20s} {duration:6.2f}s ({pct:4.1f}%){marker}")
        return "\n".join(lines)


@dataclass(frozen=True)
class OptimizationSummary:
    """Summary of an optimization run; only `error` is set when the run failed."""

    best_metric_value: Optional[float] = None
    best_params: Optional[Dict[str, Any]] = None
    n_evaluations: Optional[int] = None
    objective_metric: Optional[str] = None
    optimization_success: Optional[bool] = None
    error: Optional[str] = None


@dataclass
class OptimizationResult:
    """
    Unified result object returned by all optimizers.

    Replaces GridSearchResult to provide a cleaner interface that works
    with any optimization method (grid search, random search, Bayesian, etc.).
    """

    # Core optimization results
    best_params: Dict[str, Any]
    best_metric_value: float
    best_signals: Optional[pd.Series]  # For signal visualization in charts
    best_backtest_result: Optional[BacktestResult]
    best_strategy_returns: Optional[pd.Series]  # Pre-filtered strategy returns

    # Optimization metadata
    optimization_success: bool
    n_evaluations: int  # Number of parameter combinations/evaluations tried
    objective_metric: str
    error: Optional[str] = None

    # Optional detailed results (primarily for grid search)
    all_results: Optional[pd.DataFrame] = None

    # Timing breakdown for bottleneck analysis
    timings: Optional[OptimizationTimings] = None

    # Number of param sets filtered by min_trades_for_metric threshold
    n_filtered_by_min_trades: int = 0

    # P10 (D9/D5): deflation diagnostics for the L1 grid search. REPORTING ONLY --
    # never gated on, never read by is_significant anywhere. None when the best
    # result has too few trades, the correlation matrix is degenerate, or
    # sharpe_variance_factor(sr_hat, skew, kurtosis_raw) <= 0 (deflated_sharpe
    # is skipped silently in that case -- see optimization.py:589).
    deflated_sharpe: Optional[DeflatedSharpeResult] = None
    min_btl: Optional[MinBtlResult] = None
    participation_ratio: Optional[ParticipationRatioResult] = None

    @property
    def is_successful(self) -> bool:
        """Check if the optimization was successful."""
        return self.optimization_success and self.error is None

    @property
    def performance_summary(self) -> OptimizationSummary:
        """Summary of optimization results (only `error` is set when unsuccessful)."""
        if not self.is_successful:
            return OptimizationSummary(error=self.error)

        return OptimizationSummary(
            best_metric_value=self.best_metric_value,
            best_params=self.best_params,
            n_evaluations=self.n_evaluations,
            objective_metric=self.objective_metric,
            optimization_success=self.optimization_success,
        )

    def copy(self):
        """Create a copy of the optimization result."""
        return OptimizationResult(
            best_params=self.best_params.copy(),
            best_metric_value=self.best_metric_value,
            best_signals=self.best_signals.copy() if self.best_signals is not None else None,
            best_backtest_result=self.best_backtest_result,  # Note: not deep copied
            best_strategy_returns=self.best_strategy_returns.copy() if self.best_strategy_returns is not None else None,
            optimization_success=self.optimization_success,
            n_evaluations=self.n_evaluations,
            objective_metric=self.objective_metric,
            error=self.error,
            all_results=self.all_results.copy() if self.all_results is not None else None,
            timings=self.timings,
            n_filtered_by_min_trades=self.n_filtered_by_min_trades,
            deflated_sharpe=self.deflated_sharpe,
            min_btl=self.min_btl,
            participation_ratio=self.participation_ratio,
        )


@dataclass
class OptimizationLayerResult:
    """Result object returned by the optimization validation layer (Layer 1)."""

    best_params: Dict[str, Any]
    best_performance: float
    optimization_success: bool
    n_parameter_combinations: int
    metric_used: str
    optimization_result: OptimizationResult
    detailed_report_path: Optional[str] = None
    best_n_trades: int = 0  # Trade count of best strategy
    adaptive_min_trades: int = 0  # Adaptive threshold used for filtering
    # 9.11: mirrors PermutationFidelityResults.min_trades_filter_applied — True
    # only when `min_trades_for_metric` actually reached the optimizer
    # (`resolve_optimizer_kwargs`). False means the configured optimizer's
    # `optimize()` does not accept the kwarg, so the adaptive threshold above
    # was computed but never enforced.
    min_trades_filter_applied: bool = False
    # "PASS" when the best metric is finite, "NOT_VALIDATABLE" when no parameter
    # set produced a measurable metric (nothing for layers 2-6 to consume). None
    # only on legacy construction paths (tester.py), which resolve through
    # optimization_success instead.
    recommendation: Optional[str] = None


@dataclass
class PanelSelectionDiagnostics:
    """Reporting-only diagnostics for panel Layer 1 (design §3, `VT-P1`).

    All three diagnostics share ONE basis: per-bar, non-annualized, portfolio
    `ALL_BARS` log returns of the SELECTED grid column, over the in-sample
    universe -- `basis` names it explicitly so a reader never has to guess
    the unit. None of the three is a gate; a missing (`None`) diagnostic
    means it was not computable for this run (too few bars, a degenerate
    correlation matrix, or a non-positive Sharpe variance factor), never a
    fabricated placeholder.
    """

    basis: str
    dsr: Optional[DeflatedSharpeResult] = None
    n_eff: Optional[ParticipationRatioResult] = None
    mbl_years: Optional[float] = None
    # B2.11: `dsr` is the Bailey/Lopez de Prado Sharpe-based deflation --
    # meaningful only when the selection criterion IS argmax-Sharpe. Panel
    # L1's actual selection criterion is `config.objective` (v1: always
    # TOTAL_RETURN, design §3), so `dsr` here describes a hypothetical
    # argmax-Sharpe selection, not the one that actually ran. `None` only
    # when the configured objective IS Sharpe (no mismatch to disclose).
    dsr_selection_caveat: Optional[str] = None


@dataclass
class PanelOptimizationLayerResult:
    """Panel Layer 1 result (design §3): DESCRIPTIVE, no verdict field --
    the orchestrator's panel dispatch registers this layer in
    `DESCRIPTIVE_PANEL_LAYERS` rather than routing it through the
    PASS/FAIL/NOT_VALIDATABLE trinary (`VT-P1`, B2.17).
    """

    best_params: Dict[str, Any]
    best_objective: float  # log-space portfolio TOTAL_RETURN of the best admissible grid column
    grid: "PanelParameterGrid"
    n_admissible: int
    n_gated_out: int
    min_trades_threshold: int
    diagnostics: PanelSelectionDiagnostics
    best_trade_count: int
    """Pooled trade count (all assets, in-sample) of the selected column; at least
    `min_trades_threshold` by the DG22 admission gate."""
    best_per_asset_trade_counts: NDArray[np.int64]
    """In-sample trade count of the selected column per asset, shape (N,), in universe
    symbol order; sums to `best_trade_count`."""


# Backward compatibility alias
GridSearchResult = OptimizationResult
