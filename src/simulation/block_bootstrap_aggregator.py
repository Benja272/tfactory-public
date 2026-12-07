"""
Block Bootstrap Aggregator

Provides a reusable utility that block-bootstraps an OOS bar-by-bar log-return
series, preserving autocorrelation via AutocorrelationDetector method selection
and BootstrapEngine resampling.

Usage::

    from src.simulation.block_bootstrap_aggregator import (
        BlockBootstrapAggregator,
        BlockBootstrapAggregateResult,
    )
    agg = BlockBootstrapAggregator(n_resamples=5000, random_state=42)
    result = agg.aggregate(oos_bar_returns)

Bootstrap method selection (method='auto'):
  - AutocorrelationDetector.recommend_method() selects 'simple', 'block',
    'stationary', or 'garch_bootstrap' based on the series' autocorrelation
    and ARCH structure.
  - 'stationary': Politis-Romano with avg_block_length from the single
    Politis-White block-length provider, AutocorrelationDetector.optimal_block_length
    (P3, DG9, registry item 8) — not the flat max(3, 0.1 * n) heuristic this
    replaced.
  - 'block': fixed blocks via BootstrapEngine._block_bootstrap.
  - 'simple': IID resampling (only when autocorrelation is negligible).

Aggregate statistic: np.sum(series) — additive log-return invariant.
Confidence interval: percentile CI from the bootstrap distribution of np.sum.
CPU-only (use_gpu=False): these are modest OOS series, GPU overhead not justified.
Min-sample guard: n < 20 raises ValueError (inherited from BootstrapEngine.resample).
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from src.simulation.autocorr_detection import AutocorrelationDetector
from src.simulation.bootstrap_engine import BootstrapEngine
from src.simulation.confidence_intervals import ConfidenceIntervals


@dataclass
class BlockBootstrapAggregateResult:
    """
    Result of a block-bootstrap test on a pooled or per-window OOS return series.

    Fields marked '(required)' have no default and must be provided by the caller.
    ``confidence_level`` defaults to 0.95 for backward-compatibility when callers
    construct the result without specifying an explicit level.
    """

    aggregate_statistic: float
    """Observed statistic computed on the real (non-resampled) pooled return series.
    For log-return series this is np.sum(series) — the additive log-return invariant."""

    confidence_interval: Tuple[float, float]
    """(lower, upper) bootstrap confidence interval at ``confidence_level``."""

    method_used: str
    """Bootstrap variant actually used: 'simple', 'block', 'stationary', or 'garch_bootstrap'."""

    autocorrelation: float
    """Lag-1 autocorrelation of the pooled return series, used for method selection."""

    n_observations: int
    """Total number of bar-level observations in the input series."""

    confidence_level: float = 0.95
    """Confidence level for the interval (0–1). Default 0.95 = 95 %."""

    null_distribution: List[float] = field(default_factory=list)
    """Bootstrap null distribution of the statistic (one value per resample).
    Populated only when the caller requests the full distribution for diagnostics."""


class BlockBootstrapAggregator:
    """
    Aggregates an OOS bar-by-bar log-return series using block bootstrap.

    The aggregate statistic is np.sum(series) — the additive log-return invariant.
    Bootstrap method is auto-selected via AutocorrelationDetector or can be
    overridden explicitly.

    Parameters
    ----------
    n_resamples : int
        Number of bootstrap resamples (default 5000).
    method : str
        Bootstrap method: 'auto', 'simple', 'block', 'stationary', or
        'garch_bootstrap'. 'auto' delegates to AutocorrelationDetector.
    confidence_level : float
        Confidence level for the percentile CI (default 0.95).
    random_state : Optional[int]
        Random seed for reproducibility. None = non-deterministic.
    """

    def __init__(
        self,
        n_resamples: int = 5000,
        method: str = "auto",
        confidence_level: float = 0.95,
        random_state: Optional[int] = None,
    ):
        self.n_resamples = n_resamples
        self.method = method
        self.confidence_level = confidence_level
        self.random_state = random_state

        # CPU-only: use_gpu=False — OOS series are modest; GPU overhead not justified
        self._engine = BootstrapEngine(
            use_gpu=False,
            confidence_level=confidence_level,
            random_state=random_state,
        )
        self._detector = AutocorrelationDetector()
        self._ci = ConfidenceIntervals()

    def aggregate(self, series: np.ndarray) -> BlockBootstrapAggregateResult:
        """
        Block-bootstrap a 1-D OOS bar-by-bar log-return series.

        Parameters
        ----------
        series : np.ndarray
            1-D array of OOS bar-level log returns (positions * log_returns, net
            of costs, warm-up excluded). Must have at least 20 observations.

        Returns
        -------
        BlockBootstrapAggregateResult
            Typed dataclass — never a dict.

        Raises
        ------
        ValueError
            If ``len(series) < 20`` (guard from BootstrapEngine.resample).
        """
        series = np.asarray(series, dtype=float)

        # Observed aggregate statistic — additive log-return invariant
        observed = float(np.sum(series))

        # Detect autocorrelation (works on n >= 10; BootstrapEngine guards n < 20)
        try:
            acf_results = self._detector.detect_autocorrelation(series)
            autocorrelation = float(acf_results["first_order_acf"])
        except ValueError:
            # Series too short for autocorrelation — BootstrapEngine.resample will
            # raise its own ValueError below with a clear message
            autocorrelation = 0.0

        # Resolve method
        if self.method == "auto":
            try:
                resolved_method = self._detector.recommend_method(series)
            except ValueError:
                resolved_method = "block"
        else:
            resolved_method = self.method

        # Re-seed immediately before resampling so two instances with the same
        # random_state produce identical bootstrap samples regardless of prior
        # operations (ACF detection, method resolution, etc.).
        if self.random_state is not None:
            np.random.seed(self.random_state)

        # Resample — raises ValueError if len(series) < 20
        bootstrap_samples = self._engine.resample(series, self.n_resamples, method=resolved_method)

        # Compute bootstrap distribution of np.sum for each resample
        bootstrap_sums = np.sum(bootstrap_samples, axis=1)

        # Percentile confidence interval
        alpha = 1.0 - self.confidence_level
        lower = float(np.percentile(bootstrap_sums, 100.0 * alpha / 2.0))
        upper = float(np.percentile(bootstrap_sums, 100.0 * (1.0 - alpha / 2.0)))

        return BlockBootstrapAggregateResult(
            aggregate_statistic=observed,
            confidence_interval=(lower, upper),
            method_used=resolved_method,
            autocorrelation=autocorrelation,
            n_observations=len(series),
            confidence_level=self.confidence_level,
        )
