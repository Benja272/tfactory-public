"""
Unit Tests for Position Sizing Module

Contains validation implementations moved from the main module for testing.
"""

import os
from typing import Optional

import numpy as np
import pytest
from scipy.stats import norm

from src.core.result_types.position_sizing_results import VinceDrawdownRiskResult
from src.core.result_types.tester_results import PathRiskDiagnostic, PositionSizingResults


def _gpu_available() -> bool:
    """True only when cupy is importable AND a CUDA device is present."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _vince_drawdown_risk_sequential(
    log_returns_array: np.ndarray,
    confidence: float = 0.95,
    error: float = 0.01,
    periods_per_year: int = 365,
    initial_capital: float = 10000.0,
    is_log_returns: bool = True,
    ruin_threshold: float = 0.5,
    random_state: Optional[int] = None,
) -> VinceDrawdownRiskResult:
    """
    Original sequential implementation moved from main module for validation.

    Unified Vince drawdown engine with ruin risk.

    Given a P/L series, this function:
      1) Estimates required Monte Carlo runs for ±error at confidence.
      2) Generates permuted equity curves and tracks each sim's min equity.
      3) Computes drawdown metrics on the stacked series.
      4) Calculates ruin risk: fraction of simulations below threshold.

    Args:
        log_returns_array: np.ndarray of per-period log returns.
        confidence: quantile for CAR (same as percentile constraint).
        error: ±error margin for CAR estimate.
        periods_per_year: bars per year (e.g., 365).
        initial_capital: starting equity per simulation.
        is_log_returns: if True, treat as log returns (use exp); else as simple returns (use 1+r).
        ruin_threshold: fraction of initial equity defining ruin (e.g., 0.5).

    Returns:
        VinceDrawdownRiskResult with comprehensive drawdown analysis
    """
    # 1) Determine number of simulations
    z = norm.ppf(1 - (1 - confidence) / 2)
    p = 0.5
    n_sims = int((z / error) ** 2 * p * (1 - p))
    print(f"Number of simulations needed: {n_sims}")

    # 2) Generate equity curves and record minima
    if random_state is not None:
        np.random.seed(random_state)

    # Per-path drawdown reference (matches the production impl): drawdown is
    # computed WITHIN each path, never across path boundaries. P6/DG12: sample
    # each path's trade sequence WITH replacement (Vince eq. 5.04/5.05), not a
    # permutation of the fixed multiset — a repeated losing trade must be
    # reachable within a single path.
    n_trades = len(log_returns_array)
    path_max_dds = []
    final_equities = []
    ruin_count = 0
    worst_peaks = np.array([])
    worst_drawdowns = np.array([])
    worst_path_max_dd = -np.inf
    for _ in range(n_sims):
        perm = np.random.choice(log_returns_array, size=n_trades, replace=True)
        if is_log_returns:
            eq = initial_capital * np.cumprod(np.exp(perm))
        else:
            eq = initial_capital * np.cumprod(1 + perm)

        # Include starting capital for proper drawdown calculation
        eq_with_start = np.concatenate([[initial_capital], eq])
        running_max = np.maximum.accumulate(eq_with_start)
        dd = np.where(running_max > 0, (running_max - eq_with_start) / running_max, 0.0)
        path_max_dd = float(dd.max())

        path_max_dds.append(path_max_dd)
        final_equities.append(eq_with_start[-1])
        if path_max_dd > worst_path_max_dd:
            worst_path_max_dd = path_max_dd
            worst_peaks = running_max
            worst_drawdowns = dd
        if np.min(eq) < initial_capital * ruin_threshold:
            ruin_count += 1

    # 3) Aggregate per-path drawdowns across paths. R#4b: max_dd is the p99
    # quantile of the distribution, never the raw (non-convergent) maximum.
    path_max_dds = np.asarray(path_max_dds)
    max_dd = float(np.quantile(path_max_dds, 0.99))

    # 4) CAR quantile over the per-path max drawdown distribution
    car = float(np.quantile(path_max_dds, confidence))

    # 5) Representative (worst) path peaks/drawdowns
    peaks = worst_peaks
    dd = worst_drawdowns

    # 6) CAGR — one period per simulated path, mean final equity
    num_periods = n_sims
    years = num_periods / periods_per_year
    start_val, end_val = initial_capital, float(np.mean(final_equities))
    cagr = (end_val / start_val) ** (1 / years) - 1

    # 7) RRR
    rrr = float(cagr / car) if car > 0 else np.nan

    # 8) Ruin risk
    ruin_risk = ruin_count / n_sims

    return VinceDrawdownRiskResult(
        peaks=peaks,
        drawdowns=dd,
        max_dd=max_dd,
        car=car,
        rrr=rrr,
        ruin_risk=ruin_risk,
        quantile_level=confidence,
        ci_level=confidence,
        n_simulations=n_sims,
        initial_capital=initial_capital,
        ruin_threshold=ruin_threshold,
        returns_mode=is_log_returns,
    )


class TestPositionSizingVectorization:
    """Test vectorized implementations against sequential versions."""

    def test_vince_drawdown_risk_single_array(self):
        """Test single array case maintains compatibility."""
        # Generate test data
        np.random.seed(42)
        trade_returns = np.random.normal(0.001, 0.02, 100)

        # Test original implementation
        sequential_result = _vince_drawdown_risk_sequential(trade_returns, confidence=0.95, random_state=42)

        # Import the new vectorized implementation
        from src.core.position_sizing import vince_drawdown_risk

        # Test vectorized implementation with single array and same random state
        vectorized_result = vince_drawdown_risk([trade_returns], confidence=0.95, random_state=42)[0]

        # Validate results are statistically similar (Monte Carlo has inherent variance)
        # Use more realistic tolerance for Monte Carlo simulations
        tolerance = 0.05  # 5% tolerance for Monte Carlo results
        assert (
            abs(sequential_result.max_dd - vectorized_result.max_dd) / max(sequential_result.max_dd, 1e-10) < tolerance
        )
        assert abs(sequential_result.car - vectorized_result.car) / max(sequential_result.car, 1e-10) < tolerance
        assert abs(sequential_result.ruin_risk - vectorized_result.ruin_risk) < 0.01  # 1% tolerance for ruin risk

        # Check that basic structure is maintained
        assert vectorized_result.quantile_level == sequential_result.quantile_level
        assert vectorized_result.ci_level == sequential_result.ci_level
        assert vectorized_result.initial_capital == sequential_result.initial_capital
        assert vectorized_result.returns_mode == sequential_result.returns_mode

    def test_vince_drawdown_risk_batch_accuracy(self):
        """Test batch processing maintains accuracy."""
        # Generate test data
        np.random.seed(42)
        arrays = [
            np.random.normal(0.001, 0.02, 50),
            np.random.normal(0.002, 0.015, 75),
            np.random.normal(-0.001, 0.025, 60),
        ]

        # Test each array individually with sequential implementation
        sequential_results = []
        for i, array in enumerate(arrays):
            result = _vince_drawdown_risk_sequential(array, confidence=0.95, random_state=42 + i)
            sequential_results.append(result)

        # Import the new vectorized implementation
        from src.core.position_sizing import vince_drawdown_risk

        # Test batch processing with same random states
        batch_results = vince_drawdown_risk(arrays, confidence=0.95, random_state=42)

        # Validate each result matches within statistical tolerance
        assert len(batch_results) == len(sequential_results)

        tolerance = 0.1  # 10% tolerance for Monte Carlo batch processing
        for i, (seq_result, batch_result) in enumerate(zip(sequential_results, batch_results)):
            # Check relative differences for statistical metrics
            max_dd_diff = abs(seq_result.max_dd - batch_result.max_dd) / max(seq_result.max_dd, 1e-10)
            car_diff = abs(seq_result.car - batch_result.car) / max(seq_result.car, 1e-10)

            assert max_dd_diff < tolerance, f"MaxDD relative difference {max_dd_diff:.3f} > {tolerance} for array {i}"
            assert car_diff < tolerance, f"CAR relative difference {car_diff:.3f} > {tolerance} for array {i}"
            assert abs(seq_result.ruin_risk - batch_result.ruin_risk) < 0.05, f"Ruin risk difference for array {i}"

            # Check structure consistency
            assert batch_result.quantile_level == seq_result.quantile_level
            assert batch_result.ci_level == seq_result.ci_level
            assert batch_result.initial_capital == seq_result.initial_capital

    def test_vince_drawdown_per_path_max_dd_analytical(self):
        """Per-path max drawdown must not bleed peaks across simulated paths, and
        (post-P6/DG12) must reach the drawdown that only a REPEATED draw can
        produce, since paths are now sampled WITH replacement.

        Fixture with analytical ground truth: a two-trade array [+50%, -50%] (log
        space). With replacement, all 2^2=4 equally-likely sequences are:

          [up, up]:     equity [C, 1.5C, 2.25C]  -> dd = [0, 0, 0]      -> path max dd = 0.0
          [up, down]:   equity [C, 1.5C, 0.75C]  -> dd = [0, 0, 0.5]    -> path max dd = 0.5
          [down, up]:   equity [C, 0.5C, 0.75C]  -> dd = [0, 0.5, 0.25] -> path max dd = 0.5
          [down, down]: equity [C, 0.5C, 0.25C]  -> dd = [0, 0.5, 0.75] -> path max dd = 0.75

        [down, down] requires drawing the losing trade twice — impossible under
        permutation-without-replacement, whose ceiling is 0.5 (every ordering of
        this fixed multiset sums to the same terminal equity, since log returns
        are additive). With ~25% of paths landing on 0.75 and n_simulations in the
        thousands (confidence=0.95, error=0.01), the p99 quantile (max_dd) and the
        p95 quantile (car) both land on 0.75 deterministically — no permutation
        can ever produce this value, so this is the RED evidence for DG12's fix.
        """
        from src.core.position_sizing import vince_drawdown_risk

        arr = np.array([np.log(1.5), np.log(0.5)])

        result = vince_drawdown_risk([arr], confidence=0.95, random_state=42)[0]

        assert result.max_dd == pytest.approx(0.75, abs=1e-9)
        assert result.car == pytest.approx(0.75, abs=1e-9)

    @pytest.mark.skipif(not _gpu_available(), reason="GPU/cupy not available")
    def test_gpu_uses_bootstrap_not_permutation(self):
        """GPU must sample WITH replacement (Vince eq. 5.04/5.05, DG12/P6), not
        permute a fixed multiset.

        Fixture ``[log(1.5), log(0.5)]``: without replacement the only two
        orderings both give per-path max drawdown 0.5 (see the CPU analytical
        test's derivation). Only a WITH-replacement draw can reach [down, down]
        -> equity [C, 0.5C, 0.25C] -> max drawdown 0.75. Asserting 0.75 catches a
        regression back to permutation-only sampling.
        """
        from src.core.position_sizing import _convert_to_batch_structure, _gpu_matrix_optimized

        arr = np.array([np.log(1.5), np.log(0.5)])

        gpu = _gpu_matrix_optimized(
            _convert_to_batch_structure([arr]),
            quantile_level=0.95,
            ci_level=0.95,
            error=0.01,
            cagr_horizon_bars=None,
            cagr_horizon_years=None,
            initial_capital=10000.0,
            is_log_returns=True,
            ruin_threshold=0.5,
            random_state=42,
            gpu_batch_size=1000,
            gpu_memory_gb=8.0,
        )[0]

        assert gpu.max_dd == pytest.approx(0.75, abs=1e-9)
        assert gpu.car == pytest.approx(0.75, abs=1e-9)

    @pytest.mark.skipif(not _gpu_available(), reason="GPU/cupy not available")
    def test_cpu_gpu_drawdown_parity(self):
        """CPU and GPU paths must agree on max_dd/car for a shared fixture.

        With the initial-capital prepend and with-replacement sampling (DG12/P6)
        on both engines, the analytical two-trade fixture's p99/p95 quantiles both
        land on the [down, down] outcome (0.75 — see the CPU analytical test's
        derivation), so both engines must report exactly 0.75.
        """
        from src.core.position_sizing import (
            _convert_to_batch_structure,
            _gpu_matrix_optimized,
            vince_drawdown_risk,
        )

        arr = np.array([np.log(1.5), np.log(0.5)])

        cpu = vince_drawdown_risk([arr], confidence=0.95, random_state=42)[0]
        gpu = _gpu_matrix_optimized(
            _convert_to_batch_structure([arr]),
            quantile_level=0.95,
            ci_level=0.95,
            error=0.01,
            cagr_horizon_bars=None,
            cagr_horizon_years=None,
            initial_capital=10000.0,
            is_log_returns=True,
            ruin_threshold=0.5,
            random_state=42,
            gpu_batch_size=1000,
            gpu_memory_gb=8.0,
        )[0]

        assert cpu.max_dd == pytest.approx(gpu.max_dd, abs=1e-9)
        assert cpu.car == pytest.approx(gpu.car, abs=1e-9)

    @pytest.mark.skipif(not _gpu_available(), reason="GPU/cupy not available")
    def test_gpu_first_trade_drawdown_from_initial_capital(self):
        """GPU path must measure drawdown from the initial capital, not from the
        first trade's equity.

        Fixture: a single losing trade ``[log(0.5)]`` (a 50% loss). The only
        drawdown is the drop from the starting capital C to 0.5C, which is 0.5.

          with start: equity [C, 0.5C] -> running max [C, C] -> dd [0, 0.5] -> 0.5
          no start:   equity [0.5C]     -> running max [0.5C] -> dd [0]       -> 0.0

        The buggy GPU impl builds the equity curve without prepending the initial
        capital, so ``running_max`` starts at 0.5C and the first-trade loss is
        invisible -> max_dd = 0.0. This test fails on that impl and passes once the
        GPU curve prepends the initial capital (mirroring the CPU path).
        """
        from src.core.position_sizing import _convert_to_batch_structure, _gpu_matrix_optimized

        arr = np.array([np.log(0.5)])
        batch = _convert_to_batch_structure([arr])

        result = _gpu_matrix_optimized(
            batch,
            quantile_level=0.95,
            ci_level=0.95,
            error=0.01,
            cagr_horizon_bars=None,
            cagr_horizon_years=None,
            initial_capital=10000.0,
            is_log_returns=True,
            ruin_threshold=0.5,
            random_state=42,
            gpu_batch_size=1000,
            gpu_memory_gb=8.0,
        )[0]

        assert result.max_dd == pytest.approx(0.5, abs=1e-9)
        assert result.car == pytest.approx(0.5, abs=1e-9)


# =============================================================================
# B3_PATHRISK: Path-risk diagnostic tests (TDD RED → GREEN phase)
# =============================================================================


class TestPathRiskTUW:
    """Test time-under-water accumulation inside _vince_drawdown_risk_single."""

    def test_tuw_monotone_up_is_zero(self):
        """For a strictly increasing equity sequence all positive log returns,
        every permutation is identical and the equity never dips below the running peak.
        Expected: tuw_p50 = tuw_p95 = tuw_max = 0.0
        """
        from src.core.position_sizing import vince_drawdown_risk

        # All positive returns → equity only grows, no drawdown
        returns = np.full(20, np.log(1.01))  # +1% every trade

        result = vince_drawdown_risk([returns], confidence=0.95, random_state=42)[0]

        assert result.tuw_p50 is not None
        assert result.tuw_p95 is not None
        assert result.tuw_max is not None
        assert result.tuw_p50 == pytest.approx(0.0, abs=1e-9)
        assert result.tuw_p95 == pytest.approx(0.0, abs=1e-9)
        assert result.tuw_max == pytest.approx(0.0, abs=1e-9)

    def test_tuw_monotone_down_equals_n_trades(self):
        """For a series of identical negative log returns, every permutation is
        identical; after bar 0 (the prepended initial capital) equity is always below
        the starting peak. So TUW per path = len(returns).
        Expected: tuw_max == len(returns)
        """
        from src.core.position_sizing import vince_drawdown_risk

        n_trades = 15
        # Same negative return: every permutation is identical
        returns = np.full(n_trades, np.log(0.99))  # -1% every trade

        result = vince_drawdown_risk([returns], confidence=0.95, random_state=42)[0]

        assert result.tuw_max is not None
        # After bar 0 every equity bar is below the running peak → TUW = n_trades for every path
        assert result.tuw_max == pytest.approx(n_trades, abs=1e-9)

    def test_path_max_dds_distribution_shape_and_range(self):
        """path_max_dds_distribution must have shape (n_sims,) and all values in [0,1].
        n_sims is computed as int((z/error)^2 * 0.25).
        """
        from scipy.stats import norm

        from src.core.position_sizing import vince_drawdown_risk

        np.random.seed(42)
        returns = np.random.normal(0.001, 0.02, 50)
        confidence = 0.95
        error = 0.01

        z = norm.ppf(1 - (1 - confidence) / 2)
        expected_n_sims = int((z / error) ** 2 * 0.25)

        result = vince_drawdown_risk([returns], confidence=confidence, error=error, random_state=42)[0]

        assert result.path_max_dds_distribution is not None
        assert result.path_max_dds_distribution.shape == (expected_n_sims,)
        assert float(np.min(result.path_max_dds_distribution)) >= 0.0
        assert float(np.max(result.path_max_dds_distribution)) <= 1.0


class TestPathRiskPercentile:
    """Test the path_risk_percentile computation at the layer boundary."""

    def _make_path_risk_diagnostic(
        self,
        distribution: np.ndarray,
        realized_max_dd: float,
        n_sims: int = 100,
    ) -> PathRiskDiagnostic:
        """Helper: build PathRiskDiagnostic with the same percentile formula used in the layer."""
        path_risk_percentile = float(np.sum(distribution <= realized_max_dd) / n_sims)
        return PathRiskDiagnostic(
            path_risk_percentile=path_risk_percentile,
            realized_max_dd=realized_max_dd,
            car_95=float(np.quantile(distribution, 0.95)),
            tuw_p50=0.0,
            tuw_p95=0.0,
            tuw_max=0.0,
            n_simulations=n_sims,
        )

    def test_path_risk_percentile_at_median(self):
        """When realized_max_dd equals the median of the distribution,
        path_risk_percentile should be approximately 0.5 (within 0.05).
        """
        np.random.seed(0)
        distribution = np.sort(np.random.uniform(0.0, 0.5, 1000))
        realized_max_dd = float(np.median(distribution))

        diagnostic = self._make_path_risk_diagnostic(distribution, realized_max_dd, n_sims=1000)

        assert abs(diagnostic.path_risk_percentile - 0.5) <= 0.05

    def test_path_risk_percentile_at_zero_dd(self):
        """When realized_max_dd is 0.0, percentile should be approx 0.0 for any
        non-trivial distribution (all paths have dd > 0 for random returns).
        """
        np.random.seed(1)
        # Distribution with all values > 0
        distribution = np.abs(np.random.uniform(0.01, 0.5, 500))

        diagnostic = self._make_path_risk_diagnostic(distribution, realized_max_dd=0.0, n_sims=500)

        assert diagnostic.path_risk_percentile == pytest.approx(0.0, abs=1e-9)

    def test_path_risk_percentile_range(self):
        """path_risk_percentile must always be in [0.0, 1.0] for arbitrary realized_max_dd."""
        np.random.seed(2)
        distribution = np.random.uniform(0.0, 0.3, 200)

        for realized_dd in [0.0, 0.1, 0.2, 0.5, 1.0]:
            diagnostic = self._make_path_risk_diagnostic(distribution, realized_dd, n_sims=200)
            assert 0.0 <= diagnostic.path_risk_percentile <= 1.0, (
                f"path_risk_percentile={diagnostic.path_risk_percentile} out of range for realized_dd={realized_dd}"
            )


class TestResultTypeValidation:
    """Test dataclass construction and validation for new fields."""

    def test_vince_result_new_fields_default_to_none(self):
        """VinceDrawdownRiskResult constructed without new optional fields defaults to None."""
        result = VinceDrawdownRiskResult(
            peaks=np.array([10000.0, 10100.0]),
            drawdowns=np.array([0.0, 0.0]),
            max_dd=0.0,
            car=0.1,
            rrr=1.5,
            ruin_risk=0.01,
            quantile_level=0.95,
            ci_level=0.95,
            n_simulations=100,
            initial_capital=10000.0,
            ruin_threshold=0.5,
            returns_mode=True,
        )
        assert result.path_max_dds_distribution is None
        assert result.tuw_p50 is None
        assert result.tuw_p95 is None
        assert result.tuw_max is None

    def test_path_risk_diagnostic_validates_percentile_range(self):
        """PathRiskDiagnostic.__post_init__ raises ValueError when percentile out of [0,1]."""
        with pytest.raises(ValueError, match="path_risk_percentile"):
            PathRiskDiagnostic(
                path_risk_percentile=-0.01,
                realized_max_dd=0.1,
                car_95=0.2,
                tuw_p50=1.0,
                tuw_p95=2.0,
                tuw_max=3.0,
                n_simulations=100,
            )
        with pytest.raises(ValueError, match="path_risk_percentile"):
            PathRiskDiagnostic(
                path_risk_percentile=1.01,
                realized_max_dd=0.1,
                car_95=0.2,
                tuw_p50=1.0,
                tuw_p95=2.0,
                tuw_max=3.0,
                n_simulations=100,
            )

    def test_path_risk_diagnostic_validates_tuw_non_negative(self):
        """PathRiskDiagnostic.__post_init__ raises ValueError when any TUW field is negative."""
        with pytest.raises(ValueError, match="tuw"):
            PathRiskDiagnostic(
                path_risk_percentile=0.5,
                realized_max_dd=0.1,
                car_95=0.2,
                tuw_p50=-1.0,
                tuw_p95=2.0,
                tuw_max=3.0,
                n_simulations=100,
            )
        with pytest.raises(ValueError, match="tuw"):
            PathRiskDiagnostic(
                path_risk_percentile=0.5,
                realized_max_dd=0.1,
                car_95=0.2,
                tuw_p50=1.0,
                tuw_p95=-0.5,
                tuw_max=3.0,
                n_simulations=100,
            )
        with pytest.raises(ValueError, match="tuw"):
            PathRiskDiagnostic(
                path_risk_percentile=0.5,
                realized_max_dd=0.1,
                car_95=0.2,
                tuw_p50=1.0,
                tuw_p95=2.0,
                tuw_max=-1.0,
                n_simulations=100,
            )

    def test_path_risk_diagnostic_carries_the_ci_fields(self):
        """11.17: PathRiskDiagnostic threads P6's exact-order-statistic CI
        fields (car_ci_lower/upper, max_dd_ci_lower/upper) — previously
        discarded, keeping only the point estimates."""
        diagnostic = PathRiskDiagnostic(
            path_risk_percentile=0.5,
            realized_max_dd=0.18,
            car_95=0.22,
            tuw_p50=5.0,
            tuw_p95=12.0,
            tuw_max=20.0,
            n_simulations=500,
            car_ci_lower=0.19,
            car_ci_upper=0.25,
            max_dd_ci_lower=0.15,
            max_dd_ci_upper=0.21,
        )
        assert diagnostic.car_ci_lower == pytest.approx(0.19)
        assert diagnostic.car_ci_upper == pytest.approx(0.25)
        assert diagnostic.max_dd_ci_lower == pytest.approx(0.15)
        assert diagnostic.max_dd_ci_upper == pytest.approx(0.21)

    def test_path_risk_diagnostic_ci_fields_default_to_none(self):
        """Absence must read as absence: a caller that never populated the CI
        fields (e.g. a diagnostic built before P6) gets None, never 0.0."""
        diagnostic = PathRiskDiagnostic(
            path_risk_percentile=0.5,
            realized_max_dd=0.18,
            car_95=0.22,
            tuw_p50=5.0,
            tuw_p95=12.0,
            tuw_max=20.0,
            n_simulations=500,
        )
        assert diagnostic.car_ci_lower is None
        assert diagnostic.car_ci_upper is None
        assert diagnostic.max_dd_ci_lower is None
        assert diagnostic.max_dd_ci_upper is None

    def test_position_sizing_results_diagnostic_is_none_by_default(self):
        """PositionSizingResults.path_risk_diagnostic defaults to None."""
        from src.core.result_types.tester_results import (
            OptimalFStatistics,
            PerformanceStatistics,
            PositionSizingSummary,
            SizingBenefitStatistics,
            WalkForwardResults,
            WalkForwardStatisticalTests,
            WalkForwardSummaryStats,
        )

        # Minimal valid PositionSizingSummary
        summary = PositionSizingSummary(
            total_periods=1,
            periods_with_trades=1,
            periods_with_sizing=0,
            periods_improved_by_sizing=0,
            sizing_success_rate=0.0,
            improvement_rate=0.0,
            unsized_performance=PerformanceStatistics(mean=0.0, std=0.0, min=0.0, max=0.0),
            sized_performance=PerformanceStatistics(mean=0.0, std=0.0, min=0.0, max=0.0),
            sizing_benefits=SizingBenefitStatistics(
                mean=0.0, std=0.0, total_benefit=0.0, best_period=None, worst_period=None
            ),
            optimal_f_statistics=OptimalFStatistics(mean=1.0, min=1.0, max=1.0, final_f=1.0),
        )

        base_wf = WalkForwardResults(
            oos_results=[],
            n_periods=0,
            window_type="incremental",
            summary_stats=WalkForwardSummaryStats(total_periods=1, valid_periods=1, nan_periods=0),
            statistical_tests=WalkForwardStatisticalTests(),
            parameter_stability=[],
            recommendation="",
        )

        ps_results = PositionSizingResults(
            strategy_class="TestStrategy",
            optimizer_id="test_opt",
            window_type="incremental",
            min_trades_for_sizing=30,
            position_sizing_config={},
            base_walk_forward_results=base_wf,
            oos_results=[],
            position_sizing_evolution=[],
            position_sizing_summary=summary,
            total_accumulated_trades=0,
            final_optimal_f=1.0,
            recommendation="FAIL",
            recommendation_reason="No trades",
        )

        assert ps_results.path_risk_diagnostic is None


class TestFindOptimalFObjectiveErrorsPropagate:
    """F7-c batch item c: the objective function's ``except Exception: return
    1e6`` was the last broad swallow inside ``find_optimal_f``. Entry/validity
    checks (the sizing configuration derived from ``car_confidence``, invariant
    across every candidate) now run ONCE before the optimizer loop; a genuine
    error raised from inside a candidate evaluation must propagate, not be
    scored as an indistinguishable-from-ruin 1e6 penalty.
    """

    def test_objective_internal_error_propagates_instead_of_scoring_a_penalty(self, monkeypatch):
        """A single-system matrix always takes the scipy path regardless of
        ``optimization_method`` (n_systems == 1), so ``compute_empirical_ghpr``
        raising on the very first candidate propagates out of ``minimize()`` and
        out of ``find_optimal_f`` itself.
        """
        import src.core.position_sizing as position_sizing_module

        def _boom(*args, **kwargs):
            raise RuntimeError("synthetic failure for RED test")

        monkeypatch.setattr(position_sizing_module, "compute_empirical_ghpr", _boom)

        log_returns_matrix = np.random.default_rng(2026).normal(0.002, 0.01, 30).reshape(-1, 1)

        with pytest.raises(RuntimeError, match="synthetic failure"):
            position_sizing_module.find_optimal_f(log_returns_matrix, optimization_method="scipy", random_state=1)

    def test_a_bad_car_confidence_raises_before_the_optimizer_runs(self):
        """The entry-checks hoist: an inadmissible ``car_confidence`` (rank band
        reaching the sample maximum) is now caught ONCE at the top of
        ``find_optimal_f``, before a single candidate is evaluated -- not
        discovered, then swallowed, thousands of times inside the loop.
        """
        from src.core.position_sizing import find_optimal_f

        log_returns_matrix = np.random.default_rng(2026).normal(0.002, 0.01, 30).reshape(-1, 1)

        with pytest.raises(ValueError):
            find_optimal_f(log_returns_matrix, car_confidence=0.999, use_car=True)


class TestFindOptimalFPrecheckMatchesRuntimePair:
    """F7-c fix (b): the upfront pre-check (position_sizing.py ~:1357) must
    resolve the EXACT (quantile_level, ci_level) pair the loop's
    ``vince_drawdown_risk`` calls resolve at runtime -- ``quantile_level=
    car_confidence``, ``ci_level`` from vince's own ``confidence=0.95``
    default (the loop never passes ``confidence`` or ``ci_level`` explicitly,
    see :1388-1394 and :1473-1479). Resolving (car_confidence, car_confidence)
    instead falsely rejects an admissible car_confidence upfront.
    """

    def test_car_confidence_0_998_does_not_raise_upfront_and_reaches_the_optimizer(self, monkeypatch):
        """Judge A's hand derivation: car_confidence=0.998 resolved as
        (ci=0.998) needs 2,387,025 sims (> MAX_N_SIMULATIONS=1,000,000), but the
        runtime pair (ci=0.95) needs 960,364 (legal). The buggy pre-check raises
        before the optimizer ever runs; the fixed pre-check must not.
        """
        import src.core.position_sizing as position_sizing_module
        from src.core.result_types.position_sizing_results import VinceDrawdownRiskResult

        calls = []

        def _stub_vince_drawdown_risk(log_returns_array, **kwargs):
            calls.append(kwargs)
            return [
                VinceDrawdownRiskResult(
                    peaks=np.array([0.0]),
                    drawdowns=np.array([0.0]),
                    max_dd=0.01,
                    car=1.0,
                    rrr=1.0,
                    ruin_risk=0.0,
                    quantile_level=kwargs.get("quantile_level", 0.998),
                    ci_level=0.95,
                    n_simulations=1,
                    initial_capital=10000.0,
                    ruin_threshold=kwargs.get("ruin_threshold", 0.5),
                    returns_mode=True,
                )
            ]

        # Stubbed so the test stays fast regardless of the pre-check outcome:
        # the loop's real vince_drawdown_risk call would run ~960K paths per
        # objective evaluation, which this test does not need to exercise --
        # only that the pre-check lets execution REACH that call.
        monkeypatch.setattr(position_sizing_module, "vince_drawdown_risk", _stub_vince_drawdown_risk)

        log_returns_matrix = np.random.default_rng(2026).normal(0.002, 0.01, 30).reshape(-1, 1)

        result = position_sizing_module.find_optimal_f(
            log_returns_matrix,
            car_confidence=0.998,
            use_car=True,
            optimization_method="scipy",
            random_state=1,
        )

        assert result is not None
        assert len(calls) > 0, (
            "vince_drawdown_risk was never called -- the optimizer loop did not run, "
            "meaning the pre-check raised (or otherwise blocked execution) for an "
            "admissible car_confidence"
        )


class TestFindOptimalFCellBoundPrecheck:
    """F7-c fix (c): the upfront pre-check must also call ``_check_cell_bound``
    so an over-cell (n_sims * n_trades) configuration raises BEFORE the first
    objective evaluation, matching the promise made by the surrounding comment.
    ``_resolve_n_simulations`` alone cannot catch this: n_sims can sit well
    under MAX_N_SIMULATIONS while n_trades is unusually large.
    """

    def test_over_cell_bound_raises_before_first_objective_call(self, monkeypatch):
        import src.core.position_sizing as position_sizing_module

        def _boom(*args, **kwargs):
            raise AssertionError(
                "compute_empirical_ghpr was called -- the cell-bound pre-check "
                "did not raise before the first objective evaluation"
            )

        monkeypatch.setattr(position_sizing_module, "compute_empirical_ghpr", _boom)

        # n_trades chosen so n_sims (well under MAX_N_SIMULATIONS at the default
        # car_confidence=0.95) still breaches MAX_N_CELLS = MAX_N_SIMULATIONS * 50
        # once multiplied by n_trades -- exactly the gap _check_cell_bound closes.
        n_trades = position_sizing_module.MAX_N_CELLS // 100 + 1
        rng = np.random.default_rng(2026)
        log_returns_matrix = rng.normal(0.002, 0.01, n_trades).reshape(-1, 1)

        with pytest.raises(ValueError, match="MAX_N_CELLS"):
            position_sizing_module.find_optimal_f(log_returns_matrix, use_car=True)


class TestPositionSizingLayerThreadsPathRiskCIFields:
    """11.17: `position_sizing_layer.py` must thread `car_ci_lower/upper` and
    `max_dd_ci_lower/upper` from the vince result into `PathRiskDiagnostic`,
    not discard them and keep only the point estimates."""

    class _DummyStrategy:
        pass

    def _make_context(self):
        import pandas as pd

        from src.core.validation.base.execution_context import LayerExecutionContext
        from src.preprocessing import OHLCData

        dates = pd.date_range("2020-01-01", periods=10, freq="D")
        df = pd.DataFrame(
            {
                "Open": np.full(10, 100.0),
                "High": np.full(10, 101.0),
                "Low": np.full(10, 99.0),
                "Close": np.full(10, 100.0),
                "Volume": np.full(10, 1000),
            },
            index=dates,
        )
        ohlc = OHLCData(df, symbol="TEST", timeframe="1d", is_log_space=False)

        rng = np.random.default_rng(7)
        accumulated_returns = list(rng.normal(0.001, 0.01, 20))

        memory_cache = {
            "_base_walk_forward_complete": True,
            "_optimization_cache": {
                0: {
                    "train_start": 0,
                    "train_end": 5,
                    "oos_start": 5,
                    "oos_end": 10,
                    "best_params": {},
                    "best_metric_value": 1.0,
                }
            },
            "_trade_returns_cache": {},
            "_oos_trade_returns_cache": {0: [0.01, -0.02, 0.015, -0.01, 0.02]},
            "_accumulated_returns": accumulated_returns,
        }

        class _Optimizer:
            def get_id(self):
                return "test-optimizer"

        return LayerExecutionContext(
            data=ohlc,
            strategy_class=self._DummyStrategy,
            optimizer=_Optimizer(),
            memory_cache=memory_cache,
            random_state=42,
            enable_phase_reports=False,
            output_dir=None,
        )

    def _make_vince_result(self, **overrides):
        base = dict(
            peaks=np.array([10000.0, 10100.0]),
            drawdowns=np.array([0.0, 0.0]),
            max_dd=0.20,
            car=0.22,
            rrr=1.1,
            ruin_risk=0.01,
            quantile_level=0.95,
            ci_level=0.95,
            n_simulations=5,
            initial_capital=10000.0,
            ruin_threshold=0.5,
            returns_mode=True,
            path_max_dds_distribution=np.array([0.10, 0.15, 0.20, 0.25, 0.30]),
            tuw_p50=5.0,
            tuw_p95=12.0,
            tuw_max=20.0,
            car_ci_lower=0.19,
            car_ci_upper=0.25,
            max_dd_ci_lower=0.15,
            max_dd_ci_upper=0.21,
        )
        base.update(overrides)
        return VinceDrawdownRiskResult(**base)

    def test_the_layer_threads_the_ci_fields_from_the_vince_result(self, monkeypatch):
        from src.core.validation.base.config_classes import PositionSizingLayerConfig
        from src.core.validation.layers import position_sizing_layer as layer_module
        from src.preprocessing import MetricType

        vince_result = self._make_vince_result()
        monkeypatch.setattr(layer_module, "vince_drawdown_risk", lambda *args, **kwargs: [vince_result])

        context = self._make_context()
        config = PositionSizingLayerConfig(metric=MetricType.TOTAL_RETURN, compute_path_risk_diagnostic=True)

        result = layer_module.PositionSizingLayer()._execute_layer(context, config)

        diagnostic = result.path_risk_diagnostic
        assert diagnostic is not None
        assert diagnostic.car_ci_lower == pytest.approx(vince_result.car_ci_lower)
        assert diagnostic.car_ci_upper == pytest.approx(vince_result.car_ci_upper)
        assert diagnostic.max_dd_ci_lower == pytest.approx(vince_result.max_dd_ci_lower)
        assert diagnostic.max_dd_ci_upper == pytest.approx(vince_result.max_dd_ci_upper)

    def test_the_layer_honestly_threads_none_ci_fields(self, monkeypatch):
        """When the vince result carries no CI (e.g. legacy call), the
        diagnostic must report None too -- never 0.0 or the point estimate."""
        from src.core.validation.base.config_classes import PositionSizingLayerConfig
        from src.core.validation.layers import position_sizing_layer as layer_module
        from src.preprocessing import MetricType

        vince_result = self._make_vince_result(
            car_ci_lower=None, car_ci_upper=None, max_dd_ci_lower=None, max_dd_ci_upper=None
        )
        monkeypatch.setattr(layer_module, "vince_drawdown_risk", lambda *args, **kwargs: [vince_result])

        context = self._make_context()
        config = PositionSizingLayerConfig(metric=MetricType.TOTAL_RETURN, compute_path_risk_diagnostic=True)

        result = layer_module.PositionSizingLayer()._execute_layer(context, config)

        diagnostic = result.path_risk_diagnostic
        assert diagnostic is not None
        assert diagnostic.car_ci_lower is None
        assert diagnostic.car_ci_upper is None
        assert diagnostic.max_dd_ci_lower is None
        assert diagnostic.max_dd_ci_upper is None


class TestGpuDispatchGating:
    """A.9-A.11: the GPU matrix path must gate on gpu_device_available(), never
    on batch size alone. A cupy-installed, device-less host must never attempt
    the GPU path (today it crashes with a CUDA error instead of falling back)."""

    def test_gpu_path_never_attempted_when_no_device_available(self, monkeypatch):
        """With gpu_device_available() False, dispatch for a >1000-combo batch
        selects the CPU path; _gpu_matrix_optimized is never called."""
        import src.core.position_sizing as ps

        monkeypatch.setattr(ps, "gpu_device_available", lambda: False)

        def _fail_if_called(*args, **kwargs):
            raise AssertionError("_gpu_matrix_optimized must not be called when no GPU device is available")

        monkeypatch.setattr(ps, "_gpu_matrix_optimized", _fail_if_called)

        cpu_calls = []
        real_cpu_batch = ps._cpu_batch_processing

        def _spy_cpu_batch(*args, **kwargs):
            cpu_calls.append(True)
            return real_cpu_batch(*args, **kwargs)

        monkeypatch.setattr(ps, "_cpu_batch_processing", _spy_cpu_batch)

        arrays = [np.array([0.01, -0.005, 0.002]) for _ in range(1001)]
        results = ps.vince_drawdown_risk(arrays, confidence=0.95, random_state=42)

        assert len(results) == 1001
        assert len(cpu_calls) == 1

    def test_gpu_matrix_optimized_imports_cp_from_gpu_backend_module_top(self):
        """cp must be imported at module top from gpu_backend, not locally
        inside _gpu_matrix_optimized (so gating callers can rely on a single
        source of truth instead of a per-call try/except ImportError)."""
        import ast
        import inspect

        import src.core.position_sizing as ps

        source = inspect.getsource(ps._gpu_matrix_optimized)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(alias.name == "cupy" for alias in node.names), (
                    "_gpu_matrix_optimized must not import cupy locally; "
                    "cp comes from the module-level gpu_backend import"
                )

    def test_module_level_cp_import_comes_from_gpu_backend(self):
        """position_sizing.py imports cp from src.simulation.gpu_backend at
        module top, the single source of truth for cupy availability."""
        import src.core.position_sizing as ps
        from src.simulation import gpu_backend

        assert ps.cp is gpu_backend.cp

    def test_fresh_interpreter_import_has_no_circular_import_failure(self):
        """A.11: importing src.core.position_sizing in a clean interpreter
        (no prior imports) must not raise ImportError / circular-import
        failures from the new top-level gpu_backend import."""
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-c", "import src.core.position_sizing"],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        )
        assert result.returncode == 0, result.stderr
