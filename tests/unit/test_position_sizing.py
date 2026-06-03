"""
Unit Tests for Position Sizing Module

Contains validation implementations moved from the main module for testing.
"""

from typing import Optional

import numpy as np
import pytest
from scipy.stats import norm

from src.core.result_types.position_sizing_results import VinceDrawdownRiskResult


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
    # computed WITHIN each path, never across path boundaries.
    path_max_dds = []
    final_equities = []
    ruin_count = 0
    worst_peaks = np.array([])
    worst_drawdowns = np.array([])
    worst_path_max_dd = -np.inf
    for _ in range(n_sims):
        perm = np.random.permutation(log_returns_array)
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

    # 3) Aggregate per-path drawdowns across paths
    path_max_dds = np.asarray(path_max_dds)
    max_dd = float(path_max_dds.max())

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
        confidence_level=confidence,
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
        assert vectorized_result.confidence_level == sequential_result.confidence_level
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
            assert batch_result.confidence_level == seq_result.confidence_level
            assert batch_result.initial_capital == seq_result.initial_capital

    def test_vince_drawdown_per_path_max_dd_analytical(self):
        """Per-path max drawdown must not bleed peaks across permutation paths.

        Fixture with analytical ground truth: a two-trade array whose every
        permutation yields the SAME per-path max drawdown of 0.5, so the correct
        answer is deterministic regardless of the Monte Carlo seed.

          [up, down]: equity [C, 1.5C, 0.75C] -> running max [C, 1.5C, 1.5C]
                      dd = [0, 0, 0.5]                 -> path max dd = 0.5
          [down, up]: equity [C, 0.5C, 0.75C] -> running max [C, C, C]
                      dd = [0, 0.5, 0.25]              -> path max dd = 0.5

        The buggy implementation concatenates all paths and runs a single cummax,
        so the 1.5C peak of one path bleeds into the next path's trough
        (0.5C) -> dd = (1.5C - 0.5C) / 1.5C = 0.667 > 0.5. This test fails on the
        concatenated impl and passes once drawdown is computed per path.
        """
        from src.core.position_sizing import vince_drawdown_risk

        arr = np.array([np.log(1.5), np.log(0.5)])

        result = vince_drawdown_risk([arr], confidence=0.95, random_state=42)[0]

        assert result.max_dd == pytest.approx(0.5, abs=1e-9)
        assert result.car == pytest.approx(0.5, abs=1e-9)

    @pytest.mark.skipif(not _gpu_available(), reason="GPU/cupy not available")
    def test_gpu_uses_permutation_not_bootstrap(self):
        """GPU must permute trades (without replacement), not resample with
        replacement.

        Fixture ``[log(1.5), log(0.5)]``: the only true permutations are
        [up, down] and [down, up], both with per-path max drawdown 0.5. If the GPU
        samples WITH replacement it can draw [down, down] = [0.5, 0.5] ->
        equity [C, 0.5C, 0.25C] -> max drawdown 0.75, which no permutation can
        produce. Asserting 0.5 catches the bootstrap bug.
        """
        from src.core.position_sizing import _convert_to_batch_structure, _gpu_matrix_optimized

        arr = np.array([np.log(1.5), np.log(0.5)])

        gpu = _gpu_matrix_optimized(
            _convert_to_batch_structure([arr]),
            confidence=0.95,
            error=0.01,
            periods_per_year=365,
            initial_capital=10000.0,
            is_log_returns=True,
            ruin_threshold=0.5,
            random_state=42,
            gpu_batch_size=1000,
            gpu_memory_gb=8.0,
        )[0]

        assert gpu.max_dd == pytest.approx(0.5, abs=1e-9)
        assert gpu.car == pytest.approx(0.5, abs=1e-9)

    @pytest.mark.skipif(not _gpu_available(), reason="GPU/cupy not available")
    def test_cpu_gpu_drawdown_parity(self):
        """CPU and GPU paths must agree on max_dd/car for a shared fixture.

        With the initial-capital prepend and permutation (not bootstrap) on both
        engines, the analytical two-trade fixture yields max drawdown 0.5 on every
        permutation, so both engines must report exactly 0.5.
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
            confidence=0.95,
            error=0.01,
            periods_per_year=365,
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
            confidence=0.95,
            error=0.01,
            periods_per_year=365,
            initial_capital=10000.0,
            is_log_returns=True,
            ruin_threshold=0.5,
            random_state=42,
            gpu_batch_size=1000,
            gpu_memory_gb=8.0,
        )[0]

        assert result.max_dd == pytest.approx(0.5, abs=1e-9)
        assert result.car == pytest.approx(0.5, abs=1e-9)
