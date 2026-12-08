"""Contract of ``VinceDrawdownRiskResult.peaks`` / ``.drawdowns`` on both engines.

Both fields are the WORST simulated path (the path with the largest per-path max
drawdown) as 1-D series over time, with column 0 the prepended initial capital:
length ``n_trades + 1``. The CPU path (``_vince_drawdown_risk_single``) defines
the convention; the GPU path (``_gpu_strategy_result``) must return the same
shape and semantics. Engines use different RNGs, so the GPU checks compare
shape, the worst-path selection rule and internal consistency, not values.

Analytical fixtures (log space, C = initial capital):

  two-trade [log(1.5), log(0.5)]: the worst reachable path is [down, down]
      equity [C, 0.5C, 0.25C] -> peaks [C, C, C] -> drawdowns [0, 0.5, 0.75]
  five-trade [up, down, up, down, down]: the worst path is five downs
      equity C * 0.5**k -> peaks all C -> drawdowns 1 - 0.5**k, k = 0..5

With ~9.6k paths each worst path is drawn with overwhelming probability
(five-trade: P(miss) = (1 - 0.4**5)**9603 ~ e^-98).
"""

import numpy as np
import pytest

from src.core.position_sizing import (
    _convert_to_batch_structure,
    _gpu_matrix_optimized,
    vince_drawdown_risk,
)
from src.core.result_types.position_sizing_results import VinceDrawdownRiskResult
from src.simulation.gpu_backend import gpu_device_available

INITIAL_CAPITAL = 10000.0
_UP = np.log(1.5)
_DOWN = np.log(0.5)
TWO_TRADE = np.array([_UP, _DOWN])
FIVE_TRADE = np.array([_UP, _DOWN, _UP, _DOWN, _DOWN])
TWO_TRADE_WORST_DD = np.array([0.0, 0.5, 0.75])
FIVE_TRADE_WORST_DD = 1.0 - 0.5 ** np.arange(6)


def _run_gpu(arrays: list, seed: int) -> list:
    return _gpu_matrix_optimized(
        _convert_to_batch_structure(arrays),
        quantile_level=0.95,
        ci_level=0.95,
        error=0.01,
        cagr_horizon_bars=None,
        cagr_horizon_years=None,
        initial_capital=INITIAL_CAPITAL,
        is_log_returns=True,
        ruin_threshold=0.5,
        random_state=seed,
        gpu_batch_size=1000,
        gpu_memory_gb=8.0,
    )


def _assert_worst_path_contract(result: VinceDrawdownRiskResult, n_trades: int) -> None:
    """Shape and internal consistency every engine must satisfy."""
    assert result.peaks.ndim == 1
    assert result.drawdowns.ndim == 1
    assert result.peaks.shape == (n_trades + 1,)
    assert result.drawdowns.shape == (n_trades + 1,)
    # Column 0 is the prepended initial capital: no drawdown yet.
    assert result.peaks[0] == pytest.approx(INITIAL_CAPITAL)
    assert result.drawdowns[0] == 0.0
    # drawdown == (peak - equity) / peak on ONE path: the implied equity must
    # reproduce the peaks as its own running maximum.
    equity = result.peaks * (1.0 - result.drawdowns)
    np.testing.assert_allclose(np.maximum.accumulate(equity), result.peaks, rtol=1e-12)
    # The worst path's max drawdown bounds the reported p99 quantile from above.
    assert result.drawdowns.max() >= result.max_dd


class TestCpuWorstPathContract:
    def test_cpu_returns_worst_path_series(self):
        two, five = vince_drawdown_risk([TWO_TRADE, FIVE_TRADE], confidence=0.95, random_state=3)

        for result, arr, expected_dd in ((two, TWO_TRADE, TWO_TRADE_WORST_DD), (five, FIVE_TRADE, FIVE_TRADE_WORST_DD)):
            _assert_worst_path_contract(result, len(arr))
            np.testing.assert_allclose(result.drawdowns, expected_dd, rtol=1e-12)
            np.testing.assert_allclose(result.peaks, np.full(len(arr) + 1, INITIAL_CAPITAL), rtol=1e-12)
            # Selection rule: the returned path IS the argmax of per-path max drawdown.
            assert result.drawdowns.max() == result.path_max_dds_distribution.max()


class TestGpuWorstPathContract:
    def test_gpu_matches_cpu_worst_path_convention(self):
        pytest.importorskip("cupy")
        if not gpu_device_available():
            pytest.skip("cupy installed but no usable CUDA device")

        arrays = [TWO_TRADE, FIVE_TRADE]
        cpu_results = vince_drawdown_risk(arrays, confidence=0.95, random_state=3)
        gpu_results = _run_gpu(arrays, seed=3)

        for cpu, gpu, arr, expected_dd in zip(
            cpu_results, gpu_results, arrays, (TWO_TRADE_WORST_DD, FIVE_TRADE_WORST_DD)
        ):
            assert gpu.peaks.shape == cpu.peaks.shape
            assert gpu.drawdowns.shape == cpu.drawdowns.shape
            _assert_worst_path_contract(gpu, len(arr))
            # Same worst path as the analytical fixture, hence as the CPU engine.
            np.testing.assert_allclose(gpu.drawdowns, expected_dd, rtol=1e-12)
            np.testing.assert_allclose(gpu.peaks, cpu.peaks, rtol=1e-12)

    def test_gpu_worst_path_on_unequal_trade_counts(self):
        pytest.importorskip("cupy")
        if not gpu_device_available():
            pytest.skip("cupy installed but no usable CUDA device")

        rng = np.random.default_rng(11)
        arrays = [rng.normal(0.001, 0.04, size=n) for n in (4, 13, 30)]

        for result, arr in zip(_run_gpu(arrays, seed=5), arrays):
            _assert_worst_path_contract(result, len(arr))
