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
    _gpu_simulate_equity_curves,
    vince_drawdown_risk,
)
from src.core.result_types.position_sizing_results import VinceDrawdownRiskResult
from src.simulation.gpu_backend import cp, gpu_device_available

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


class TestGpuResamplesOwnTrades:
    """Each strategy in a padded GPU batch must resample ONLY its own trades.

    Indices drawn from the batch-wide ``max_trades`` reach the zero padding of
    shorter strategies, which then enter their paths as fake flat trades and
    bias max_dd/car/ruin_risk. Deterministic check on the simulated equity:
    every step over the valid columns 1..valid_count is ``exp(own trade)``, and
    the padding columns beyond valid_count stay flat (no effect on the running
    max or the drawdowns).
    """

    def test_short_strategy_never_samples_padding(self):
        pytest.importorskip("cupy")
        if not gpu_device_available():
            pytest.skip("cupy installed but no usable CUDA device")

        rng = np.random.default_rng(13)
        # Non-zero, distinct trades, so a padded 0.0 step can never pass as one of them.
        short = np.array([np.log(1.2), np.log(0.8)])
        mid = np.array([np.log(1.1), np.log(0.9), np.log(1.3), np.log(0.7), np.log(1.05)])
        long = np.log(1.0 + rng.choice([-1.0, 1.0], size=20) * rng.uniform(0.01, 0.2, size=20))
        arrays = [short, mid, long]
        batch = _convert_to_batch_structure(arrays)

        cp.random.seed(21)
        equity = cp.asnumpy(
            _gpu_simulate_equity_curves(
                cp.asarray(batch.returns_matrix), cp.asarray(batch.valid_counts), 2000, INITIAL_CAPITAL, True
            )
        )

        for s, arr in enumerate(arrays):
            n_valid = len(arr)
            steps = np.diff(np.log(equity[s, :, : n_valid + 1]), axis=1)
            distance_to_own_trade = np.min(np.abs(steps[..., None] - arr[None, None, :]), axis=-1)
            assert distance_to_own_trade.max() < 1e-9, f"strategy {s} resampled values outside its own trades"
            # Padding columns beyond valid_count are flat: equity frozen at the last valid trade.
            padding = equity[s, :, n_valid + 1 :]
            np.testing.assert_array_equal(padding, np.broadcast_to(equity[s, :, n_valid : n_valid + 1], padding.shape))
