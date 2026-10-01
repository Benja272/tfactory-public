"""Slice E (design §7): the xp-generic panel kernel, its GPU gating and CPU/GPU parity.

Ground truth: `specs/gpu-execution-parity/spec.md` (GP1-GP3) and design.md §7.
The CPU oracle for the extracted P&L arithmetic is `_reference_net_returns`
below: a frozen copy of `_matrix_backtest_core`'s arithmetic as it stood before
the extraction (backtest.py, Contract A shift + transition costs), so the
extraction is pinned against the old formula, not against itself.

GPU tests skip (never fail) on a host where `gpu_device_available()` is False.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fixtures.panel_reoptimization import REOPT_GRID, n6_sample, n6_universe, panel_context, reopt_wf_config

from src.core import panel_grid_evaluator, panel_kernel
from src.core.backtest import Backtester
from src.core.panel_grid_evaluator import PanelGridEvaluator, PanelParameterGrid, score_replicate_batch
from src.core.portfolio_return_series import aggregate_cross_sectional
from src.core.validation.base.config_classes import OptimizationLayerConfig, WindowType
from src.core.validation.layers.optimization_layer import OptimizationLayer
from src.core.validation.layers.walk_forward_layer import WalkForwardLayer
from src.core.validation.panel_windows import PanelWindowPlanner
from src.preprocessing import create_ohlc_data
from src.simulation import bootstrap_engine, monte_carlo_engine
from src.simulation.calibration.panel_optimizer_study import PanelMomentumCalibrationStrategy
from src.simulation.gpu_backend import cp, gpu_device_available

REPO_ROOT = Path(__file__).resolve().parents[2]
LAYERS_DIR = REPO_ROOT / "src" / "core" / "validation" / "layers"


def _reference_net_returns(decided_positions: np.ndarray, log_returns: np.ndarray, cost_per_unit: float):
    """`_matrix_backtest_core`'s arithmetic before the kernel extraction."""
    decided = decided_positions.astype(np.float64)
    returns_vector = log_returns.astype(np.float64)
    held = np.vstack([np.zeros((1, decided.shape[1])), decided[:-1, :]])
    returns_matrix = returns_vector.reshape(-1, 1) * held
    prev = np.vstack([np.zeros((1, held.shape[1])), held[:-1, :]])
    cost_matrix = np.abs(held - prev) * cost_per_unit
    return held, cost_matrix, returns_matrix - cost_matrix


def _positions_and_returns(n_bars: int, n_combos: int, seed: int):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_bars, freq="D")
    positions = pd.DataFrame(rng.choice([-1, 0, 1], size=(n_bars, n_combos), p=[0.2, 0.5, 0.3]), index=dates).astype(
        np.int8
    )
    log_returns = pd.Series(rng.normal(0.0003, 0.012, n_bars), index=dates)
    return positions, log_returns


def _engine_constructor_calls(path: Path):
    """Every `MonteCarloEngine(...)` / `BootstrapEngine(...)` call in a layer module."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"MonteCarloEngine", "BootstrapEngine"}
    ]


class TestPreExistingEngineSitesStayOnCpu:
    """E.1 (GP1, ratified design §7 / Contradiction G1): the four pre-existing
    randomness-drawing engine sites (plus panel Layer 2's own permutation
    engine) are pinned to CPU. Forcing the device probe to True must change
    neither their dispatch nor their random stream."""

    EXPECTED_SITES = {
        "walk_forward_layer.py": 2,
        "wf_permutation_layer.py": 2,
        "permutation_layer.py": 2,
    }

    @pytest.mark.parametrize("module_name, expected", sorted(EXPECTED_SITES.items()))
    def test_every_engine_site_passes_a_literal_use_gpu_false(self, module_name, expected):
        calls = _engine_constructor_calls(LAYERS_DIR / module_name)
        assert len(calls) == expected
        for call in calls:
            use_gpu = [keyword.value for keyword in call.keywords if keyword.arg == "use_gpu"]
            assert len(use_gpu) == 1 and isinstance(use_gpu[0], ast.Constant) and use_gpu[0].value is False, (
                f"{module_name}:{call.lineno} must pass the literal use_gpu=False"
            )

    def test_forced_device_probe_leaves_cpu_engines_on_cpu(self, monkeypatch):
        monkeypatch.setattr(monte_carlo_engine, "gpu_device_available", lambda: True)
        monkeypatch.setattr(bootstrap_engine, "gpu_device_available", lambda: True)
        assert monte_carlo_engine.gpu_device_available() is True  # the force is real, the pin is not vacuous

        mc_engine = monte_carlo_engine.MonteCarloEngine(use_gpu=False)
        bs_engine = bootstrap_engine.BootstrapEngine(financial_mode=True, use_gpu=False, random_state=7)
        assert mc_engine.use_gpu is False and mc_engine.gpu_available is False
        assert bs_engine.use_gpu is False and bs_engine.gpu_available is False

    def test_forced_device_probe_leaves_the_permutation_stream_unchanged(self, monkeypatch):
        rng = np.random.default_rng(3)
        closes = 100.0 * np.cumprod(1 + rng.normal(0.0, 0.01, 200))
        frame = pd.DataFrame(
            {"Open": closes, "High": closes * 1.01, "Low": closes * 0.99, "Close": closes},
            index=pd.date_range("2022-01-01", periods=200, freq="D"),
        )
        market = create_ohlc_data(frame, "SYM", "1d", log_space=True)
        baseline = monte_carlo_engine.MonteCarloEngine(use_gpu=False).generate_permutation_batch(
            market, n_permutations=128, seed=11
        )
        monkeypatch.setattr(monte_carlo_engine, "gpu_device_available", lambda: True)
        forced = monte_carlo_engine.MonteCarloEngine(use_gpu=False).generate_permutation_batch(
            market, n_permutations=128, seed=11
        )
        for before, after in zip(baseline, forced):
            pd.testing.assert_frame_equal(before.data, after.data, check_exact=True)


class TestKernelMatchesTheEngine:
    """E.2/E.3: the CPU kernel IS the engine's P&L formula, bit for bit."""

    @pytest.mark.parametrize("n_combos", [1, 7])
    def test_cpu_kernel_is_bit_identical_to_the_pre_extraction_formula(self, n_combos):
        positions, log_returns = _positions_and_returns(300, n_combos, seed=n_combos)
        cost = 0.001 + 0.0007
        held, cost_matrix, net = _reference_net_returns(positions.to_numpy(), log_returns.to_numpy(), cost)

        bars = panel_kernel.net_bar_returns(np, positions.to_numpy(), log_returns.to_numpy(), cost)
        assert np.array_equal(bars.held_positions, held)
        assert np.array_equal(bars.cost_matrix, cost_matrix)
        assert np.array_equal(bars.net_returns, net)
        assert bars.net_returns.dtype == np.float64

    def test_engine_core_matches_the_pre_extraction_formula(self):
        positions, log_returns = _positions_and_returns(250, 5, seed=21)
        backtester = Backtester(commission_type="percentage")
        backtester._matrix_backtest_core(
            positions, log_returns, signals_are_events=False, allow_long=True, allow_short=True
        )
        cost = backtester.cost_per_position_unit()
        held, _, net = _reference_net_returns(positions.to_numpy(), log_returns.to_numpy(), cost)
        assert np.array_equal(backtester.net_bar_returns_matrix(), net)
        assert np.array_equal(backtester._matrix_cache.signals_matrix, held)

    def test_leading_replicate_axis_scores_each_replicate_independently(self):
        stacked_positions, stacked_returns, expected = [], [], []
        for seed in range(3):
            positions, log_returns = _positions_and_returns(120, 4, seed=40 + seed)
            stacked_positions.append(positions.to_numpy())
            stacked_returns.append(log_returns.to_numpy())
            expected.append(_reference_net_returns(positions.to_numpy(), log_returns.to_numpy(), 0.002)[2])
        bars = panel_kernel.net_bar_returns(np, np.stack(stacked_positions), np.stack(stacked_returns), 0.002)
        assert bars.net_returns.shape == (3, 120, 4)
        for replicate, net in enumerate(expected):
            assert np.array_equal(bars.net_returns[replicate], net)

    def test_trade_counts_match_the_engine_accessor(self):
        positions, log_returns = _positions_and_returns(200, 6, seed=5)
        backtester = Backtester(commission_type="percentage")
        backtester._matrix_backtest_core(
            positions, log_returns, signals_are_events=False, allow_long=True, allow_short=True
        )
        bars = panel_kernel.net_bar_returns(np, positions.to_numpy(), log_returns.to_numpy(), 0.0)
        assert np.array_equal(panel_kernel.trade_counts(np, bars.held_positions), backtester.trade_counts())


requires_gpu = pytest.mark.skipif(not gpu_device_available(), reason="no usable CUDA device on this host")
PARITY_RTOL = 1e-12


def _parity_bound(reference: np.ndarray) -> np.ndarray:
    """GP2's per-value tolerance, ``1e-12 * max(1, |x|)``."""
    return PARITY_RTOL * np.maximum(1.0, np.abs(reference))


def _reference_aggregate(per_asset_log_returns, weights) -> np.ndarray:
    """`aggregate_cross_sectional` as it stood before it became xp-generic."""
    accumulator = np.zeros_like(per_asset_log_returns[0], dtype=np.float64)
    for asset_log_returns, weight in zip(per_asset_log_returns, weights):
        accumulator = accumulator + weight * np.expm1(asset_log_returns)
    return np.log1p(accumulator)


def _per_asset_bar_returns(shape, n_assets: int, seed: int):
    rng = np.random.default_rng(seed)
    return [rng.normal(0.0002, 0.015, size=shape) for _ in range(n_assets)]


class TestAggregationAndReducerAreXpGeneric:
    """E.4/E.5: the cross-sectional aggregation and the TOTAL_RETURN reducer take
    ``xp`` and stay bit-identical to their pre-extraction CPU form."""

    @pytest.mark.parametrize("shape", [(90,), (90, 6), (3, 90, 6)])
    def test_cpu_aggregation_is_bit_identical(self, shape):
        per_asset = _per_asset_bar_returns(shape, n_assets=5, seed=len(shape))
        weights = np.full(5, 0.2)
        assert np.array_equal(
            aggregate_cross_sectional(per_asset, weights, xp=np), _reference_aggregate(per_asset, weights)
        )

    @pytest.mark.parametrize("n_combos", [1, 6])
    def test_cpu_reducer_is_the_column_sum(self, n_combos):
        bar_returns = _per_asset_bar_returns((250, n_combos), n_assets=1, seed=n_combos)[0]
        assert np.array_equal(panel_kernel.reduce_total_return(np, bar_returns), np.sum(bar_returns, axis=0))

    def test_reducer_keeps_the_replicate_axis(self):
        stacked = np.stack(_per_asset_bar_returns((250, 4), n_assets=3, seed=9))
        reduced = panel_kernel.reduce_total_return(np, stacked)
        assert reduced.shape == (3, 4)
        for replicate in range(3):
            assert np.array_equal(reduced[replicate], np.sum(stacked[replicate], axis=0))

    @requires_gpu
    def test_gpu_aggregation_matches_cpu(self):
        per_asset = _per_asset_bar_returns((4, 500, 12), n_assets=6, seed=2)
        weights = np.full(6, 1.0 / 6.0)
        cpu = aggregate_cross_sectional(per_asset, weights, xp=np)
        gpu = aggregate_cross_sectional([cp.asarray(asset) for asset in per_asset], weights, xp=cp)
        assert isinstance(gpu, cp.ndarray)
        assert np.all(np.abs(cp.asnumpy(gpu) - cpu) <= _parity_bound(cpu))


class TestAccumulationsAreFloat64:
    """E.6/E.7 (GP3): every accumulation runs in float64, whatever dtype arrives."""

    def test_reducer_accumulates_float32_input_in_float64(self):
        bar_returns = _per_asset_bar_returns((2520, 3), n_assets=1, seed=4)[0].astype(np.float32)
        reduced = panel_kernel.reduce_total_return(np, bar_returns)
        assert reduced.dtype == np.float64
        assert np.array_equal(reduced, np.sum(bar_returns.astype(np.float64), axis=0))

    def test_aggregation_of_float32_input_is_float64(self):
        per_asset = [asset.astype(np.float32) for asset in _per_asset_bar_returns((300, 2), n_assets=3, seed=5)]
        weights = np.full(3, 1.0 / 3.0)
        aggregated = aggregate_cross_sectional(per_asset, weights, xp=np)
        assert aggregated.dtype == np.float64
        assert np.array_equal(
            aggregated, _reference_aggregate([asset.astype(np.float64) for asset in per_asset], weights)
        )

    @requires_gpu
    def test_multi_year_gpu_cumulative_sum_is_float64_exact(self):
        """Ten years of daily bars: the GPU sum agrees with the CPU float64 sum within
        float64 rounding, far inside the gap a float32 accumulation would open."""
        bar_returns = _per_asset_bar_returns((8, 2520, 16), n_assets=1, seed=6)[0]
        cpu = panel_kernel.reduce_total_return(np, bar_returns)
        gpu = cp.asnumpy(panel_kernel.reduce_total_return(cp, cp.asarray(bar_returns.astype(np.float32))))
        cpu_of_float32 = panel_kernel.reduce_total_return(np, bar_returns.astype(np.float32))
        assert gpu.dtype == np.float64
        assert np.all(np.abs(gpu - cpu_of_float32) <= _parity_bound(cpu_of_float32))
        float32_accumulation = np.sum(bar_returns.astype(np.float32), axis=-2, dtype=np.float32)
        assert np.max(np.abs(float32_accumulation - cpu)) > 100 * np.max(_parity_bound(cpu))

    @requires_gpu
    def test_gpu_kernel_output_is_float64_from_int8_positions(self):
        positions, log_returns = _positions_and_returns(2520, 8, seed=12)
        bars = panel_kernel.net_bar_returns(
            cp, cp.asarray(positions.to_numpy().astype(np.int8)), cp.asarray(log_returns.to_numpy()), 0.0017
        )
        _, _, reference = _reference_net_returns(positions.to_numpy(), log_returns.to_numpy(), 0.0017)
        assert bars.net_returns.dtype == cp.float64
        gpu_total = cp.asnumpy(panel_kernel.reduce_total_return(cp, bars.net_returns))
        cpu_total = np.sum(reference, axis=0)
        assert np.all(np.abs(gpu_total - cpu_total) <= _parity_bound(cpu_total))


SELECTION_SOURCES = [
    REPO_ROOT / "src" / "core" / "panel_kernel.py",
    REPO_ROOT / "src" / "core" / "panel_grid_evaluator.py",
    LAYERS_DIR / "permutation_layer.py",
]


def _imports_cupy(path: Path) -> bool:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import) and any(alias.name.split(".")[0] == "cupy" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "cupy":
            return True
    return False


class TestDeviceGating:
    """E.8 (GP1): the batched dispatch reads `gpu_device_available()` -- the only
    sanctioned probe -- and never imports cupy itself."""

    def test_no_device_selects_numpy(self, monkeypatch):
        monkeypatch.setattr(panel_kernel, "gpu_device_available", lambda: False)
        assert panel_kernel.select_array_module() is np

    @requires_gpu
    def test_device_selects_cupy(self):
        assert panel_kernel.select_array_module() is cp

    def test_every_selection_asks_the_probe(self, monkeypatch):
        probes = []
        monkeypatch.setattr(panel_kernel, "gpu_device_available", lambda: probes.append(1) or False)
        panel_kernel.select_array_module()
        panel_kernel.select_array_module()
        assert len(probes) == 2

    @pytest.mark.parametrize("path", SELECTION_SOURCES, ids=lambda path: path.name)
    def test_no_unguarded_cupy_import(self, path):
        assert not _imports_cupy(path)


class TestReplicateChunking:
    """E.9: VRAM chunking, ``bytes_per_replicate = N*T*P*(1 + 3*8)`` and
    ``chunk = floor(0.5 * free_mem / bytes_per_replicate)``."""

    def test_bytes_per_replicate(self):
        assert panel_kernel.bytes_per_replicate(n_assets=26, n_bars=1500, n_combos=100) == 26 * 1500 * 100 * 25

    @pytest.mark.parametrize(
        "n_assets, n_bars, n_combos, free_bytes, expected",
        [(26, 1500, 100, 4 * 2**30, 22), (5, 240, 36, 2**30, 497), (3, 120, 3, 10_000_000, 185)],
    )
    def test_chunk_is_half_the_free_memory_over_one_replicate(self, n_assets, n_bars, n_combos, free_bytes, expected):
        assert panel_kernel.replicate_chunk_size(n_assets, n_bars, n_combos, free_bytes) == expected

    def test_a_replicate_larger_than_half_the_free_memory_is_refused(self):
        with pytest.raises(ValueError, match="half of the free device memory"):
            panel_kernel.replicate_chunk_size(26, 1500, 100, free_bytes=150_000_000)

    @requires_gpu
    def test_free_memory_is_read_from_the_device(self):
        free_bytes = panel_kernel.device_free_bytes(cp)
        assert 0 < free_bytes <= cp.cuda.Device().mem_info[1]

    def test_the_host_has_no_device_memory_to_read(self):
        with pytest.raises(ValueError, match="numpy"):
            panel_kernel.device_free_bytes(np)


class ScoreRecorder:
    """Wraps `score_replicate_batch`: records each call's device and batch size."""

    def __init__(self, score):
        self.score = score
        self.devices = []
        self.batch_sizes = []

    def __call__(self, grid, evaluators, positions, xp):
        self.devices.append(xp)
        self.batch_sizes.append(len(evaluators))
        return self.score(grid, evaluators, positions, xp)


def _momentum_universes(seeds):
    return [n6_universe(n6_sample(seed)) for seed in seeds]


def _evaluator(universe) -> PanelGridEvaluator:
    return PanelGridEvaluator(
        strategy_class=PanelMomentumCalibrationStrategy,
        markets=universe.markets,
        backtester=Backtester(commission_type="percentage"),
    )


def _engine_path_objectives(evaluator: PanelGridEvaluator, positions_per_asset):
    """The pre-Slice-E scoring path: one engine core call per asset, the shared
    aggregation, a column sum, DG22."""
    per_asset, counts = [], 0
    for market, positions in zip(evaluator.markets, positions_per_asset):
        evaluator.backtester._matrix_backtest_core(
            positions, market.compute_log_returns(), signals_are_events=False, allow_long=True, allow_short=True
        )
        per_asset.append(evaluator.backtester.net_bar_returns_matrix())
        counts = counts + evaluator.backtester.trade_counts()
    weights = np.full(len(per_asset), 1.0 / len(per_asset))
    return np.sum(_reference_aggregate(per_asset, weights), axis=0), counts


class TestBatchScoring:
    """E.9/E.12/E.13: one scoring path; the CPU batch of one replicate IS the old
    per-asset engine path; selection layers never touch the dispatch."""

    def test_cpu_batch_of_one_is_bit_identical_to_the_engine_path(self):
        grid = PanelParameterGrid.from_param_grid(PanelMomentumCalibrationStrategy, REOPT_GRID)
        evaluator = _evaluator(_momentum_universes([3])[0])
        positions = evaluator.resolve_grid_positions(grid)
        [evaluation] = score_replicate_batch(grid, [evaluator], [positions], np)
        raw_objectives, counts = _engine_path_objectives(evaluator, positions)
        admissible = counts >= evaluation.min_trades_threshold
        assert np.array_equal(evaluation.trade_counts, counts)
        assert np.array_equal(evaluation.objective_values, np.where(admissible, raw_objectives, -np.inf))

    def test_replicates_with_different_costs_cannot_share_a_batch(self):
        grid = PanelParameterGrid.from_param_grid(PanelMomentumCalibrationStrategy, REOPT_GRID)
        universe_a, universe_b = _momentum_universes([3, 4])
        evaluator_a, evaluator_b = _evaluator(universe_a), _evaluator(universe_b)
        evaluator_b.backtester.slippage = 0.01
        positions = [evaluator_a.resolve_grid_positions(grid), evaluator_b.resolve_grid_positions(grid)]
        with pytest.raises(ValueError, match="cost"):
            score_replicate_batch(grid, [evaluator_a, evaluator_b], positions, np)

    def test_positions_outside_minus_one_zero_one_are_refused(self):
        grid = PanelParameterGrid.from_param_grid(PanelMomentumCalibrationStrategy, REOPT_GRID)
        evaluator = _evaluator(_momentum_universes([3])[0])
        positions = evaluator.resolve_grid_positions(grid)
        positions[0] = positions[0].astype(np.float64) * 0.5
        with pytest.raises(ValueError, match=r"\{-1, 0, 1\}"):
            score_replicate_batch(grid, [evaluator], [positions], np)

    @pytest.mark.parametrize("window_type", [WindowType.INCREMENTAL, WindowType.FIXED])
    def test_layer_1_and_layer_3_selection_never_probe_the_device(self, monkeypatch, window_type):
        """E.12/E.13: with the probe forced True, panel Layer 1 and every Layer 3
        window selection still score on numpy and never even ask the probe."""
        probes = []
        monkeypatch.setattr(panel_kernel, "gpu_device_available", lambda: probes.append(1) or True)
        recorder = ScoreRecorder(panel_grid_evaluator.score_replicate_batch)
        monkeypatch.setattr(panel_grid_evaluator, "score_replicate_batch", recorder)

        universe = _momentum_universes([5])[0]
        n_bars = len(universe.index)
        boundaries = {"total_rows": n_bars, "insample_start": 0, "insample_end": n_bars, "oos_start": n_bars}
        context = panel_context(universe, PanelMomentumCalibrationStrategy, REOPT_GRID, data_boundaries=boundaries)
        OptimizationLayer()._execute_layer(context, OptimizationLayerConfig())

        config = reopt_wf_config(window_type=window_type)
        grid = PanelParameterGrid.from_param_grid(PanelMomentumCalibrationStrategy, REOPT_GRID)
        windows = PanelWindowPlanner.plan(universe, config)
        WalkForwardLayer._select_window_params(PanelMomentumCalibrationStrategy, universe, grid, windows, config, None)

        assert probes == []
        assert recorder.devices and all(device is np for device in recorder.devices)


class TestGpuParity:
    """E.10/E.11 (GP2): a permanent CPU/GPU parity regression. The same host-side
    replicates go through both devices; per replicate the max agrees within
    ``1e-12 * max(1, |x|)``, trade counts and DG22 gates agree exactly."""

    @requires_gpu
    def test_gpu_chunk_matches_cpu_replicate_by_replicate(self):
        grid = PanelParameterGrid.from_param_grid(PanelMomentumCalibrationStrategy, REOPT_GRID)
        evaluators = [_evaluator(universe) for universe in _momentum_universes(range(20, 28))]
        positions = [evaluator.resolve_grid_positions(grid) for evaluator in evaluators]

        gpu = score_replicate_batch(grid, evaluators, positions, cp)
        for evaluator, replicate_positions, gpu_evaluation in zip(evaluators, positions, gpu):
            [cpu_evaluation] = score_replicate_batch(grid, [evaluator], [replicate_positions], np)
            assert np.array_equal(gpu_evaluation.trade_counts, cpu_evaluation.trade_counts)
            assert gpu_evaluation.min_trades_threshold == cpu_evaluation.min_trades_threshold
            finite = np.isfinite(cpu_evaluation.objective_values)
            assert np.array_equal(finite, np.isfinite(gpu_evaluation.objective_values))
            cpu_values = cpu_evaluation.objective_values[finite]
            assert np.all(np.abs(gpu_evaluation.objective_values[finite] - cpu_values) <= _parity_bound(cpu_values))
            cpu_max = cpu_evaluation.objective_values[cpu_evaluation.best_index()]
            gpu_max = gpu_evaluation.objective_values[gpu_evaluation.best_index()]
            assert abs(gpu_max - cpu_max) <= PARITY_RTOL * max(1.0, abs(cpu_max))
