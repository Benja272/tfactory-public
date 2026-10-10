"""A permuted replicate moves the whole bar record, not only its OHLC.

A permutation null is exact only if the data law is invariant under the
permutation applied. A bar's volume (and any other per-bar column) is jointly
distributed with that bar's range and close move, so every non-OHLC column must
follow the INTRABAR index: the one that already moves High, Low and Close as
offsets to the bar's Open. Before this was enforced the engine rewrote only the
four OHLC columns and left every other column in calendar order, so a strategy
conditioning on volume was tested against a null in which volume had been
detached from its bar.

Ground truth here is never the engine's own arithmetic: every source bar is
read back from the replicate itself (`Volume` carries the observed calendar
position), and the OHLC expectation is the pre-change reconstruction loop kept
verbatim in this file.
"""

import numpy as np
import pandas as pd
import pytest
from fixtures.volume_bars import (
    OHLC_COLUMNS,
    AuditingVolumeBreakStrategy,
    featured_market,
    relative_volume,
    source_bar_positions,
)

from src.core.backtest import Backtester
from src.core.cache.algo_registry import registered_tokens
from src.core.optimization import StrategyOptimizer
from src.core.validation.base.config_classes import (
    OptimizationLayerConfig,
    PermutationLayerConfig,
    PortfolioValidationConfig,
    WalkForwardLayerConfig,
    WFPermutationLayerConfig,
    WindowType,
)
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.optimization_layer import OptimizationLayer
from src.core.validation.layers.permutation_layer import PermutationLayer
from src.core.validation.layers.walk_forward_layer import WalkForwardLayer
from src.core.validation.layers.wf_permutation_layer import WFPermutationLayer
from src.core.validation.orchestrator import ValidationOrchestrator
from src.preprocessing import MetricType, MultiMarketOHLC, OHLCData
from src.simulation.gpu_backend import gpu_device_available
from src.simulation.monte_carlo_engine import (
    MonteCarloEngine,
    draw_block_permutation_indices,
    draw_random_permutation_indices,
)
from src.simulation.permutation_scheme import PermutationScheme

N_BARS = 80
COMPANION_COLUMNS = ["Volume", "rel_volume", "observed_range", "half_day"]
OFFSET_TOLERANCE = 1e-12

PRE_CHANGE_SINGLE_ASSET_ROWS = np.array(
    [
        [4.600981125111935, 4.604615620066969, 4.594447939779812, 4.598301090794659],
        [4.6627837300259145, 4.674527853085579, 4.645707370792135, 4.646187652509702],
        [4.6212575594205045, 4.622746542452364, 4.612599287170831, 4.6174962196661555],
    ]
)
PRE_CHANGE_PANEL_ROWS = np.array(
    [
        [4.606587069111392, 4.617820171099992, 4.6044043458744754, 4.614688713303728],
        [4.542276070176443, 4.546353786149393, 4.540118988805535, 4.545758827495657],
        [4.426307654838998, 4.430921974681082, 4.4126697367332754, 4.414376678928019],
    ]
)
"""Log-space OHLC rows captured from the engine at `acf171b` (before non-OHLC
columns travelled); see `TestOhlcReplicatesAreUnchanged`."""

requires_gpu = pytest.mark.skipif(not gpu_device_available(), reason="no usable CUDA device on this host")


def _pre_change_ohlc(observed: OHLCData, intrabar: np.ndarray, gap: np.ndarray, start_index: int = 0) -> np.ndarray:
    """The engine's OHLC reconstruction as it stood before non-OHLC columns
    travelled, verbatim: Open from the previous Close plus a gap drawn under
    `gap`, then High, Low and Close as offsets to that Open under `intrabar`."""
    movements = observed.compute_relative_movements(start_index=start_index)
    bars = observed.to_log_space().data[OHLC_COLUMNS].to_numpy().copy()
    perm_index = start_index + 1
    for bar in range(perm_index, len(bars)):
        movement = bar - perm_index
        bars[bar, 0] = bars[bar - 1, 3] + movements["gap"][gap[movement]]
        bars[bar, 1] = bars[bar, 0] + movements["high"][intrabar[movement]]
        bars[bar, 2] = bars[bar, 0] + movements["low"][intrabar[movement]]
        bars[bar, 3] = bars[bar, 0] + movements["close"][intrabar[movement]]
    return bars


def _single_asset_draw(n_movements: int, n_permutations: int, seed: int):
    """The (intrabar, gap) index arrays `generate_permutation_batch(seed=seed)`
    draws on CPU: two consecutive Fisher-Yates passes from the global stream."""
    np.random.seed(seed)
    intrabar = draw_random_permutation_indices(n_movements, n_permutations, np.random)
    gap = draw_random_permutation_indices(n_movements, n_permutations, np.random)
    return intrabar, gap


def _panel_joint_draw(n_movements: int, seed: int):
    """The one (intrabar, gap) pair a `TIME_ALIGNED_JOINT` replicate shares."""
    rng = np.random.default_rng(seed)
    intrabar = draw_random_permutation_indices(n_movements, 1, rng)
    gap = draw_random_permutation_indices(n_movements, 1, rng)
    return intrabar[0], gap[0]


def _intrabar_offsets(log_frame: pd.DataFrame) -> np.ndarray:
    """(High, Low, Close) minus Open for every bar of a log-space frame."""
    bars = log_frame[OHLC_COLUMNS].to_numpy()
    return bars[:, 1:] - bars[:, [0]]


def _assert_rows_carry_their_source_bar(replicate: OHLCData, observed: OHLCData, first_permuted_bar: int = 1) -> None:
    """Every replicate row holds ONE observed bar: its intrabar offsets and
    every companion column come from the same source position."""
    observed_log = observed.to_log_space().data
    source = source_bar_positions(replicate.data)
    np.testing.assert_allclose(
        _intrabar_offsets(replicate.data)[first_permuted_bar:],
        _intrabar_offsets(observed_log)[source][first_permuted_bar:],
        rtol=0.0,
        atol=OFFSET_TOLERANCE,
        err_msg="a replicate bar's High/Low/Close offsets are not those of the bar its Volume came from",
    )
    for column in COMPANION_COLUMNS:
        assert np.array_equal(replicate.data[column].to_numpy(), observed_log[column].to_numpy()[source]), column


class TestCompanionColumnsFollowTheIntrabarIndex:
    """Single-asset path (`generate_permutation_batch`, Layers 2 and 4)."""

    def test_volume_is_reordered_by_the_intrabar_index(self):
        observed = featured_market(N_BARS, seed=5)
        intrabar, _ = _single_asset_draw(N_BARS - 1, 4, seed=4242)

        batch = MonteCarloEngine(use_gpu=False).generate_permutation_batch(observed, n_permutations=4, seed=4242)

        observed_volume = observed.data["Volume"].to_numpy()
        for replicate, indices in zip(batch, intrabar):
            assert np.array_equal(replicate.data["Volume"].to_numpy()[1:], observed_volume[1:][indices])
            assert replicate.data["Volume"].iloc[0] == observed_volume[0]

    def test_the_multiset_of_range_and_volume_pairs_is_preserved(self):
        observed = featured_market(N_BARS, seed=5)
        observed_log = observed.to_log_space().data
        observed_pairs = pd.DataFrame(
            {"range": observed_log["High"] - observed_log["Low"], "volume": observed_log["Volume"]}
        ).sort_values("volume")

        batch = MonteCarloEngine(use_gpu=False).generate_permutation_batch(observed, n_permutations=4, seed=4242)

        for replicate in batch:
            pairs = pd.DataFrame(
                {"range": replicate.data["High"] - replicate.data["Low"], "volume": replicate.data["Volume"]}
            ).sort_values("volume")
            assert np.array_equal(pairs["volume"].to_numpy(), observed_pairs["volume"].to_numpy())
            np.testing.assert_allclose(
                pairs["range"].to_numpy(), observed_pairs["range"].to_numpy(), rtol=0.0, atol=OFFSET_TOLERANCE
            )
            assert not np.array_equal(replicate.data["Volume"].to_numpy(), observed_log["Volume"].to_numpy())

    def test_every_companion_column_moves_under_the_same_index(self):
        observed = featured_market(N_BARS, seed=5)
        batch = MonteCarloEngine(use_gpu=False).generate_permutation_batch(observed, n_permutations=4, seed=4242)
        for replicate in batch:
            _assert_rows_carry_their_source_bar(replicate, observed)

    def test_block_permutation_keeps_the_pairing(self):
        observed = featured_market(N_BARS, seed=5)
        batch = MonteCarloEngine(use_gpu=False).generate_permutation_batch(
            observed, n_permutations=3, preserve_trend=True, block_size=7, seed=11
        )
        for replicate in batch:
            _assert_rows_carry_their_source_bar(replicate, observed)
            assert np.any(np.diff(source_bar_positions(replicate.data)) < 0)

    def test_bars_up_to_start_index_are_untouched(self):
        observed = featured_market(N_BARS, seed=5)
        start_index = 30
        [replicate] = MonteCarloEngine(use_gpu=False).generate_permutation_batch(
            observed, n_permutations=1, start_index=start_index, seed=3
        )

        source = source_bar_positions(replicate.data)
        assert np.array_equal(source[: start_index + 1], np.arange(start_index + 1))
        assert sorted(source[start_index + 1 :]) == list(range(start_index + 1, N_BARS))
        _assert_rows_carry_their_source_bar(replicate, observed, first_permuted_bar=start_index + 1)

    def test_dtypes_columns_and_calendar_survive(self):
        observed = featured_market(N_BARS, seed=5)
        [replicate] = MonteCarloEngine(use_gpu=False).generate_permutation_batch(observed, n_permutations=1, seed=3)

        assert list(replicate.data.columns) == list(observed.data.columns)
        assert replicate.data.dtypes.equals(observed.data.dtypes)
        assert replicate.data.index.equals(observed.data.index)

    def test_the_observed_frame_is_not_mutated(self):
        observed = featured_market(N_BARS, seed=5)
        before = observed.data.copy()
        MonteCarloEngine(use_gpu=False).generate_permutation_batch(observed, n_permutations=2, seed=3)
        pd.testing.assert_frame_equal(observed.data, before)

    def test_log_space_input_is_treated_the_same(self):
        observed = featured_market(N_BARS, seed=5)
        from_price = MonteCarloEngine(use_gpu=False).generate_permutation_batch(observed, n_permutations=2, seed=9)
        from_log = MonteCarloEngine(use_gpu=False).generate_permutation_batch(
            observed.to_log_space(), n_permutations=2, seed=9
        )
        for price_replicate, log_replicate in zip(from_price, from_log):
            pd.testing.assert_frame_equal(price_replicate.data, log_replicate.data)


class TestPanelCompanionColumns:
    """Panel path (`generate_portfolio_permutation_batch`, panel Layers 2 and 4)."""

    def _universe(self) -> MultiMarketOHLC:
        return MultiMarketOHLC([featured_market(N_BARS, seed=20 + i, symbol=f"A{i}") for i in range(3)])

    def test_time_aligned_joint_moves_every_assets_columns_under_the_shared_index(self):
        universe = self._universe()
        intrabar, _ = _panel_joint_draw(N_BARS - 1, seed=99)

        batch = MonteCarloEngine(use_gpu=False).generate_portfolio_permutation_batch(
            universe, n_permutations=1, scheme=PermutationScheme.TIME_ALIGNED_JOINT, seed=99
        )

        expected_source = np.concatenate([[0], 1 + intrabar])
        for replicate, observed in zip(batch.replicates[0].markets, universe.markets):
            assert np.array_equal(source_bar_positions(replicate.data), expected_source)
            _assert_rows_carry_their_source_bar(replicate, observed)

    def test_independent_per_asset_keeps_each_assets_own_pairing(self):
        universe = self._universe()
        batch = MonteCarloEngine(use_gpu=False).generate_portfolio_permutation_batch(
            universe,
            n_permutations=1,
            scheme=PermutationScheme.INDEPENDENT_PER_ASSET,
            seed=99,
            independent_per_asset_justification="unit test: assets are generated independently",
        )

        sources = []
        for replicate, observed in zip(batch.replicates[0].markets, universe.markets):
            _assert_rows_carry_their_source_bar(replicate, observed)
            sources.append(source_bar_positions(replicate.data))
        assert not np.array_equal(sources[0], sources[1])


class TestOhlcReplicatesAreUnchanged:
    """The change touches non-OHLC columns only: the OHLC values of every
    replicate are those of the pre-change reconstruction, bit for bit."""

    @pytest.mark.parametrize("with_companions", [False, True])
    def test_single_asset_ohlc_equals_the_pre_change_reconstruction(self, with_companions):
        observed = featured_market(N_BARS, seed=5)
        if not with_companions:
            observed = OHLCData(observed.data[OHLC_COLUMNS].copy(), "AAA", "1d", is_log_space=False)
        intrabar, gap = _single_asset_draw(N_BARS - 1, 4, seed=4242)

        batch = MonteCarloEngine(use_gpu=False).generate_permutation_batch(observed, n_permutations=4, seed=4242)

        for replicate, intrabar_indices, gap_indices in zip(batch, intrabar, gap):
            expected = _pre_change_ohlc(observed, intrabar_indices, gap_indices)
            assert np.array_equal(replicate.data[OHLC_COLUMNS].to_numpy(), expected)

    def test_block_and_start_index_ohlc_equals_the_pre_change_reconstruction(self):
        observed = featured_market(N_BARS, seed=5)
        start_index, block_size = 12, 7
        n_movements = N_BARS - 1 - start_index
        np.random.seed(31)
        intrabar = draw_block_permutation_indices(n_movements, 2, block_size, np.random)
        gap = draw_block_permutation_indices(n_movements, 2, block_size, np.random)

        batch = MonteCarloEngine(use_gpu=False).generate_permutation_batch(
            observed, n_permutations=2, preserve_trend=True, block_size=block_size, start_index=start_index, seed=31
        )

        for replicate, intrabar_indices, gap_indices in zip(batch, intrabar, gap):
            expected = _pre_change_ohlc(observed, intrabar_indices, gap_indices, start_index)
            assert np.array_equal(replicate.data[OHLC_COLUMNS].to_numpy(), expected)

    @pytest.mark.parametrize("with_companions", [False, True])
    def test_panel_ohlc_equals_the_pre_change_reconstruction(self, with_companions):
        markets = [featured_market(N_BARS, seed=20 + i, symbol=f"A{i}") for i in range(3)]
        if not with_companions:
            markets = [OHLCData(m.data[OHLC_COLUMNS].copy(), m.symbol, "1d", is_log_space=False) for m in markets]
        intrabar, gap = _panel_joint_draw(N_BARS - 1, seed=99)

        batch = MonteCarloEngine(use_gpu=False).generate_portfolio_permutation_batch(
            MultiMarketOHLC(markets), n_permutations=1, scheme=PermutationScheme.TIME_ALIGNED_JOINT, seed=99
        )

        for replicate, observed in zip(batch.replicates[0].markets, markets):
            assert np.array_equal(replicate.data[OHLC_COLUMNS].to_numpy(), _pre_change_ohlc(observed, intrabar, gap))

    def test_single_asset_ohlc_values_are_pinned(self):
        """Captured from the engine BEFORE non-OHLC columns travelled, on the
        frame WITH companion columns: rows 1, 40 and 79 of the last of three
        replicates (log space). Pinned by value, not by a digest of floats."""
        observed = featured_market(N_BARS, seed=5)
        batch = MonteCarloEngine(use_gpu=False).generate_permutation_batch(observed, n_permutations=3, seed=4242)
        np.testing.assert_allclose(
            batch[-1].data[OHLC_COLUMNS].to_numpy()[[1, 40, 79]],
            PRE_CHANGE_SINGLE_ASSET_ROWS,
            rtol=0.0,
            atol=1e-12,
        )

    def test_panel_ohlc_values_are_pinned(self):
        """Same capture for the panel path: rows 1, 40 and 79 of the second
        asset of one `TIME_ALIGNED_JOINT` replicate (log space)."""
        universe = MultiMarketOHLC([featured_market(N_BARS, seed=20 + i, symbol=f"A{i}") for i in range(3)])
        batch = MonteCarloEngine(use_gpu=False).generate_portfolio_permutation_batch(
            universe, n_permutations=1, scheme=PermutationScheme.TIME_ALIGNED_JOINT, seed=99
        )
        np.testing.assert_allclose(
            batch.replicates[0].markets[1].data[OHLC_COLUMNS].to_numpy()[[1, 40, 79]],
            PRE_CHANGE_PANEL_ROWS,
            rtol=0.0,
            atol=1e-12,
        )


@requires_gpu
class TestGpuAndCpuAgree:
    """The cupy reconstruction and the numpy one are handed the same index
    arrays; the companion columns must be identical and the OHLC equal."""

    def test_same_indices_give_the_same_replicates_on_both_devices(self):
        observed = featured_market(N_BARS, seed=5)
        intrabar, gap = _single_asset_draw(N_BARS - 1, 3, seed=77)
        movements = observed.compute_relative_movements(start_index=0)

        on_cpu = MonteCarloEngine(use_gpu=False)._apply_permutation_batch(observed, movements, intrabar, gap, 0, False)
        on_gpu = MonteCarloEngine(use_gpu=True)._apply_permutation_batch(observed, movements, intrabar, gap, 0, True)

        for cpu_replicate, gpu_replicate in zip(on_cpu, on_gpu):
            _assert_rows_carry_their_source_bar(gpu_replicate, observed)
            for column in COMPANION_COLUMNS:
                assert np.array_equal(gpu_replicate.data[column].to_numpy(), cpu_replicate.data[column].to_numpy())
            np.testing.assert_allclose(
                gpu_replicate.data[OHLC_COLUMNS].to_numpy(),
                cpu_replicate.data[OHLC_COLUMNS].to_numpy(),
                rtol=0.0,
                atol=OFFSET_TOLERANCE,
            )

    def test_gpu_selected_batch_keeps_the_pairing(self):
        """Through the public method, at a size that selects the device
        (>= 100 permutations of >= 100 movements) and its own `cp.random` draw."""
        observed = featured_market(101, seed=5)
        engine = MonteCarloEngine(use_gpu=True)
        assert engine._should_use_gpu_for_permutation(100, 100)

        batch = engine.generate_permutation_batch(observed, n_permutations=100, seed=1)

        for replicate in batch[::25]:
            _assert_rows_carry_their_source_bar(replicate, observed)


class TestRelativeVolumeMustBePrecomputed:
    """Carrying raw volume with the bar keeps each bar's own volume but breaks
    volume PERSISTENCE, like every bar permutation breaks serial structure. A
    ratio to a trailing mean recomputed inside the replicate therefore averages
    bars from unrelated volume regimes and fires more often than it does on the
    observed series. The ratio computed once on the observed series and carried
    as a column keeps its marginal distribution exactly."""

    THRESHOLD = 1.5

    def _replicates(self):
        """A drifting volume level (it wanders by a multiple of the bar-to-bar
        dispersion over the 600 bars), as on real equities across years."""
        observed = featured_market(600, seed=9, level_volatility=0.08, activity_volatility=0.25)
        batch = MonteCarloEngine(use_gpu=False).generate_permutation_batch(observed, n_permutations=20, seed=17)
        return observed, batch

    def test_the_precomputed_ratio_fires_exactly_as_often_as_observed(self):
        observed, batch = self._replicates()
        observed_count = int((observed.data["rel_volume"] >= self.THRESHOLD).sum())
        assert observed_count > 10
        for replicate in batch:
            assert int((replicate.data["rel_volume"] >= self.THRESHOLD).sum()) == observed_count

    def test_a_ratio_recomputed_from_carried_raw_volume_fires_more_often(self):
        """Measured on this fixture: 67 observed bars at or above the
        threshold, at least 123 in each of the 20 replicates once the ratio is
        recomputed from the carried raw volume."""
        observed, batch = self._replicates()
        observed_count = int((observed.data["rel_volume"] >= self.THRESHOLD).sum())
        recomputed_counts = [int((relative_volume(r.data["Volume"]) >= self.THRESHOLD).sum()) for r in batch]
        assert min(recomputed_counts) > 1.5 * observed_count


def _auditing_grid():
    return {"min_body": [0.0], "min_volume": [0.8, 1.0, 1.2], "volume_column": ["rel_volume"]}


@pytest.fixture
def audits():
    AuditingVolumeBreakStrategy.audits = []
    yield AuditingVolumeBreakStrategy.audits
    AuditingVolumeBreakStrategy.audits = []


def _assert_every_frame_was_coherent(audits, minimum_reordered: int) -> None:
    worst = max(audit.max_range_error for audit in audits)
    assert worst <= 1e-9, f"a frame carried a feature column detached from its bar (range error {worst:.3e})"
    assert sum(audit.reordered for audit in audits) >= minimum_reordered, "the layer handed over no permuted frame"


class TestEveryPermutationPathHandsOverCoherentBars:
    """End to end through the production layers: a strategy that reads a
    precomputed per-bar column sees, in EVERY frame it is given (observed,
    permuted, or permuted bars stitched onto observed warm-up bars), rows
    whose feature columns still describe that row's bar."""

    def _single_asset_orchestrator(self) -> ValidationOrchestrator:
        observed = featured_market(500, seed=2)
        backtester = Backtester(initial_capital=10000.0, slippage=0.0, commission=0.0, commission_type="percentage")
        optimizer = StrategyOptimizer(
            strategy_class=AuditingVolumeBreakStrategy,
            param_grid=_auditing_grid(),
            backtester=backtester,
            objective_metric=MetricType.TOTAL_RETURN,
            random_state=42,
        )
        orchestrator = ValidationOrchestrator(
            data=observed,
            strategy_class=AuditingVolumeBreakStrategy,
            optimizer=optimizer,
            enable_persistent_cache=False,
            random_state=42,
        )
        orchestrator.configure_data_boundaries(insample_ratio=0.50)
        return orchestrator

    def test_single_asset_layer_2(self, audits):
        orchestrator = self._single_asset_orchestrator()
        orchestrator.run_layer(2, config=PermutationLayerConfig(n_permutations=5))
        _assert_every_frame_was_coherent(audits, minimum_reordered=5)

    def test_single_asset_layer_4(self, audits):
        orchestrator = self._single_asset_orchestrator()
        orchestrator.run_layer(
            3,
            config=WalkForwardLayerConfig(
                train_size=120,
                step_size=60,
                min_oos_size=60,
                window_type=WindowType.INCREMENTAL,
                warmup_bars=20,
                min_trades_per_oos_period=1,
                cache_oos_bar_returns=True,
                enable_bootstrap_test=False,
                enable_cache=False,
            ),
        )
        audits.clear()
        orchestrator.run_layer(
            4, config=WFPermutationLayerConfig(n_permutations=4, metric=MetricType.TOTAL_RETURN, enable_cache=False)
        )
        _assert_every_frame_was_coherent(audits, minimum_reordered=4)

    def _panel_context(self) -> LayerExecutionContext:
        markets = [featured_market(320, seed=40 + i, symbol=f"A{i}") for i in range(3)]
        return LayerExecutionContext(
            data=markets[0],
            strategy_class=AuditingVolumeBreakStrategy,
            optimizer=None,
            memory_cache={},
            random_state=7,
            universe=MultiMarketOHLC(markets),
            portfolio_config=PortfolioValidationConfig(param_grid=_auditing_grid()),
        )

    def test_panel_layer_2(self, audits):
        context = self._panel_context()
        context.data_boundaries = {
            "total_rows": 320,
            "insample_start": 0,
            "insample_end": 320,
            "oos_start": 320,
            "oos_end": 320,
        }
        context.memory_cache["layer_1_optimization"] = OptimizationLayer()._execute_layer(
            context, OptimizationLayerConfig()
        )
        audits.clear()
        PermutationLayer()._execute_layer(context, PermutationLayerConfig(n_permutations=4))
        _assert_every_frame_was_coherent(audits, minimum_reordered=4 * 3)

    @pytest.mark.parametrize("scheme", [PermutationScheme.TIME_ALIGNED_JOINT, PermutationScheme.INDEPENDENT_PER_ASSET])
    def test_panel_layer_4(self, audits, scheme):
        context = self._panel_context()
        if scheme is PermutationScheme.INDEPENDENT_PER_ASSET:
            context.portfolio_config = PortfolioValidationConfig(
                param_grid=_auditing_grid(),
                scheme=scheme,
                independent_per_asset_justification="unit test: assets are generated independently",
            )
        WalkForwardLayer()._execute_layer(
            context,
            WalkForwardLayerConfig(
                train_size=120,
                step_size=50,
                min_oos_size=40,
                warmup_bars=25,
                window_type=WindowType.INCREMENTAL,
                enable_bootstrap_test=False,
            ),
        )
        assert context.memory_cache["_panel_scheme"] is scheme
        audits.clear()
        WFPermutationLayer()._execute_layer(context, WFPermutationLayerConfig(n_permutations=3, alpha=0.05))
        _assert_every_frame_was_coherent(audits, minimum_reordered=3 * 3)


class TestPermutationCacheToken:
    """A cached null built while companion columns stayed in calendar order is
    not interchangeable with one built after: the engine's token is bumped."""

    def test_gap_permutation_token_is_v3(self):
        MonteCarloEngine(use_gpu=False).generate_permutation_batch(featured_market(20, seed=1), n_permutations=1)
        tokens = {token.name: token.version for token in registered_tokens()}
        assert tokens["gap_permutation"] == "v3"
