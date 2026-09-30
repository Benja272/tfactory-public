"""SC-P1 interim (Slice C, task C.15): empirical size of panel Layer 2 on
no-edge N6 panels, MEASURED through the production layers, never asserted by
principle.

Each of `CALIBRATION_FAST.n_sim` histories is a fresh `n6_asset_panel` built
into a `MultiMarketOHLC` by `N6PanelOHLCAdapter` and run through the REAL
panel Layer 1 (`OptimizationLayer`, full-grid argmax over P = 36 combinations
of `PanelMomentumCalibrationStrategy`) and the REAL panel Layer 2
(`PermutationLayer`, `CALIBRATION_FAST.b` joint replicates, each re-running
the FULL grid). N6 is i.i.d. over time and the joint permutation keeps every
bar's cross-section intact, so the null is exchangeable by construction and
licenses a size ASSERTION (honest-null rule): nominal alpha must lie inside the
Clopper-Pearson interval of the measured rejection rate.

Slice C's study is L1 -> L2 only. Slice D's final gate (tasks D.30-D.32)
runs the FULL L1 -> L4 pipeline on longer N6 panels: panel Layer 3 re-selects
its parameters on every walk-forward window's TRAIN span through the real
`PanelGridEvaluator`, and panel Layer 4 tests the pooled OOS stream
conditional on those per-window selections. Both Layer 2's and Layer 4's
rejection rates must hold nominal size; Layer 4's power on a common-factor
momentum panel is measured and reported, never asserted.

Marked `slow` in addition to `calibration_fast`, the same markers as
`tests/unit/test_panel_calibration_size.py`, so it stays out of the pre-commit
`-m fast` set. The histories run in parallel worker processes: at roughly
40 ms per replicate, 200 histories x 99 replicates is about 13 CPU-minutes
per rho.
"""

from typing import Tuple

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.panel_grid_evaluator import PanelGridEvaluator, PanelParameterGrid
from src.core.validation.base.config_classes import WalkForwardLayerConfig
from src.core.validation.panel_windows import PanelWindowPlanner
from src.simulation.calibration.assertions import assert_size_contains_alpha, clopper_pearson_interval
from src.simulation.calibration.null_generators import n6_asset_panel
from src.simulation.calibration.panel_adapter import N6PanelOHLCAdapter
from src.simulation.calibration.panel_optimizer_study import (
    PANEL_CALIBRATION_GRID,
    PanelMomentumCalibrationStrategy,
    PanelPipelineHistorySpec,
    common_factor_momentum_panel,
    measure_panel_l2_size,
    measure_panel_pipeline,
    pipeline_universe,
    run_panel_pipeline_history,
)
from src.simulation.calibration.report_types import Verdict
from src.simulation.calibration.tiers import CALIBRATION_FAST

_SEED = 20260929
_N_ASSETS = 5
_N_OBS = 60

# Two DISJOINT SeedSequence children (F4 convention, test_p9_l2_size.py):
# the price paths and the permutation nulls never share a stream. Spawned
# once at module scope, so the sample never depends on collection order.
_DATA_ROOT, _PERMUTATION_ROOT = np.random.SeedSequence(_SEED).spawn(2)


def _spawn_seeds(root: np.random.SeedSequence, n: int) -> Tuple[int, ...]:
    return tuple(int(child.generate_state(1)[0]) for child in root.spawn(n))


_DATA_SEEDS = _spawn_seeds(_DATA_ROOT, CALIBRATION_FAST.n_sim)
_PERMUTATION_SEEDS = _spawn_seeds(_PERMUTATION_ROOT, CALIBRATION_FAST.n_sim)

# Slice D's full-pipeline study draws from its OWN root, again split into
# disjoint data and permutation children, so it never reuses C.15's histories.
_PIPELINE_SEED = 20260930
_PIPELINE_DATA_ROOT, _PIPELINE_PERMUTATION_ROOT = np.random.SeedSequence(_PIPELINE_SEED).spawn(2)
_PIPELINE_DATA_SEEDS = _spawn_seeds(_PIPELINE_DATA_ROOT, CALIBRATION_FAST.n_sim)
_PIPELINE_PERMUTATION_SEEDS = _spawn_seeds(_PIPELINE_PERMUTATION_ROOT, CALIBRATION_FAST.n_sim)

_PIPELINE_N_OBS = 240
_PIPELINE_INSAMPLE_END = 120
_POWER_RHO = 0.5
_POWER_PHI = 0.3


def _pipeline_spec(
    data_seed: int = 5,
    permutation_seed: int = 6,
    rho: float = 0.5,
    common_factor_phi: float = 0.0,
    n_permutations: int = 19,
) -> PanelPipelineHistorySpec:
    return PanelPipelineHistorySpec(
        rho=rho,
        common_factor_phi=common_factor_phi,
        n_assets=_N_ASSETS,
        n_obs=_PIPELINE_N_OBS,
        insample_end=_PIPELINE_INSAMPLE_END,
        train_size=120,
        step_size=40,
        min_oos_size=40,
        warmup_bars=25,
        data_seed=data_seed,
        permutation_seed=permutation_seed,
        n_permutations=n_permutations,
        alpha=CALIBRATION_FAST.alpha,
    )


def _calibration_universe(seed: int = 3):
    return N6PanelOHLCAdapter().build(n6_asset_panel(rho=0.5, n_assets=_N_ASSETS, n_obs=_N_OBS, seed=seed))


class TestCalibrationStrategyContract:
    """The study's strategy must satisfy the contracts panel Layer 1 relies
    on, or the calibration would measure a different procedure."""

    def test_grid_has_at_least_36_combinations(self):
        grid = PanelParameterGrid.from_param_grid(PanelMomentumCalibrationStrategy, PANEL_CALIBRATION_GRID)
        assert len(grid.combos) >= 36

    def test_batch_columns_equal_per_combo_positions(self):
        """Column p of the vectorized batch == `resolve_positions` for θ_p
        (design §2's exact-equality anchor)."""
        market = _calibration_universe().markets[0]
        grid = PanelParameterGrid.from_param_grid(PanelMomentumCalibrationStrategy, PANEL_CALIBRATION_GRID)
        strategy = PanelMomentumCalibrationStrategy(grid.combos[0])
        batch = strategy.resolve_positions_batch(market, grid.combos, allow_long=True, allow_short=False)

        for column, combo in enumerate(grid.combos):
            single = PanelMomentumCalibrationStrategy(combo).resolve_positions(
                market, allow_long=True, allow_short=False
            )
            np.testing.assert_array_equal(batch.iloc[:, column].to_numpy(), single.to_numpy())
        assert int(np.abs(batch.to_numpy()).sum()) > 0

    def test_signals_are_causal(self):
        """Changing bars after t never changes a position decided at or before t."""
        market = _calibration_universe().markets[0]
        cut = 40
        perturbed_frame = market.data.copy()
        perturbed_frame.iloc[cut + 1 :] = perturbed_frame.iloc[cut + 1 :] + 0.05
        perturbed = type(market)(perturbed_frame, market.symbol, market.timeframe, is_log_space=market.is_log_space)
        combos = PanelParameterGrid.from_param_grid(PanelMomentumCalibrationStrategy, PANEL_CALIBRATION_GRID).combos
        strategy = PanelMomentumCalibrationStrategy(combos[0])

        original = strategy.generate_signals_batch(market, combos)
        shifted = strategy.generate_signals_batch(perturbed, combos)
        pd.testing.assert_frame_equal(original.iloc[: cut + 1], shifted.iloc[: cut + 1])
        assert not original.iloc[cut + 1 :].equals(shifted.iloc[cut + 1 :])


@pytest.mark.calibration_fast
@pytest.mark.slow
class TestPanelLayer2Size:
    """SC-P1 (interim): panel Layer 2 holds nominal size on no-edge N6 panels."""

    @pytest.mark.parametrize("rho", [0.0, 0.5, 0.9])
    def test_rejection_rate_interval_contains_alpha(self, rho):
        measurement = measure_panel_l2_size(
            rho=rho,
            n_assets=_N_ASSETS,
            n_obs=_N_OBS,
            n_permutations=CALIBRATION_FAST.b,
            alpha=CALIBRATION_FAST.alpha,
            data_seeds=_DATA_SEEDS,
            permutation_seeds=_PERMUTATION_SEEDS,
        )
        print(
            f"\nSC-P1 interim rho={rho}: {measurement.n_reject}/{measurement.n_sim} rejected, "
            f"{measurement.n_not_validatable} NOT_VALIDATABLE, min n_valid={measurement.min_n_valid}, "
            f"grid size={measurement.min_grid_size}, min Layer 1 admissible={measurement.min_n_admissible}"
        )

        assert measurement.n_sim == CALIBRATION_FAST.n_sim
        assert measurement.min_grid_size >= 36
        result = assert_size_contains_alpha(
            n_reject=measurement.n_reject,
            n_sim=measurement.n_sim,
            alpha=CALIBRATION_FAST.alpha,
            generator_id="N6",
            method=f"panel_l2_grid_max_total_return_rho_{rho}",
            seed=_SEED,
            b=CALIBRATION_FAST.b,
        )
        print(
            f"SC-P1 interim rho={rho}: size={result.measured_size:.4f}, "
            f"Clopper-Pearson[{result.level}]=({result.ci_lower:.4f}, {result.ci_upper:.4f})"
        )
        assert result.asserted is True
        assert result.verdict is Verdict.PASS


class TestPanelPipelineHarnessContract:
    """D.31: the full-pipeline history runs the PRODUCTION layers 1-4 and its
    Layer 3 genuinely re-selects per window through `PanelGridEvaluator` --
    otherwise D.30 would measure a different procedure."""

    def test_every_window_selection_is_the_cold_train_argmax(self):
        spec = _pipeline_spec()
        outcome = run_panel_pipeline_history(spec)
        universe = pipeline_universe(spec)
        grid_combos = [dict(zip(PANEL_CALIBRATION_GRID, values)) for values in _grid_values()]
        windows = PanelWindowPlanner.plan(
            universe,
            WalkForwardLayerConfig(
                train_size=spec.train_size, step_size=spec.step_size, min_oos_size=spec.min_oos_size
            ),
        )

        assert outcome.n_windows == len(windows) == 3
        assert len(outcome.window_grid_indices) == len(windows)
        for window, selected in zip(windows, outcome.window_grid_indices):
            evaluation = PanelGridEvaluator(
                strategy_class=PanelMomentumCalibrationStrategy,
                markets=universe.slice_by_index(window.train_start, window.train_end).markets,
                backtester=Backtester(commission_type="percentage"),
            ).evaluate(_full_grid())
            assert selected == evaluation.best_index()
            assert evaluation.grid.combos == grid_combos
        assert outcome.n_windows_admitted == sum(index is not None for index in outcome.window_grid_indices)

    def test_layer_2_searches_the_full_grid_and_layer_4_tests_the_layer_3_pooled_statistic(self):
        outcome = run_panel_pipeline_history(_pipeline_spec(data_seed=8, permutation_seed=9))
        assert outcome.l2_grid_size == 36
        assert outcome.l2_n_valid + outcome.l2_n_invalid == 19
        assert outcome.l4_observed_statistic == outcome.l3_pooled_oos_total_return
        assert outcome.l4_n_attempted == 19
        assert outcome.l4_verdict in {"PASS", "FAIL", "NOT_VALIDATABLE"}
        assert outcome.l2_recommendation in {"PASS", "FAIL", "NOT_VALIDATABLE"}

    def test_zero_phi_history_is_exactly_the_n6_null_panel(self):
        """The size study's panels are N6 itself (the honest-null rule needs
        exchangeability by construction), not an approximation of it."""
        spec = _pipeline_spec(rho=0.9)
        expected = N6PanelOHLCAdapter().build(
            n6_asset_panel(rho=0.9, n_assets=_N_ASSETS, n_obs=_PIPELINE_N_OBS, seed=spec.data_seed)
        )
        built = pipeline_universe(spec)
        for built_market, expected_market in zip(built.markets, expected.markets):
            pd.testing.assert_frame_equal(built_market.data, expected_market.data)


def _grid_values():
    lookbacks = PANEL_CALIBRATION_GRID["lookback"]
    thresholds = PANEL_CALIBRATION_GRID["threshold"]
    return [(lookback, threshold) for lookback in lookbacks for threshold in thresholds]


def _full_grid():
    return PanelParameterGrid.from_param_grid(PanelMomentumCalibrationStrategy, PANEL_CALIBRATION_GRID)


class TestCommonFactorMomentumPanel:
    """D.32's known-edge generator: N6's equicorrelated construction with an
    AR(1) common factor, so each asset carries lag-1 autocorrelation
    `rho * phi` (a timing edge a within-window permutation destroys) while
    the unconditional cross-asset correlation stays `rho`."""

    @pytest.mark.parametrize("phi", [0.0, 0.3, 0.6])
    def test_moments_match_the_construction(self, phi):
        rho, n_assets = 0.5, 4
        values = common_factor_momentum_panel(rho=rho, phi=phi, n_assets=n_assets, n_obs=200_000, seed=13)
        assert values.shape == (200_000, n_assets)
        np.testing.assert_allclose(values.std(axis=0), 0.01, rtol=0.02)
        correlation = np.corrcoef(values, rowvar=False)[np.triu_indices(n_assets, k=1)]
        np.testing.assert_allclose(correlation, rho, atol=0.02)
        lag_one = [np.corrcoef(values[1:, j], values[:-1, j])[0, 1] for j in range(n_assets)]
        np.testing.assert_allclose(lag_one, rho * phi, atol=0.02)

    def test_rejects_a_non_stationary_factor(self):
        with pytest.raises(ValueError, match="phi"):
            common_factor_momentum_panel(rho=0.5, phi=1.0, n_assets=3, n_obs=10, seed=1)


@pytest.mark.calibration_fast
@pytest.mark.slow
class TestPanelPipelineSize:
    """SC-P1 final gate (D.30): on no-edge N6 panels, the full L1 -> L4
    pipeline with per-window re-selection holds nominal size in BOTH tested
    layers -- Layer 2 (selection-in-null over the full grid) and Layer 4
    (pooled OOS permutation, conditional on every window's θ̂_w)."""

    @pytest.mark.parametrize("rho", [0.0, 0.5, 0.9])
    def test_layer_2_and_layer_4_rejection_rates_contain_alpha(self, rho):
        measurement = measure_panel_pipeline(
            [
                _pipeline_spec(data_seed, permutation_seed, rho=rho, n_permutations=CALIBRATION_FAST.b)
                for data_seed, permutation_seed in zip(_PIPELINE_DATA_SEEDS, _PIPELINE_PERMUTATION_SEEDS)
            ]
        )
        print(f"\nSC-P1 final rho={rho}: {measurement.summary()}")

        assert measurement.n_sim == CALIBRATION_FAST.n_sim
        assert measurement.min_l2_grid_size >= 36
        for layer, n_reject in (("l2", measurement.n_l2_reject), ("l4", measurement.n_l4_reject)):
            result = assert_size_contains_alpha(
                n_reject=n_reject,
                n_sim=measurement.n_sim,
                alpha=CALIBRATION_FAST.alpha,
                generator_id="N6",
                method=f"panel_pipeline_{layer}_per_window_reselection_rho_{rho}",
                seed=_PIPELINE_SEED,
                b=CALIBRATION_FAST.b,
            )
            print(
                f"SC-P1 final rho={rho} {layer}: size={result.measured_size:.4f}, "
                f"Clopper-Pearson[{result.level}]=({result.ci_lower:.4f}, {result.ci_upper:.4f})"
            )
            assert result.asserted is True
            assert result.verdict is Verdict.PASS


@pytest.mark.calibration_fast
@pytest.mark.slow
class TestPanelPipelinePower:
    """D.32 (SC-P1, report-only): Layer 4's rejection rate on a common-factor
    momentum panel through the same full pipeline. Measured and printed;
    no gate and no minimum target is asserted."""

    def test_report_layer_4_power(self):
        measurement = measure_panel_pipeline(
            [
                _pipeline_spec(
                    data_seed,
                    permutation_seed,
                    rho=_POWER_RHO,
                    common_factor_phi=_POWER_PHI,
                    n_permutations=CALIBRATION_FAST.b,
                )
                for data_seed, permutation_seed in zip(_PIPELINE_DATA_SEEDS, _PIPELINE_PERMUTATION_SEEDS)
            ]
        )
        lower, upper = clopper_pearson_interval(measurement.n_l4_reject, measurement.n_sim)
        print(
            f"\nSC-P1 power rho={_POWER_RHO} phi={_POWER_PHI}: {measurement.summary()}; "
            f"l4 power={measurement.n_l4_reject / measurement.n_sim:.4f}, "
            f"Clopper-Pearson[0.001]=({lower:.4f}, {upper:.4f})"
        )
        assert measurement.n_sim == CALIBRATION_FAST.n_sim
