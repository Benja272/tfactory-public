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

Interim evidence only: this is L1 -> L2. The final gate — L2 plus L4 with
per-window re-selection — is Slice D's task D.28.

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

from src.core.panel_grid_evaluator import PanelParameterGrid
from src.simulation.calibration.assertions import assert_size_contains_alpha
from src.simulation.calibration.null_generators import n6_asset_panel
from src.simulation.calibration.panel_adapter import N6PanelOHLCAdapter
from src.simulation.calibration.panel_optimizer_study import (
    PANEL_CALIBRATION_GRID,
    PanelMomentumCalibrationStrategy,
    measure_panel_l2_size,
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
