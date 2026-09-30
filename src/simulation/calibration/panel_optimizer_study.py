"""Panel optimizer size study (SC-P1): panel Layer 1 -> Layer 2 run through the
PRODUCTION layers on no-edge N6 panels.

One history = one `n6_asset_panel` sample, built into a `MultiMarketOHLC` by
`N6PanelOHLCAdapter`, searched by the real panel Layer 1 (`OptimizationLayer`)
over `PANEL_CALIBRATION_GRID`, then tested by the real panel Layer 2
(`PermutationLayer`), whose every replicate re-runs that full grid. Nothing
here re-implements a layer: the study only builds contexts and counts
verdicts.

Histories are independent, so they run in parallel worker processes (`spawn`
start method: no inherited interpreter state, and every worker re-imports the
same modules the parent uses).
"""

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.core.signal_conversion import SignalCode, events_to_positions
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import (
    OptimizationLayerConfig,
    PermutationLayerConfig,
    PortfolioValidationConfig,
)
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.optimization_layer import OptimizationLayer
from src.core.validation.layers.permutation_layer import PermutationLayer
from src.preprocessing import OHLCData
from src.simulation.calibration.null_generators import n6_asset_panel
from src.simulation.calibration.panel_adapter import N6PanelOHLCAdapter

PANEL_CALIBRATION_GRID: Dict[str, List[float]] = {
    "lookback": [2, 3, 5, 8, 13, 21],
    "threshold": [-0.01, -0.005, 0.0, 0.005, 0.01, 0.02],
}
"""6 x 6 = 36 combinations (SC-P1: P >= 36), every one a distinct,
data-dependent rule."""


class PanelMomentumCalibrationStrategy(Strategy):
    """Calibration-only long/flat momentum rule: GO_LONG when the
    `lookback`-bar log momentum crosses ABOVE `threshold`, CLOSE when it falls
    back to or below it.

    Causal (bar t reads bars t and t - lookback only) and data-dependent, so a
    grid search over it carries genuine selection bias; on an N6 panel it has
    no edge by construction. `generate_signals_batch` is vectorized per
    combination with one price-space conversion per asset — the study's cost
    is otherwise dominated by per-combination pandas overhead.
    """

    ALLOW_LONG = True
    ALLOW_SHORT = False
    SIGNALS_ARE_EVENTS = True

    def _validate_parameters(self) -> None:
        lookback = self.parameters.get("lookback")
        if not isinstance(lookback, int) or lookback < 1:
            raise ValueError(f"lookback must be a positive integer, got {lookback!r}")
        if not isinstance(self.parameters.get("threshold"), (int, float)):
            raise ValueError(f"threshold must be a number, got {self.parameters.get('threshold')!r}")

    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        return self.generate_signals_batch(data, [self.parameters]).iloc[:, 0]

    def generate_holding_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        held = events_to_positions(self.generate_signals(data), self.ALLOW_LONG, self.ALLOW_SHORT)
        return held.to_frame(name="position")

    def generate_signals_batch(
        self, data: Union[OHLCData, pd.DataFrame], param_combinations: List[Dict[str, float]]
    ) -> pd.DataFrame:
        ohlc = self._ensure_ohlc_data(data)
        log_close = np.log(ohlc.data["Close"].to_numpy(dtype=np.float64))
        codes = np.zeros((log_close.size, len(param_combinations)), dtype=int)
        for column, params in enumerate(param_combinations):
            lookback = int(params["lookback"])
            momentum = np.full(log_close.size, np.nan)
            momentum[lookback:] = log_close[lookback:] - log_close[:-lookback]
            above = momentum > params["threshold"]
            was_above = np.concatenate([[False], above[:-1]])
            codes[above & ~was_above, column] = int(SignalCode.GO_LONG)
            codes[~above & was_above, column] = int(SignalCode.CLOSE)
        return pd.DataFrame(
            codes, index=ohlc.data.index, columns=[f"strategy_{i}" for i in range(len(param_combinations))]
        )


@dataclass(frozen=True)
class PanelL2HistorySpec:
    """Everything one history needs, picklable for a worker process."""

    rho: float
    n_assets: int
    n_obs: int
    data_seed: int
    permutation_seed: int
    n_permutations: int
    alpha: float


@dataclass(frozen=True)
class PanelL2HistoryOutcome:
    """What the production layers concluded on one history."""

    data_seed: int
    observed_statistic: float
    p_value: float
    recommendation: str
    n_valid: int
    grid_size: int
    """Grid columns every Layer 2 replicate re-evaluated (the full grid)."""
    n_admissible: int
    """Panel Layer 1's admissible grid columns on the observed panel."""


@dataclass(frozen=True)
class PanelL2SizeMeasurement:
    """Every history's outcome at one rho, plus the counts a size assertion reads."""

    rho: float
    n_permutations: int
    alpha: float
    outcomes: Tuple[PanelL2HistoryOutcome, ...]

    @property
    def n_sim(self) -> int:
        return len(self.outcomes)

    @property
    def n_reject(self) -> int:
        """Histories panel Layer 2 declared PASS — false positives under N6."""
        return sum(1 for outcome in self.outcomes if outcome.recommendation == "PASS")

    @property
    def n_not_validatable(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.recommendation == "NOT_VALIDATABLE")

    @property
    def min_n_valid(self) -> int:
        return min(outcome.n_valid for outcome in self.outcomes)

    @property
    def min_grid_size(self) -> int:
        return min(outcome.grid_size for outcome in self.outcomes)

    @property
    def min_n_admissible(self) -> int:
        return min(outcome.n_admissible for outcome in self.outcomes)


def run_panel_l2_history(spec: PanelL2HistorySpec) -> PanelL2HistoryOutcome:
    """One N6 history through the production panel Layer 1 and Layer 2."""
    universe = N6PanelOHLCAdapter().build(
        n6_asset_panel(rho=spec.rho, n_assets=spec.n_assets, n_obs=spec.n_obs, seed=spec.data_seed)
    )
    context = LayerExecutionContext(
        data=universe.markets[0],
        strategy_class=PanelMomentumCalibrationStrategy,
        optimizer=None,
        memory_cache={},
        random_state=spec.permutation_seed,
        universe=universe,
        portfolio_config=PortfolioValidationConfig(param_grid=PANEL_CALIBRATION_GRID),
        data_boundaries={
            "total_rows": spec.n_obs,
            "insample_start": 0,
            "insample_end": spec.n_obs,
            "oos_start": spec.n_obs,
            "oos_end": spec.n_obs,
        },
    )
    layer_1 = OptimizationLayer()._execute_layer(context, OptimizationLayerConfig())
    context.memory_cache["layer_1_optimization"] = layer_1
    layer_2 = PermutationLayer()._execute_layer(
        context, PermutationLayerConfig(n_permutations=spec.n_permutations, alpha=spec.alpha)
    )
    return PanelL2HistoryOutcome(
        data_seed=spec.data_seed,
        observed_statistic=layer_2.observed_statistic,
        p_value=layer_2.p_value,
        recommendation=layer_2.recommendation,
        n_valid=layer_2.n_valid,
        grid_size=layer_2.grid_size,
        n_admissible=layer_1.n_admissible,
    )


def measure_panel_l2_size(
    rho: float,
    n_assets: int,
    n_obs: int,
    n_permutations: int,
    alpha: float,
    data_seeds: Sequence[int],
    permutation_seeds: Sequence[int],
    max_workers: Optional[int] = None,
) -> PanelL2SizeMeasurement:
    """Run one history per `(data_seed, permutation_seed)` pair in parallel
    and collect every outcome, in seed order.

    Raises:
        ValueError: if the two seed sequences differ in length.
    """
    if len(data_seeds) != len(permutation_seeds):
        raise ValueError(f"{len(data_seeds)} data seeds but {len(permutation_seeds)} permutation seeds")
    specs = [
        PanelL2HistorySpec(
            rho=rho,
            n_assets=n_assets,
            n_obs=n_obs,
            data_seed=int(data_seed),
            permutation_seed=int(permutation_seed),
            n_permutations=n_permutations,
            alpha=alpha,
        )
        for data_seed, permutation_seed in zip(data_seeds, permutation_seeds)
    ]
    workers = max_workers if max_workers is not None else min(len(specs), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        outcomes = tuple(pool.map(run_panel_l2_history, specs))
    return PanelL2SizeMeasurement(rho=rho, n_permutations=n_permutations, alpha=alpha, outcomes=outcomes)
