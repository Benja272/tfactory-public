"""Panel optimizer size study (SC-P1): panel Layer 1 -> Layer 2 run through the
PRODUCTION layers on no-edge N6 panels.

One history = one `n6_asset_panel` sample, built into a `MultiMarketOHLC` by
`N6PanelOHLCAdapter`, searched by the real panel Layer 1 (`OptimizationLayer`)
over `PANEL_CALIBRATION_GRID`, then tested by the real panel Layer 2
(`PermutationLayer`), whose every replicate re-runs that full grid. Nothing
here re-implements a layer: the study only builds contexts and counts
verdicts.

The full-pipeline study (Slice D, SC-P1 final gate) extends one history to
Layers 1 -> 4: Layers 1 and 2 on the in-sample span, then the real panel
Layer 3 re-selecting θ̂_w on every walk-forward window's TRAIN span through
`PanelGridEvaluator`, then the real panel Layer 4 testing the pooled OOS stream
conditional on those selections. Its power design replaces N6's i.i.d. common
factor by an AR(1) one (`common_factor_momentum_panel`), a timing edge that a
within-window permutation destroys.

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
from numpy.typing import NDArray
from scipy.signal import lfilter

from src.core.signal_conversion import SignalCode, events_to_positions
from src.core.strategies import Strategy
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
from src.preprocessing import MultiMarketOHLC, OHLCData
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


def common_factor_momentum_panel(
    rho: float, phi: float, n_assets: int, n_obs: int, seed: int, sigma: float = 0.01
) -> NDArray[np.float64]:
    """Known-edge panel for power (D.32): N6's equicorrelated construction
    `sigma * (sqrt(rho) * common + sqrt(1 - rho) * idiosyncratic)` with the
    common factor an AR(1) of coefficient `phi`, unit stationary variance,
    started from its stationary law. Every asset keeps variance `sigma**2` and
    pairwise correlation `rho`, and gains lag-1 autocorrelation `rho * phi`: a
    timing edge a momentum rule can harvest and a within-window permutation
    destroys. `phi = 0` is distributionally N6, but the size study uses
    `n6_asset_panel` itself.

    Raises:
        ValueError: if `phi` is outside (-1, 1) or `rho` outside [0, 1).
    """
    if not -1.0 < phi < 1.0:
        raise ValueError(f"phi must lie in (-1, 1) for a stationary common factor, got {phi}")
    if not 0.0 <= rho < 1.0:
        raise ValueError(f"rho must lie in [0, 1), got {rho}")
    rng = np.random.default_rng(seed)
    innovations = rng.normal(0.0, 1.0, size=n_obs)
    idiosyncratic = rng.normal(0.0, 1.0, size=(n_obs, n_assets))
    innovation_loading = np.sqrt(1.0 - phi**2)
    common = lfilter([innovation_loading], [1.0, -phi], innovations, zi=[(1.0 - innovation_loading) * innovations[0]])[
        0
    ]
    return sigma * (np.sqrt(rho) * common[:, None] + np.sqrt(1.0 - rho) * idiosyncratic)


@dataclass(frozen=True)
class PanelPipelineHistorySpec:
    """One full-pipeline history, picklable for a worker process.

    Layers 1-2 run on bars `[0, insample_end)`; Layer 3 plans INCREMENTAL
    windows of `train_size`/`step_size`/`min_oos_size` over the whole panel.
    `common_factor_phi = 0` draws the N6 null panel itself.
    """

    rho: float
    common_factor_phi: float
    n_assets: int
    n_obs: int
    insample_end: int
    train_size: int
    step_size: int
    min_oos_size: int
    warmup_bars: int
    data_seed: int
    permutation_seed: int
    n_permutations: int
    alpha: float


@dataclass(frozen=True)
class PanelPipelineHistoryOutcome:
    """What the production Layers 1-4 concluded on one history."""

    data_seed: int
    l1_n_admissible: int
    l2_p_value: float
    l2_recommendation: str
    l2_n_valid: int
    l2_n_invalid: int
    l2_grid_size: int
    n_windows: int
    n_windows_admitted: int
    window_grid_indices: Tuple[Optional[int], ...]
    """Each window's θ̂_w as a grid index (None: not admitted), window order."""
    l3_pooled_oos_total_return: float
    l4_observed_statistic: Optional[float]
    l4_p_value: Optional[float]
    l4_verdict: str
    l4_n_valid: int
    l4_n_attempted: int


@dataclass(frozen=True)
class PanelPipelineMeasurement:
    """Every history's outcome, plus the counts the size and power reads use."""

    outcomes: Tuple[PanelPipelineHistoryOutcome, ...]

    @property
    def n_sim(self) -> int:
        return len(self.outcomes)

    @property
    def n_l2_reject(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.l2_recommendation == "PASS")

    @property
    def n_l4_reject(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.l4_verdict == "PASS")

    @property
    def n_l2_not_validatable(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.l2_recommendation == "NOT_VALIDATABLE")

    @property
    def n_l4_not_validatable(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.l4_verdict == "NOT_VALIDATABLE")

    @property
    def min_l2_grid_size(self) -> int:
        return min(outcome.l2_grid_size for outcome in self.outcomes)

    def summary(self) -> str:
        """One line of the counts a reader needs to judge the measurement."""
        admitted = [outcome.n_windows_admitted for outcome in self.outcomes]
        distinct = [len(set(outcome.window_grid_indices) - {None}) for outcome in self.outcomes]
        return (
            f"L2 {self.n_l2_reject}/{self.n_sim} rejected ({self.n_l2_not_validatable} NOT_VALIDATABLE, "
            f"min n_valid={min(o.l2_n_valid for o in self.outcomes)}, grid={self.min_l2_grid_size}); "
            f"L4 {self.n_l4_reject}/{self.n_sim} rejected ({self.n_l4_not_validatable} NOT_VALIDATABLE, "
            f"min n_valid={min(o.l4_n_valid for o in self.outcomes)}); windows admitted "
            f"min={min(admitted)}/{self.outcomes[0].n_windows}; mean distinct θ̂_w per history="
            f"{np.mean(distinct):.2f}"
        )


def pipeline_universe(spec: PanelPipelineHistorySpec) -> MultiMarketOHLC:
    """The history's panel: N6 itself when `common_factor_phi == 0`, else the
    common-factor momentum design, both through the same OHLC adapter."""
    if spec.common_factor_phi == 0.0:
        values = n6_asset_panel(rho=spec.rho, n_assets=spec.n_assets, n_obs=spec.n_obs, seed=spec.data_seed).values
    else:
        values = common_factor_momentum_panel(
            rho=spec.rho, phi=spec.common_factor_phi, n_assets=spec.n_assets, n_obs=spec.n_obs, seed=spec.data_seed
        )
    return N6PanelOHLCAdapter().build_from_log_returns(values)


def run_panel_pipeline_history(spec: PanelPipelineHistorySpec) -> PanelPipelineHistoryOutcome:
    """One history through the production panel Layers 1 -> 4, in order, on
    one shared context: Layer 2 reads Layer 1; Layers 3-4 never read either."""
    universe = pipeline_universe(spec)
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
            "insample_end": spec.insample_end,
            "oos_start": spec.insample_end,
            "oos_end": spec.n_obs,
        },
    )
    layer_1 = OptimizationLayer()._execute_layer(context, OptimizationLayerConfig())
    context.memory_cache["layer_1_optimization"] = layer_1
    layer_2 = PermutationLayer()._execute_layer(
        context, PermutationLayerConfig(n_permutations=spec.n_permutations, alpha=spec.alpha)
    )
    layer_3 = WalkForwardLayer()._execute_layer(
        context,
        WalkForwardLayerConfig(
            train_size=spec.train_size,
            step_size=spec.step_size,
            min_oos_size=spec.min_oos_size,
            warmup_bars=spec.warmup_bars,
            window_type=WindowType.INCREMENTAL,
            enable_causality_check=True,
            enable_bootstrap_test=False,
        ),
    )
    layer_4 = WFPermutationLayer()._execute_layer(
        context, WFPermutationLayerConfig(n_permutations=spec.n_permutations, alpha=spec.alpha)
    )
    selections = context.memory_cache["_panel_window_selections"]
    verdict = layer_4.verdict
    return PanelPipelineHistoryOutcome(
        data_seed=spec.data_seed,
        l1_n_admissible=layer_1.n_admissible,
        l2_p_value=layer_2.p_value,
        l2_recommendation=layer_2.recommendation,
        l2_n_valid=layer_2.n_valid,
        l2_n_invalid=layer_2.n_invalid,
        l2_grid_size=layer_2.grid_size,
        n_windows=layer_3.n_windows,
        n_windows_admitted=sum(1 for selection in selections.values() if selection.admitted),
        window_grid_indices=tuple(selections[period_idx].grid_index for period_idx in sorted(selections)),
        l3_pooled_oos_total_return=layer_3.pooled_oos_total_return,
        l4_observed_statistic=verdict.observed_statistic,
        l4_p_value=verdict.p_value,
        l4_verdict=verdict.verdict.value,
        l4_n_valid=verdict.n_valid_replicates,
        l4_n_attempted=verdict.n_attempted_replicates,
    )


def measure_panel_pipeline(
    specs: Sequence[PanelPipelineHistorySpec], max_workers: Optional[int] = None
) -> PanelPipelineMeasurement:
    """Run every history in parallel and collect the outcomes in spec order."""
    workers = max_workers if max_workers is not None else min(len(specs), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        outcomes = tuple(pool.map(run_panel_pipeline_history, specs))
    return PanelPipelineMeasurement(outcomes=outcomes)
