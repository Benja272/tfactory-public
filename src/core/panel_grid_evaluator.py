"""Batched Panel L1 grid evaluator (design §1-2).

For each asset, in symbol order: ONE ``resolve_positions_batch`` call
produces every grid column's held positions at once, then ONE
``Backtester._matrix_backtest_core`` call scores every column for that
asset. N core calls total (N = number of assets), never P×N (P = grid
size). The per-asset (T,P) return matrices are then combined column-wise via
the SAME ``aggregate_cross_sectional`` formula ``PanelObjective`` uses
(Contradiction C2), so a single θ evaluated through this batched path is
bit-identical to ``PanelObjective.evaluate(θ)`` (design §2's exact-equality
anchor).

This module imports no validation module — the cache/validation import
cycle documented in ``portfolio_objective.py`` is not touched.
"""

import itertools
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Dict, List, Optional, Sequence, Type

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.backtest import Backtester, align_positions_and_returns
from src.core.cache.algo_registry import register_algo_token
from src.core.optimization import compute_portfolio_min_trades
from src.core.panel_kernel import net_bar_returns, reduce_total_return, to_host, trade_counts
from src.core.portfolio_objective import reject_per_asset_scope
from src.core.portfolio_return_series import aggregate_cross_sectional
from src.core.strategies import ParameterCombinationError, Strategy
from src.preprocessing import MultiMarketOHLC, OHLCData

register_algo_token("panel_grid_evaluator", "v1")


@dataclass(frozen=True)
class PanelParameterGrid:
    """One validated parameter grid for ``PanelGridEvaluator`` (design §2).

    ``combos`` is generated via ``itertools.product`` over ``param_grid``'s
    dict INSERTION order (matches ``optimization.py``'s
    ``_generate_param_combinations``, :248-252) — never sorted, so callers
    control column order through dict construction order.
    """

    strategy_class: Type[Strategy]
    param_grid: Dict[str, List[Any]]
    combos: List[Dict[str, Any]]

    @staticmethod
    def from_param_grid(strategy_class: Type[Strategy], param_grid: Dict[str, List[Any]]) -> "PanelParameterGrid":
        """Build and validate a grid BEFORE any compute (PS1, PEC1).

        Every combo is checked through ``reject_per_asset_scope`` (PS1) and
        through ``strategy_class(combo)`` construction. Every invalid combo
        found is collected into ONE raised ``ParameterCombinationError``
        (index=None — the failure is not tied to a single combo index — with
        every offending combo listed in ``params``) rather than raising on
        the first one, so a caller sees every problem in the grid at once.
        """
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        combos = [dict(zip(keys, combo_values)) for combo_values in itertools.product(*values)]

        invalid_combos = []
        first_cause: Optional[Exception] = None
        for index, combo in enumerate(combos):
            try:
                reject_per_asset_scope(combo)
                strategy_class(combo)
            except Exception as cause:  # noqa: BLE001 - collected, not swallowed (re-raised below)
                invalid_combos.append({"index": index, "params": combo, "error": str(cause)})
                if first_cause is None:
                    first_cause = cause

        if invalid_combos:
            raise ParameterCombinationError(None, {"invalid_combos": invalid_combos}, first_cause)

        return PanelParameterGrid(strategy_class=strategy_class, param_grid=param_grid, combos=combos)


@dataclass(frozen=True)
class PanelGridEvaluation:
    """Result of evaluating a whole ``PanelParameterGrid`` (design §2).

    ``objective_values`` is the log-space portfolio TOTAL_RETURN per grid
    column — ``-inf`` where DG22 gates the column out (Contradiction C1: a
    combo that legitimately never trades, not a crash). ``trade_counts`` is
    the portfolio-wide (summed across assets) trade count per column, the
    SAME quantity DG22 gates on. ``per_asset_trade_counts`` is the (N, P) matrix
    of each asset's own count (symbol order); its column sums ARE ``trade_counts``.
    ``bar_returns`` is the (T, P) per-bar
    cross-sectional log-return matrix ``objective_values`` sums over columns
    of — panel Layer 1's diagnostics (design §3, VT-P1: DSR/N_eff/MBL) need
    the per-bar series, not only its sum, and are computed from this SAME
    matrix rather than re-deriving it.
    """

    grid: PanelParameterGrid
    objective_values: NDArray[np.float64]
    trade_counts: NDArray[np.int64]
    per_asset_trade_counts: NDArray[np.int64]
    bar_returns: NDArray[np.float64]
    min_trades_threshold: int
    n_admissible: int
    n_gated_out: int

    def best_index(self) -> Optional[int]:
        """The ONE grid tie rule (design §3, VDG1), shared by panel Layer 1's
        selection and every Layer 2 replicate: the lowest grid index among
        the maxima of the admissible (finite) columns, or ``None`` when DG22
        gated every column out.

        Raises:
            ValueError: if any objective is NaN — ``np.argmax`` would select
                it as the maximum, silently turning a computation defect into
                a winner.
        """
        if np.isnan(self.objective_values).any():
            raise ValueError(
                f"PanelGridEvaluation has NaN objective values at grid indices "
                f"{np.flatnonzero(np.isnan(self.objective_values)).tolist()}; a NaN is a defect, never a selection."
            )
        if not np.isfinite(self.objective_values).any():
            return None
        return int(np.argmax(self.objective_values))


@dataclass
class PanelGridEvaluator:
    """Evaluates a whole ``PanelParameterGrid`` across all N assets in a
    universe with N core calls total (design §2), sharing DG22's threshold
    formula and the aggregation formula with ``PanelObjective`` so a single θ
    is bit-identical between the two paths.
    """

    strategy_class: Type[Strategy]
    markets: List[OHLCData]
    backtester: Backtester
    weights: Optional[Dict[str, float]] = None

    def evaluate(self, grid: PanelParameterGrid) -> PanelGridEvaluation:
        """Resolve every grid column's positions on ``markets`` and score them."""
        return self.score_grid_positions(grid, self.resolve_grid_positions(grid))

    def resolve_grid_positions(self, grid: PanelParameterGrid) -> List[pd.DataFrame]:
        """Every grid column's held positions, one (T, P) frame per asset in
        symbol order: ONE ``resolve_positions_batch`` call per asset."""
        MultiMarketOHLC.require_aligned_universe(self.markets)
        universe = MultiMarketOHLC(self.markets)
        positions_per_asset: List[pd.DataFrame] = []
        for market in universe:
            strategy = grid.strategy_class(grid.combos[0])
            positions_per_asset.append(
                strategy.resolve_positions_batch(
                    market, grid.combos, allow_long=strategy.ALLOW_LONG, allow_short=strategy.ALLOW_SHORT
                )
            )
        return positions_per_asset

    def score_grid_positions(
        self, grid: PanelParameterGrid, positions_per_asset: List[pd.DataFrame]
    ) -> PanelGridEvaluation:
        """Score already-resolved (T, P) positions against ``markets`` on the CPU:
        the kernel per asset, the shared aggregation, then DG22 on the portfolio-wide
        trade count of each column. Always numpy: selection (panel Layer 1, every
        Layer 3 window) never reaches the device dispatch (design §7, E.12/E.13).
        """
        return score_replicate_batch(grid, [self], [positions_per_asset], np)[0]


@dataclass(frozen=True)
class _HostPanel:
    """One replicate's aligned host arrays, ready for the kernel."""

    positions: NDArray[np.int8]  # (N, T, P)
    log_returns: NDArray[np.float64]  # (N, T)
    weights: NDArray[np.float64]  # (N,)
    cost_per_unit: float
    min_trades_threshold: int


def _host_panel(evaluator: PanelGridEvaluator, n_combos: int, positions_per_asset: List[pd.DataFrame]) -> _HostPanel:
    """Validate and align one replicate (the engine's alignment rule per asset).

    Raises:
        ValueError: if the positions do not cover exactly the markets' calendar, one
            frame per asset with one column per combo, or hold a value outside
            {-1, 0, 1} (positions travel as int8, a lossy cast is refused).
    """
    MultiMarketOHLC.require_aligned_universe(evaluator.markets)
    universe = MultiMarketOHLC(evaluator.markets)
    if len(positions_per_asset) != len(universe):
        raise ValueError(f"{len(positions_per_asset)} position frames for {len(universe)} assets")

    resolved_weights = evaluator.weights or {symbol: 1.0 / len(universe) for symbol in universe.symbols}
    aligned_positions: List[NDArray[np.int8]] = []
    aligned_returns: List[NDArray[np.float64]] = []
    for market, positions_matrix in zip(universe, positions_per_asset):
        if not positions_matrix.index.equals(market.data.index) or positions_matrix.shape[1] != n_combos:
            raise ValueError(
                f"Positions for {market.symbol!r} have shape {positions_matrix.shape}; expected "
                f"({len(market.data.index)}, {n_combos}) on the market's own calendar."
            )
        positions_frame, log_returns = align_positions_and_returns(positions_matrix, market.compute_log_returns())
        values = positions_frame.to_numpy()
        if not np.isin(values, (-1, 0, 1)).all():
            raise ValueError(
                f"Positions for {market.symbol!r} hold values outside {{-1, 0, 1}}; the panel kernel carries "
                "positions as int8 and refuses a lossy cast."
            )
        aligned_positions.append(values.astype(np.int8))
        aligned_returns.append(log_returns.to_numpy(dtype=np.float64))

    return _HostPanel(
        positions=np.stack(aligned_positions),
        log_returns=np.stack(aligned_returns),
        weights=np.array([resolved_weights[symbol] for symbol in universe.symbols], dtype=np.float64),
        cost_per_unit=evaluator.backtester.cost_per_position_unit(),
        min_trades_threshold=max(2, compute_portfolio_min_trades(evaluator.markets)),
    )


def score_replicate_batch(
    grid: PanelParameterGrid,
    evaluators: Sequence[PanelGridEvaluator],
    positions: Sequence[List[pd.DataFrame]],
    xp: ModuleType,
) -> List[PanelGridEvaluation]:
    """Score C replicates of one panel in ONE kernel pass on ``xp`` (design §7).

    Replicate c is ``evaluators[c]``'s markets with ``positions[c]`` (one (T, P) frame
    per asset). Positions travel as int8 on a leading replicate axis, every
    accumulation is float64, and the results come back to the host, where DG22 gates
    each column exactly as ``score_grid_positions`` does (the CPU path IS this
    function with ``xp=numpy`` and C = 1).

    Raises:
        ValueError: if the replicates disagree on cost, weights or aligned shape (they
            cannot share one kernel pass), plus every ``_host_panel`` refusal.
    """
    n_combos = len(grid.combos)
    panels = [_host_panel(evaluator, n_combos, frames) for evaluator, frames in zip(evaluators, positions)]
    reference = panels[0]
    for panel in panels[1:]:
        if panel.cost_per_unit != reference.cost_per_unit:
            raise ValueError("Replicates in one batch must share the backtester's cost per position unit.")
        if not np.array_equal(panel.weights, reference.weights) or panel.positions.shape != reference.positions.shape:
            raise ValueError("Replicates in one batch must share weights and the aligned (N, T, P) shape.")

    device_positions = xp.asarray(np.stack([panel.positions for panel in panels]))  # (C, N, T, P) int8
    device_returns = xp.asarray(np.stack([panel.log_returns for panel in panels]))  # (C, N, T)
    per_asset_net_returns = []
    device_trade_counts = xp.zeros((len(panels), n_combos), dtype=xp.int64)
    per_asset_device_counts = []
    for asset_idx in range(reference.positions.shape[0]):
        bars = net_bar_returns(
            xp, device_positions[:, asset_idx], device_returns[:, asset_idx], reference.cost_per_unit
        )
        per_asset_net_returns.append(bars.net_returns)
        asset_counts = trade_counts(xp, bars.held_positions)
        per_asset_device_counts.append(asset_counts)
        device_trade_counts = device_trade_counts + asset_counts
    aggregated = aggregate_cross_sectional(per_asset_net_returns, reference.weights, xp=xp)
    raw_objective_values = to_host(xp, reduce_total_return(xp, aggregated))
    bar_returns = to_host(xp, aggregated)
    trade_counts_total = to_host(xp, device_trade_counts)
    per_asset_counts = to_host(xp, xp.stack(per_asset_device_counts, axis=1))  # (C, N, P)

    evaluations: List[PanelGridEvaluation] = []
    for replicate_idx, panel in enumerate(panels):
        admissible_mask = trade_counts_total[replicate_idx] >= panel.min_trades_threshold
        evaluations.append(
            PanelGridEvaluation(
                grid=grid,
                objective_values=np.where(admissible_mask, raw_objective_values[replicate_idx], -np.inf),
                trade_counts=trade_counts_total[replicate_idx],
                per_asset_trade_counts=per_asset_counts[replicate_idx],
                bar_returns=bar_returns[replicate_idx],
                min_trades_threshold=panel.min_trades_threshold,
                n_admissible=int(np.sum(admissible_mask)),
                n_gated_out=int(np.sum(~admissible_mask)),
            )
        )
    return evaluations
