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
from typing import Any, Dict, List, Optional, Type

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..preprocessing import MultiMarketOHLC, OHLCData
from .backtest import Backtester
from .cache.algo_registry import register_algo_token
from .optimization import compute_portfolio_min_trades
from .portfolio_objective import reject_per_asset_scope
from .portfolio_return_series import aggregate_cross_sectional
from .strategies import ParameterCombinationError, Strategy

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
    SAME quantity DG22 gates on. ``bar_returns`` is the (T, P) per-bar
    cross-sectional log-return matrix ``objective_values`` sums over columns
    of — panel Layer 1's diagnostics (design §3, VT-P1: DSR/N_eff/MBL) need
    the per-bar series, not only its sum, and are computed from this SAME
    matrix rather than re-deriving it.
    """

    grid: PanelParameterGrid
    objective_values: NDArray[np.float64]
    trade_counts: NDArray[np.int64]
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
        """Score already-resolved (T, P) positions against ``markets``: ONE
        core call per asset, the shared aggregation, then DG22 on the
        portfolio-wide trade count of each column.

        Raises:
            ValueError: if the positions do not cover exactly the markets'
                calendar, one frame per asset with one column per combo.
        """
        MultiMarketOHLC.require_aligned_universe(self.markets)
        universe = MultiMarketOHLC(self.markets)
        n_combos = len(grid.combos)
        if len(positions_per_asset) != len(universe):
            raise ValueError(f"{len(positions_per_asset)} position frames for {len(universe)} assets")

        resolved_weights = self.weights or {symbol: 1.0 / len(universe) for symbol in universe.symbols}
        weight_vector = np.array([resolved_weights[symbol] for symbol in universe.symbols])

        per_asset_log_returns: List[NDArray[np.float64]] = []
        trade_counts_total = np.zeros(n_combos, dtype=np.int64)

        for market, positions_matrix in zip(universe, positions_per_asset):
            if not positions_matrix.index.equals(market.data.index) or positions_matrix.shape[1] != n_combos:
                raise ValueError(
                    f"Positions for {market.symbol!r} have shape {positions_matrix.shape}; expected "
                    f"({len(market.data.index)}, {n_combos}) on the market's own calendar."
                )
            log_returns = market.compute_log_returns()
            self.backtester._matrix_backtest_core(
                positions_matrix, log_returns, signals_are_events=False, allow_long=True, allow_short=True
            )
            per_asset_log_returns.append(self.backtester.net_bar_returns_matrix())
            trade_counts_total = trade_counts_total + self.backtester.trade_counts()

        aggregated = aggregate_cross_sectional(per_asset_log_returns, weight_vector)
        raw_objective_values = np.sum(aggregated, axis=0)

        min_trades_threshold = max(2, compute_portfolio_min_trades(self.markets))
        admissible_mask = trade_counts_total >= min_trades_threshold
        objective_values = np.where(admissible_mask, raw_objective_values, -np.inf)

        return PanelGridEvaluation(
            grid=grid,
            objective_values=objective_values,
            trade_counts=trade_counts_total,
            bar_returns=aggregated,
            min_trades_threshold=min_trades_threshold,
            n_admissible=int(np.sum(admissible_mask)),
            n_gated_out=int(np.sum(~admissible_mask)),
        )
