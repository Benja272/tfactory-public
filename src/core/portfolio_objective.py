"""Portfolio-wide min-trades gate (DG22) with global-only parameter intake (PS1/PS2).

``PanelObjective`` evaluates ONE parameter set across every asset in a
universe, routing through the EXISTING execution seam
(``Strategy.resolve_universe_positions`` + ``Backtester.run_portfolio_backtest``
+ ``PortfolioReturnSeriesProducer``) — no new P&L math, no new aggregation,
and (C3) no double-gating: this class calls ``run_portfolio_backtest``
directly rather than the single-asset vectorized optimizer, so the
single-asset ``min_trades_for_metric`` filter in ``optimization.py`` is never
in the per-asset call path to begin with — there is no inner gate here to
fire a second time.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Type

import numpy as np

from src.core.backtest import Backtester
from src.core.cache.algo_registry import register_algo_token
from src.core.portfolio_return_series import PortfolioReturnSeriesProducer
from src.core.return_series import ReturnSeriesKind
from src.core.strategies import Strategy
from src.preprocessing import MultiMarketOHLC, OHLCData

register_algo_token("portfolio_objective", "v1")


@dataclass
class PanelObjectiveResult:
    """One parameter set's evaluation across the whole universe (DG22)."""

    params: Dict[str, Any]
    per_asset_n_trades: Dict[str, int]
    total_n_trades: int
    min_trades_threshold: int
    passes_min_trades_gate: bool
    # ALL_BARS sum (portfolio total log return). -inf when the gate fails,
    # mirroring the single-asset convention (optimization.py's "no trades"
    # branch) rather than reporting a metric nothing may act on.
    portfolio_total_return: float


def reject_per_asset_scope(params: Dict[str, Any]) -> None:
    """PS1: an asset-specific parameter override must never reach a per-asset call.

    Only flat, global parameters are accepted — a nested/per-asset-keyed
    structure (e.g. ``{"lookback": {"AAPL": 10, "MSFT": 20}}``) is rejected
    BEFORE any per-asset scope is constructed.

    Public (design §2, B1.11) so the batched Panel L1 grid path
    (``panel_grid_evaluator.py``) enforces the SAME rejection at
    ``PanelParameterGrid.from_param_grid`` construction, not only on single
    ``PanelObjective.evaluate`` calls (parameter-scope-declaration delta,
    "Batched grid also rejects per-asset overrides").
    """
    for name, value in params.items():
        if isinstance(value, dict):
            raise ValueError(
                f"PanelObjective accepts only flat, global parameters — parameter {name!r} "
                f"carries a nested/per-asset structure ({value!r}). Per-asset parameter "
                "scope is not supported (PS1)."
            )


class PanelObjective:
    """Evaluates one parameter set across all N assets in a universe (design §4)."""

    def __init__(
        self,
        strategy_class: Type[Strategy],
        markets: List[OHLCData],
        backtester: Backtester,
        min_trades_for_metric: int,
        weights: Optional[Dict[str, float]] = None,
    ):
        self.strategy_class = strategy_class
        self.markets = markets
        self.backtester = backtester
        self.min_trades_for_metric = min_trades_for_metric
        self.weights = weights

    def evaluate(self, params: Dict[str, Any]) -> PanelObjectiveResult:
        """Run one parameter set through the whole universe and apply DG22."""
        reject_per_asset_scope(params)

        # PS2: the SAME global params dict reaches every asset unchanged —
        # any per-asset numeric difference (e.g. an ATR-derived lookback)
        # comes from the strategy's own indicator math on that asset's own
        # price data, never from a per-asset override constructed here.
        strategy = self.strategy_class(params)
        MultiMarketOHLC.require_aligned_universe(self.markets)
        universe = MultiMarketOHLC(self.markets)
        panel_positions = strategy.resolve_universe_positions(
            universe, allow_long=strategy.ALLOW_LONG, allow_short=strategy.ALLOW_SHORT
        )
        portfolio_result = self.backtester.run_portfolio_backtest(panel_positions, self.markets)

        per_asset_n_trades = {
            symbol: bt.extract_trades([0])[0].num_trades
            for symbol, bt in portfolio_result.per_asset_backtesters.items()
        }
        total_n_trades = sum(per_asset_n_trades.values())
        # DG22: applied ONCE on the portfolio-wide PER_TRADE count — never per asset.
        threshold = max(2, self.min_trades_for_metric)
        passes_gate = total_n_trades >= threshold

        if passes_gate:
            all_bars = PortfolioReturnSeriesProducer.from_panel(
                portfolio_result.per_asset_backtesters, self.weights, ReturnSeriesKind.ALL_BARS
            )
            portfolio_total_return = float(np.sum(all_bars.values))
        else:
            portfolio_total_return = float(-np.inf)

        return PanelObjectiveResult(
            params=params,
            per_asset_n_trades=per_asset_n_trades,
            total_n_trades=total_n_trades,
            min_trades_threshold=threshold,
            passes_min_trades_gate=passes_gate,
            portfolio_total_return=portfolio_total_return,
        )
