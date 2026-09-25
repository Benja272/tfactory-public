"""
Matrix-Based Backtesting Module

High-performance matrix backtesting engine using pure numpy vectorized operations.
All inputs are treated as log returns, not raw prices.
Commission costs are calculated based on estimated trade size as percentage of initial capital.

Key Features:
- Pure matrix operations: returns_vector * signals_matrix
- No loops over strategies for maximum performance
- Modular trade extraction for detailed analysis on-demand
- Simplified BacktestResult objects for fast processing
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..preprocessing import MultiMarketOHLC, OHLCData
from .cache.algo_registry import register_algo_token

# Removed align_signals_and_prices import - no longer needed
from .result_types.backtest_results import (
    BacktestResult,
    DetailedTradeAnalysis,
    PanelPositions,
    PortfolioBacktestResult,
    Trade,
)
from .result_types.matrix_backtest_cache import MatrixBacktestCache
from .signal_conversion import events_to_positions

# Note: vectorbt import will be added when the package is installed
# import vectorbt as vbt

# D3: registers the engine's execution-contract token so the persistent cache
# invalidates cleanly (fingerprint.py hashes this into config_hash). Bump the
# version string whenever the engine's position/return semantics change.
register_algo_token("execution_contract", "contract_a_v1")


class Backtester:
    """Matrix-based backtesting engine for high-performance strategy evaluation"""

    def __init__(
        self,
        initial_capital: float = 10000.0,
        estimated_trade_size_pct: float = 0.10,  # 10% of capital per trade
        slippage: float = 0.001,
        commission: float = 0.001,
        commission_type: str = "percentage",
        fixed_cost_per_trade: float = 5.0,
        dynamic_stepping: bool = False,
    ):
        """
        Initialize the Backtester with enhanced cost modeling.

        Args:
            initial_capital: Starting capital amount
            estimated_trade_size_pct: Estimated trade size as percentage of capital (for commission calculation)
            slippage: Slippage percentage per trade side
            commission: Commission rate (percentage) or fixed cost per trade
            commission_type: 'percentage' or 'fixed'
            fixed_cost_per_trade: Fixed dollar cost per trade (if commission_type='fixed')
            dynamic_stepping: Enable dynamic position stepping for OOS evaluation
        """
        self.initial_capital = initial_capital
        self.estimated_trade_size_pct = estimated_trade_size_pct
        self.slippage = slippage
        self.commission = commission
        self.commission_type = commission_type
        self.fixed_cost_per_trade = fixed_cost_per_trade
        self.dynamic_stepping = dynamic_stepping

    def _calculate_commission_cost_percentage(self) -> float:
        """
        Calculate commission cost as percentage of trade return to subtract

        Uses estimated trade size to determine what percentage of each trade
        is lost to commissions.

        Returns:
            Commission cost as percentage to subtract from log returns
        """
        # Estimated trade value
        estimated_trade_value = self.initial_capital * self.estimated_trade_size_pct

        if self.commission_type == "percentage":
            # Commission = commission_rate * trade_value
            # Percentage of trade lost = commission_rate (NOT multiplied by trade value!)
            return self.commission
        elif self.commission_type == "fixed":
            # Commission = fixed_cost_per_trade
            # Percentage of trade lost = fixed_cost / trade_value
            if estimated_trade_value > 0:
                return self.fixed_cost_per_trade / estimated_trade_value
            else:
                return 0.0
        else:
            raise ValueError(f"Unknown commission_type: {self.commission_type}")

    def run_backtest(
        self,
        signals: pd.DataFrame,
        log_returns: pd.Series,
        slippage: Optional[float] = None,
        commission: Optional[float] = None,
        commission_type: Optional[str] = None,
        signals_are_events: bool = True,
        allow_long: bool = True,
        allow_short: bool = False,
    ) -> List[BacktestResult]:
        """
        Matrix-based backtesting with pure vectorized operations.

        This method processes all strategies simultaneously using matrix operations
        for maximum performance. Strategies generate DataFrame signals using their
        generate_signals_batch() method.

        Args:
            signals: DataFrame of trading signals (columns=strategies, rows=dates).
                    When signals_are_events=True (default): values are SignalCode events
                    (1=GO_LONG, -1=GO_SHORT, 2=CLOSE, 0=NO_ACTION) that are converted
                    to held positions {-1, 0, 1} before backtesting.
                    When signals_are_events=False: values are already held positions
                    {-1, 0, 1} and conversion is skipped.
            log_returns: Log return series for the asset.
            slippage: Override default slippage (applied only at position transitions).
            commission: Override default commission.
            commission_type: Override default commission type.
            signals_are_events: If True (default), convert sparse event signals to
                    dense held positions via events_to_positions() before backtesting.
                    Pass False when signals are already held positions (e.g. from
                    strategy.resolve_positions() or existing position arrays).
            allow_long: When signals_are_events=True, permit GO_LONG events to open
                    long positions. Default True.
            allow_short: When signals_are_events=True, permit GO_SHORT events to open
                    short positions. Default False (long-only).

        Returns:
            List[BacktestResult] - one result per strategy (column).

        Usage Examples:
            # Event-based signals (default) — GO_LONG/CLOSE sparse events
            signals_df = strategy.generate_signals(data)
            result = backtester.run_backtest(signals_df, log_returns)[0]

            # Pre-formed held positions — skip event conversion
            positions_df = strategy.resolve_positions(data, allow_long=True, allow_short=False)
            result = backtester.run_backtest(positions_df, log_returns,
                                             signals_are_events=False)[0]
        """
        return self._matrix_backtest_core(
            signals,
            log_returns,
            slippage,
            commission,
            commission_type,
            signals_are_events=signals_are_events,
            allow_long=allow_long,
            allow_short=allow_short,
        )

    def run_portfolio_backtest(
        self,
        panel_positions: PanelPositions,
        markets: List[OHLCData],
        slippage: Optional[float] = None,
        commission: Optional[float] = None,
        commission_type: Optional[str] = None,
        as_of_date: Optional[pd.Timestamp] = None,
    ) -> PortfolioBacktestResult:
        """
        Non-regressing sibling to ``run_backtest`` over a universe of markets (SE2):
        N INDEPENDENT calls into the EXISTING ``_matrix_backtest_core``, one per
        asset, each on its own ``Backtester`` clone (own ``_matrix_cache``, read
        per asset by ``ReturnSeriesProducer``/``PortfolioReturnSeriesProducer``).
        No new P&L math.

        ``markets`` is a RAW per-asset list (not a pre-built ``MultiMarketOHLC``)
        so this call raises the explicit C4 alignment diagnostic
        (``MultiMarketOHLC.require_aligned_universe``) before any panel is built —
        never a silent intersection, never forward-fill (SE3). ``as_of_date``
        defaults to the panel's last shared timestamp.
        """
        MultiMarketOHLC.require_aligned_universe(markets)
        universe = MultiMarketOHLC(markets)
        declared_symbols = list(universe.symbols)
        resolved_as_of_date = as_of_date if as_of_date is not None else universe.index[-1]

        per_asset_backtesters: Dict[str, Backtester] = {}
        per_asset_results: Dict[str, BacktestResult] = {}
        for market in universe:
            asset_backtester = Backtester(
                initial_capital=self.initial_capital,
                estimated_trade_size_pct=self.estimated_trade_size_pct,
                slippage=self.slippage,
                commission=self.commission,
                commission_type=self.commission_type,
                fixed_cost_per_trade=self.fixed_cost_per_trade,
                dynamic_stepping=self.dynamic_stepping,
            )
            positions = panel_positions[market.symbol]
            log_returns = market.compute_log_returns()
            [result] = asset_backtester._matrix_backtest_core(
                positions.to_frame(name=market.symbol),
                log_returns,
                slippage,
                commission,
                commission_type,
                signals_are_events=False,
                allow_long=True,
                allow_short=True,
            )
            per_asset_backtesters[market.symbol] = asset_backtester
            per_asset_results[market.symbol] = result

        return PortfolioBacktestResult(
            symbols=declared_symbols,
            as_of_date=resolved_as_of_date,
            per_asset_backtesters=per_asset_backtesters,
            per_asset_results=per_asset_results,
        )

    def _matrix_backtest_core(
        self,
        signals_df: pd.DataFrame,
        log_returns: pd.Series,
        slippage: Optional[float] = None,
        commission: Optional[float] = None,
        commission_type: Optional[str] = None,
        signals_are_events: bool = True,
        allow_long: bool = True,
        allow_short: bool = False,
    ) -> List[BacktestResult]:
        """
        Pure matrix multiplication approach - no loops over strategies.

        Matrix operations:
        1. (optional) Convert event signals to held positions via events_to_positions()
        2. returns_matrix = returns_vector * positions_matrix  (direct multiplication)
        3. Apply costs only at position transitions (entry/exit/reversal)
        4. Sum returns per strategy to get total performance
        """
        # Use instance defaults if not provided
        slippage = slippage if slippage is not None else self.slippage
        commission = commission if commission is not None else self.commission
        commission_type = commission_type if commission_type is not None else self.commission_type

        # Ensure signals are always a DataFrame (handle Series input from generate_signals)
        if isinstance(signals_df, pd.Series):
            signals_df = signals_df.to_frame(name="strategy_0")

        # Align signals and returns to common index
        common_index = signals_df.index.intersection(log_returns.index)
        if len(common_index) == 0:
            raise ValueError("No common dates found between signals and log returns")

        aligned_signals = signals_df.loc[common_index].sort_index()
        aligned_returns = log_returns.loc[common_index].sort_index()

        # Convert sparse event signals to dense held positions if needed
        if signals_are_events:
            aligned_signals = events_to_positions(aligned_signals, allow_long, allow_short)

        # Convert to numpy arrays for matrix operations
        decided_positions = aligned_signals.values.astype(np.float64)  # (n_periods, n_strategies)
        returns_vector = aligned_returns.values.astype(np.float64)  # (n_periods,)

        # --- Contract A execution shift (D1) ---------------------------------------------
        # A signal/position decided using information up to bar t executes from bar t+1.
        # This is the SINGLE place in the engine the shift is applied — it lands here,
        # after the optional events_to_positions() conversion above and BEFORE the
        # transition/cost computation below, so both signals_are_events paths (True and
        # False) are covered by the same shift. Bar 0 starts flat (no prior information).
        signals_matrix = np.vstack(
            [np.zeros((1, decided_positions.shape[1])), decided_positions[:-1, :]]
        )  # (n_periods, n_strategies) — the position actually HELD during each bar

        # Calculate commission cost percentage
        commission_cost_pct = self._calculate_commission_cost_percentage()

        # Matrix multiplication: returns * positions for all strategies simultaneously
        returns_matrix = returns_vector.reshape(-1, 1) * signals_matrix  # (n_periods, n_strategies)

        # Apply costs at position transitions only (entry/exit/reversal) - vectorized
        # prev[0] is 0 (start flat), prev[i] = signals_matrix[i-1] for i > 0.
        # Costs are charged on the bar the (already-shifted) position actually changes.
        prev = np.vstack([np.zeros((1, signals_matrix.shape[1])), signals_matrix[:-1, :]])
        transition_mask = signals_matrix != prev  # True where position changed (used for reporting)
        # Cost magnitude: 1× for entry/exit (0→±1 or ±1→0), 2× for direct reversal (±1→∓1).
        # np.abs(signals_matrix - prev) gives exactly this: |1-0|=1, |-1-1|=2, |0-1|=1, etc.
        cost_matrix = np.abs(signals_matrix - prev) * (slippage + commission_cost_pct)

        # Net returns matrix
        net_returns_matrix = returns_matrix - cost_matrix

        # Sum returns per strategy (column-wise sum)
        strategy_total_returns = np.sum(net_returns_matrix, axis=0)  # (n_strategies,)

        # Store matrix results for efficient trade extraction
        self._matrix_cache = MatrixBacktestCache(
            net_returns_matrix=net_returns_matrix,
            signals_matrix=signals_matrix,
            aligned_index=aligned_signals.index,
            slippage=slippage,
            commission_cost_pct=commission_cost_pct,
            commission_type=commission_type,
        )

        # Create results - fast and clean, no trade extraction
        results = []
        for i, total_return in enumerate(strategy_total_returns):
            num_transitions = int(np.sum(transition_mask[:, i]))  # Count of position changes
            total_commission = float(np.sum(cost_matrix[:, i]))
            total_slippage = float(num_transitions * slippage)

            results.append(
                BacktestResult(
                    total_return=float(total_return),
                    total_commission_costs=total_commission,
                    total_slippage_costs=total_slippage,
                    commission_cost_per_trade_pct=commission_cost_pct,
                    slippage_cost_per_trade=slippage,
                    commission_type=commission_type,
                    pl_array=np.array([float(total_return)]) if total_return != 0 else np.array([]),
                )
            )

        return results

    def net_bar_returns(self, strategy_idx: int) -> np.ndarray:
        """
        Public D2 accessor: per-bar net returns (already shift-corrected per
        Contract A / D1, net of transition costs) for one strategy from the
        most recent run_backtest() call.

        This is the SINGLE producer of bar-level net returns — callers that
        need a bar-by-bar strategy return series (e.g. the walk-forward
        pooled OOS bar cache, and later the ReturnSeriesProducer's ALL_BARS
        kind) MUST read this accessor instead of recomputing
        ``position * log_return - cost`` by hand. A second, independently
        maintained copy of this formula is a second place it can drift out
        of sync with the engine (C2).

        Args:
            strategy_idx: Column index into the last backtest's strategies.

        Returns:
            1-D array of length n_periods with the net (cost-adjusted) return
            per bar, aligned to the last backtest's ``_matrix_cache.aligned_index``.
        """
        if not hasattr(self, "_matrix_cache") or not self._matrix_cache.is_valid_for_extraction():
            raise ValueError("Must run run_backtest() first to cache matrix results")
        return self._matrix_cache.net_returns_matrix[:, strategy_idx]

    def net_bar_returns_matrix(self) -> np.ndarray:
        """
        Batched analogue of net_bar_returns() (design §1-2, B1.4): every
        column's per-bar net returns from the most recent run_backtest()
        call, in one read, instead of slicing net_bar_returns() column by
        column. Same cached matrix, no recomputation.

        Returns:
            (n_periods, n_strategies) array — column p is
            ``net_bar_returns(p)``.
        """
        if not hasattr(self, "_matrix_cache") or not self._matrix_cache.is_valid_for_extraction():
            raise ValueError("Must run run_backtest() first to cache matrix results")
        return self._matrix_cache.net_returns_matrix

    def trade_counts(self) -> np.ndarray:
        """
        Batched trade-count accessor (design §2, B1.4): the number of trade
        ENTRIES per column — bars where the held position (already
        shift-corrected, Contract A) changes to a non-flat value. This is
        ``extract_trades()``'s own ``num_trades`` definition (:407-455),
        including a trade still open at the end of the series, read directly
        from the cached held-position matrix instead of the trade-object
        extraction loop (pinned equal to it by a property test).

        Returns:
            1-D int array of length n_strategies.
        """
        if not hasattr(self, "_matrix_cache") or not self._matrix_cache.is_valid_for_extraction():
            raise ValueError("Must run run_backtest() first to cache matrix results")
        held = self._matrix_cache.signals_matrix
        previous_held = np.vstack([np.zeros((1, held.shape[1])), held[:-1, :]])
        entries = (held != previous_held) & (held != 0)
        return np.sum(entries, axis=0).astype(int)

    def extract_trades(
        self,
        strategy_indices: List[int],
    ) -> Dict[int, DetailedTradeAnalysis]:
        """
        Extract individual trades for multiple strategies using cached matrix results.

        This method efficiently extracts trades for multiple strategies simultaneously
        by reusing the pre-calculated net returns matrix from the last backtest run.

        Args:
            strategy_indices: List of strategy column indices to extract trades for.
                             For single strategy: [0], for multiple: [0, 1, 2]

        Returns:
            Dict[int, DetailedTradeAnalysis] - mapping strategy_idx -> detailed analysis

        Usage:
            # Single strategy
            results = backtester.extract_trades([0])
            single_result = results[0]

            # Multiple strategies
            results = backtester.extract_trades([0, 1, 2, 5])
            strategy_2_trades = results[2]
        """
        # Validate cache exists
        if not hasattr(self, "_matrix_cache") or not self._matrix_cache.is_valid_for_extraction():
            raise ValueError("Must run run_backtest() first to cache matrix results")

        # Get cached data for all requested strategies efficiently
        net_returns_subset, signals_subset = self._matrix_cache.get_multiple_strategies_data(strategy_indices)
        dates = self._matrix_cache.aligned_index

        # Extract trades for each strategy using vectorized approach
        results = {}

        for i, strategy_idx in enumerate(strategy_indices):
            strategy_net_returns = net_returns_subset[:, i]  # Already includes costs
            strategy_signals = signals_subset[:, i]

            # Extract trades by tracking position changes - handles -1 as both exit and entry
            trades = []
            trade_returns = []

            # Track position state through signal processing
            current_position = 0  # 0=flat, 1=long, -1=short
            trade_start_idx = None

            for i in range(len(strategy_signals)):
                current_signal = strategy_signals[i]

                # Signal change detected
                if current_signal != current_position:
                    # Close existing position if we have one
                    if current_position != 0 and trade_start_idx is not None:
                        # Calculate returns from trade start to current period
                        trade_end_idx = i - 1  # Previous period was last of the trade
                        trade_net_return = np.sum(strategy_net_returns[trade_start_idx : trade_end_idx + 1])

                        trades.append(
                            Trade(
                                entry_date=dates[trade_start_idx],
                                exit_date=dates[trade_end_idx],
                                gross_trade_return=trade_net_return,  # Net returns already include costs
                                commission_cost_pct=0.0,  # Costs already applied in matrix
                                slippage_cost=0.0,  # Costs already applied in matrix
                                net_trade_return=trade_net_return,
                            )
                        )

                        trade_returns.append(trade_net_return)

                    # Open new position if signal is non-zero
                    if current_signal != 0:
                        current_position = current_signal
                        trade_start_idx = i
                    else:
                        current_position = 0
                        trade_start_idx = None

            # Handle position still open at end of data
            if current_position != 0 and trade_start_idx is not None:
                final_idx = len(strategy_signals) - 1
                trade_net_return = np.sum(strategy_net_returns[trade_start_idx : final_idx + 1])

                trades.append(
                    Trade(
                        entry_date=dates[trade_start_idx],
                        exit_date=dates[final_idx],
                        gross_trade_return=trade_net_return,
                        commission_cost_pct=0.0,  # Costs already applied
                        slippage_cost=0.0,  # Costs already applied
                        net_trade_return=trade_net_return,
                    )
                )

                trade_returns.append(trade_net_return)

            # Create DetailedTradeAnalysis for this strategy
            trade_returns_array = np.array(trade_returns)
            total_return = float(np.sum(trade_returns_array)) if len(trade_returns_array) > 0 else 0.0
            cumulative_returns = np.cumsum(trade_returns_array) if len(trade_returns_array) > 0 else np.array([])

            results[strategy_idx] = DetailedTradeAnalysis(
                trades=trades,
                trade_returns=trade_returns_array,
                cumulative_returns=cumulative_returns,
                total_return=total_return,
                num_trades=len(trades),
            )

        return results
