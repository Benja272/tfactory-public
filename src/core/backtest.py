"""
Backtesting Module

Enhanced backtesting engine with dynamic stepping working with logarithmic differences.
All inputs are treated as log returns, not raw prices.
Commission costs are calculated based on estimated trade size as percentage of initial capital.
"""

from typing import Dict, Any, Optional, Union, Callable, List
import pandas as pd
import numpy as np

from ..preprocessing import align_signals_and_prices
from .result_types.backtest_results import BacktestResult, Trade

# Note: vectorbt import will be added when the package is installed
# import vectorbt as vbt


class Backtester:
    """Enhanced backtesting engine working with logarithmic differences"""
    
    def __init__(
        self, 
        initial_capital: float = 10000.0,
        estimated_trade_size_pct: float = 0.10,  # 10% of capital per trade
        slippage: float = 0.001,
        commission: float = 0.001,
        commission_type: str = 'percentage',
        fixed_cost_per_trade: float = 5.0,
        dynamic_stepping: bool = True
    ):
        """
        Initialize the Backtester with enhanced cost modeling and dynamic stepping.
        
        Args:
            initial_capital: Starting capital amount
            estimated_trade_size_pct: Estimated trade size as percentage of capital (for commission calculation)
            slippage: Slippage percentage per trade side
            commission: Commission rate (percentage) or fixed cost per trade
            commission_type: 'percentage' or 'fixed'
            fixed_cost_per_trade: Fixed dollar cost per trade (if commission_type='fixed')
            dynamic_stepping: If True, prevents new entries while a position is active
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
        
        if self.commission_type == 'percentage':
            # Commission = commission_rate * trade_value
            # Percentage of trade lost = commission_rate (NOT multiplied by trade value!)
            return self.commission
        elif self.commission_type == 'fixed':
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
        signals: Union[pd.Series, List[pd.Series]],
        log_returns: pd.Series,
        slippage: Optional[float] = None,
        commission: Optional[float] = None,
        commission_type: Optional[str] = None,
    ) -> Union[BacktestResult, List[BacktestResult]]:
        """
        Enhanced backtest with batch processing capability working with logarithmic differences
        
        Args:
            signals: Trading signals (single Series or List of Series)
                    Each signal series: 1 for buy, -1 for sell, 0 for hold
            log_returns: Log return series for the asset
            slippage: Override default slippage (applied only at entry/exit points)
            commission: Override default commission
            commission_type: Override default commission type
            
        Returns:
            BacktestResult (for single signals) or List[BacktestResult] (for batch signals)
            
        Usage Examples:
            # Single backtest (original usage)
            result = backtester.run_backtest(signals_series, log_returns)
            
            # Batch backtest (new vectorized usage)  
            batch_results = backtester.run_backtest([signals1, signals2, ..., signalsN], log_returns)
        """
        # Handle both single signals and batch signals
        if isinstance(signals, pd.Series):
            # Single backtest - original behavior
            return self._run_single_backtest(signals, log_returns, slippage, commission, commission_type)
        elif isinstance(signals, list):
            # Batch backtest - new vectorized behavior
            return self._run_batch_backtest(signals, log_returns, slippage, commission, commission_type)
        else:
            raise ValueError(f"Unsupported signals type: {type(signals)}. Expected pd.Series or List[pd.Series]")
    
    def _run_single_backtest(
        self,
        signals: pd.Series,
        log_returns: pd.Series,
        slippage: Optional[float] = None,
        commission: Optional[float] = None,
        commission_type: Optional[str] = None,
    ) -> BacktestResult:
        """
        Single backtest implementation (original functionality)
        """
        # Use instance defaults if not provided
        slippage = slippage if slippage is not None else self.slippage
        commission = commission if commission is not None else self.commission
        commission_type = commission_type if commission_type is not None else self.commission_type
        
        # Align signals and log returns
        aligned_signals, aligned_log_returns = align_signals_and_prices(signals, log_returns)
        
        # Run enhanced backtest with dynamic stepping
        if self.dynamic_stepping:
            results = self._dynamic_stepping_backtest(
                aligned_signals, aligned_log_returns, commission_type, slippage
            )
        else:
            results = self._simple_backtest(aligned_signals, aligned_log_returns, commission, slippage)
        
        return results
    
    def _run_batch_backtest(
        self,
        signals_list: List[pd.Series],
        log_returns: pd.Series,
        slippage: Optional[float] = None,
        commission: Optional[float] = None,
        commission_type: Optional[str] = None,
    ) -> List[BacktestResult]:
        """
        Vectorized batch backtest implementation for high-performance processing
        
        This implementation leverages NumPy vectorization to process multiple signal
        series simultaneously, providing significant speedup for large parameter spaces.
        
        Args:
            signals_list: List of signal series
            log_returns: Log return series for the asset
            slippage: Override default slippage
            commission: Override default commission
            commission_type: Override default commission type
            
        Returns:
            List of BacktestResult objects (one per signal series)
        """
        n_signals = len(signals_list)
        
        # Use instance defaults if not provided
        slippage = slippage if slippage is not None else self.slippage
        commission = commission if commission is not None else self.commission
        commission_type = commission_type if commission_type is not None else self.commission_type
        
        # Pre-calculate commission cost percentage
        commission_cost_pct = self._calculate_commission_cost_percentage()
        
        # For small batches, use sequential processing (no vectorization overhead)
        if n_signals <= 10:
            return self._run_sequential_batch(
                signals_list, log_returns, slippage, commission, commission_type, commission_cost_pct
            )
        
        # For large batches, use vectorized processing
        return self._run_vectorized_batch(
            signals_list, log_returns, slippage, commission, commission_type, commission_cost_pct
        )
    
    def _run_sequential_batch(
        self,
        signals_list: List[pd.Series],
        log_returns: pd.Series,
        slippage: float,
        commission: float,
        commission_type: str,
        commission_cost_pct: float
    ) -> List[BacktestResult]:
        """Sequential batch processing for small batches (no vectorization overhead)"""
        results = []
        
        for i, signal_series in enumerate(signals_list):
            try:
                result = self._run_single_backtest(
                    signal_series, log_returns, slippage, commission, commission_type
                )
                results.append(result)
                
            except Exception as e:
                print(f"Skipping backtest {i}: {e}")
                results.append(self._create_empty_result(commission_type))
        
        return results
    
    def _run_vectorized_batch(
        self,
        signals_list: List[pd.Series],
        log_returns: pd.Series,
        slippage: float,
        commission: float,
        commission_type: str,
        commission_cost_pct: float
    ) -> List[BacktestResult]:
        """
        Vectorized batch processing for large batches - true vectorization!
        
        This method aligns all signals to a common index and processes them
        simultaneously using NumPy operations for maximum performance.
        """
        try:
            # Step 1: Align all signals to common index with log_returns
            aligned_signals_matrix, aligned_log_returns = self._align_batch_signals(
                signals_list, log_returns
            )
            
            # Step 2: Vectorized backtest processing
            if self.dynamic_stepping:
                results = self._vectorized_dynamic_stepping_backtest(
                    aligned_signals_matrix, aligned_log_returns, slippage, commission_cost_pct, commission_type
                )
            else:
                results = self._vectorized_simple_backtest(
                    aligned_signals_matrix, aligned_log_returns, slippage, commission_cost_pct, commission_type
                )
            
            return results
            
        except Exception as e:
            print(f"Vectorized batch processing failed: {e}, falling back to sequential")
            # Fallback to sequential processing
            return self._run_sequential_batch(
                signals_list, log_returns, slippage, commission, commission_type, commission_cost_pct
            )
    
    def _align_batch_signals(
        self, 
        signals_list: List[pd.Series], 
        log_returns: pd.Series
    ) -> tuple[np.ndarray, pd.Series]:
        """
        Align all signal series to a common index with log_returns for vectorized processing
        
        Returns:
            tuple: (signals_matrix, aligned_log_returns)
                - signals_matrix: 2D array (n_periods, n_signals) 
                - aligned_log_returns: aligned log returns series
        """
        # Find common index across all signals and returns
        common_index = log_returns.index
        for signals in signals_list:
            common_index = common_index.intersection(signals.index)
        
        if len(common_index) == 0:
            raise ValueError("No common dates found between signals and log returns")
        
        # Align log returns to common index
        aligned_log_returns = log_returns.loc[common_index].sort_index()
        
        # Create signals matrix: rows = time periods, columns = strategies
        n_periods = len(common_index)
        n_signals = len(signals_list)
        signals_matrix = np.zeros((n_periods, n_signals))
        
        for i, signals in enumerate(signals_list):
            aligned_signals = signals.reindex(common_index, fill_value=0.0).sort_index()
            signals_matrix[:, i] = aligned_signals.values
        
        return signals_matrix, aligned_log_returns
    
    def _vectorized_dynamic_stepping_backtest(
        self,
        signals_matrix: np.ndarray,
        log_returns: pd.Series,
        slippage: float,
        commission_cost_pct: float,
        commission_type: str
    ) -> List[BacktestResult]:
        """
        Vectorized dynamic stepping backtest - processes all strategies simultaneously!
        
        This is where the real performance gain comes from - instead of looping through
        each strategy sequentially, we process all strategies in parallel using NumPy
        vectorized operations.
        """
        n_periods, n_strategies = signals_matrix.shape
        log_returns_array = log_returns.values
        
        # Initialize vectorized state arrays for all strategies
        position_active = np.zeros(n_strategies, dtype=bool)  # Track active positions
        entry_cumulative = np.zeros(n_strategies)  # Cumulative returns for each strategy
        
        # Store results for each strategy
        all_trade_returns = [[] for _ in range(n_strategies)]
        all_trades = [[] for _ in range(n_strategies)]
        entry_dates = [None] * n_strategies
        
        # Vectorized processing: process all strategies simultaneously per time period
        for t in range(n_periods):
            current_date = log_returns.index[t]
            current_signals = signals_matrix[t, :]  # All strategy signals for this period
            current_log_return = log_returns_array[t]
            
            # Vectorized exit logic - find strategies with sell signals and active positions
            exit_mask = (current_signals < 0) & position_active
            exit_indices = np.where(exit_mask)[0]
            
            # Process exits for multiple strategies simultaneously
            if len(exit_indices) > 0:
                # Vectorized exit processing
                exit_returns_with_slippage = current_log_return - slippage
                trade_returns = entry_cumulative[exit_indices] + exit_returns_with_slippage
                total_commission_pct = 2 * commission_cost_pct
                net_trade_returns = trade_returns - total_commission_pct
                
                # Store results for each exiting strategy
                for i, idx in enumerate(exit_indices):
                    all_trade_returns[idx].append(net_trade_returns[i])
                    all_trades[idx].append(Trade(
                        entry_date=entry_dates[idx],
                        exit_date=current_date,
                        gross_trade_return=trade_returns[i],
                        commission_cost_pct=total_commission_pct,
                        slippage_cost=2 * slippage,
                        net_trade_return=net_trade_returns[i]
                    ))
                
                # Reset state for exited strategies
                position_active[exit_indices] = False
                entry_cumulative[exit_indices] = 0.0
                for idx in exit_indices:
                    entry_dates[idx] = None
            
            # Vectorized entry logic - find strategies with buy signals and no active positions
            entry_mask = (current_signals > 0) & (~position_active)
            entry_indices = np.where(entry_mask)[0]
            
            # Process entries for multiple strategies simultaneously
            if len(entry_indices) > 0:
                entry_return_with_slippage = current_log_return - slippage
                entry_cumulative[entry_indices] = entry_return_with_slippage
                position_active[entry_indices] = True
                for idx in entry_indices:
                    entry_dates[idx] = current_date
            
            # Vectorized position holding - accumulate returns for all active positions
            holding_mask = position_active & (current_signals == 0)
            if np.any(holding_mask):
                entry_cumulative[holding_mask] += current_log_return
        
        # Close any remaining open positions
        still_active = np.where(position_active)[0]
        if len(still_active) > 0:
            final_date = log_returns.index[-1]
            final_return_with_slippage = -slippage
            total_commission_pct = 2 * commission_cost_pct
            final_trade_returns = entry_cumulative[still_active] + final_return_with_slippage - total_commission_pct
            
            for i, idx in enumerate(still_active):
                all_trade_returns[idx].append(final_trade_returns[i])
                all_trades[idx].append(Trade(
                    entry_date=entry_dates[idx],
                    exit_date=final_date,
                    gross_trade_return=entry_cumulative[idx] + final_return_with_slippage,
                    commission_cost_pct=total_commission_pct,
                    slippage_cost=2 * slippage,
                    net_trade_return=final_trade_returns[i]
                ))
        
        # Convert results to BacktestResult objects
        results = []
        for i in range(n_strategies):
            trade_returns_array = np.array(all_trade_returns[i])
            total_return = np.sum(trade_returns_array) if len(trade_returns_array) > 0 else 0.0
            cumulative_returns = np.cumsum(trade_returns_array) if len(trade_returns_array) > 0 else np.array([])
            
            results.append(BacktestResult(
                total_return=total_return,
                trade_returns=trade_returns_array,
                cumulative_returns=cumulative_returns,
                trades=all_trades[i],
                num_trades=len(all_trades[i]),
                total_commission_costs=len(all_trades[i]) * 2 * commission_cost_pct,
                total_slippage_costs=len(all_trades[i]) * 2 * slippage,
                commission_cost_per_trade_pct=2 * commission_cost_pct,
                slippage_cost_per_trade=2 * slippage,
                commission_type=commission_type,
                dynamic_stepping_used=True,
                pl_array=trade_returns_array
            ))
        
        return results
    
    def _vectorized_simple_backtest(
        self,
        signals_matrix: np.ndarray,
        log_returns: pd.Series,
        slippage: float,
        commission_cost_pct: float,
        commission_type: str
    ) -> List[BacktestResult]:
        """
        Vectorized simple backtest (without dynamic stepping) - processes all strategies simultaneously
        """
        n_periods, n_strategies = signals_matrix.shape
        log_returns_array = log_returns.values
        
        # Initialize vectorized state arrays
        position_active = np.zeros(n_strategies, dtype=bool)
        entry_cumulative = np.zeros(n_strategies)
        
        # Store results
        all_trade_returns = [[] for _ in range(n_strategies)]
        all_trades = [[] for _ in range(n_strategies)]
        entry_dates = [None] * n_strategies
        
        # Vectorized processing
        for t in range(n_periods):
            current_date = log_returns.index[t]
            current_signals = signals_matrix[t, :]
            current_log_return = log_returns_array[t]
            
            # Exit processing
            exit_mask = (current_signals < 0) & position_active
            exit_indices = np.where(exit_mask)[0]
            
            if len(exit_indices) > 0:
                exit_return_with_slippage = current_log_return - slippage
                trade_returns = entry_cumulative[exit_indices] + exit_return_with_slippage
                total_commission_pct = 2 * commission_cost_pct
                net_trade_returns = trade_returns - total_commission_pct
                
                for i, idx in enumerate(exit_indices):
                    all_trade_returns[idx].append(net_trade_returns[i])
                    all_trades[idx].append(Trade(
                        entry_date=entry_dates[idx],
                        exit_date=current_date,
                        gross_trade_return=trade_returns[i],
                        commission_cost_pct=total_commission_pct,
                        slippage_cost=2 * slippage,
                        net_trade_return=net_trade_returns[i]
                    ))
                
                position_active[exit_indices] = False
                entry_cumulative[exit_indices] = 0.0
                for idx in exit_indices:
                    entry_dates[idx] = None
            
            # Entry processing (allows overlapping trades - no dynamic stepping)
            entry_mask = (current_signals > 0) & (~position_active)
            entry_indices = np.where(entry_mask)[0]
            
            if len(entry_indices) > 0:
                entry_return_with_slippage = current_log_return - slippage
                entry_cumulative[entry_indices] = entry_return_with_slippage
                position_active[entry_indices] = True
                for idx in entry_indices:
                    entry_dates[idx] = current_date
            
            # Holding positions
            holding_mask = position_active
            if np.any(holding_mask):
                entry_cumulative[holding_mask] += current_log_return
        
        # Close remaining positions
        still_active = np.where(position_active)[0]
        if len(still_active) > 0:
            final_date = log_returns.index[-1]
            final_return_with_slippage = -slippage
            total_commission_pct = 2 * commission_cost_pct
            
            for idx in still_active:
                final_trade_return = entry_cumulative[idx] + final_return_with_slippage - total_commission_pct
                all_trade_returns[idx].append(final_trade_return)
                all_trades[idx].append(Trade(
                    entry_date=entry_dates[idx],
                    exit_date=final_date,
                    gross_trade_return=entry_cumulative[idx] + final_return_with_slippage,
                    commission_cost_pct=total_commission_pct,
                    slippage_cost=2 * slippage,
                    net_trade_return=final_trade_return
                ))
        
        # Convert to BacktestResult objects
        results = []
        for i in range(n_strategies):
            trade_returns_array = np.array(all_trade_returns[i])
            total_return = np.sum(trade_returns_array) if len(trade_returns_array) > 0 else 0.0
            cumulative_returns = np.cumsum(trade_returns_array) if len(trade_returns_array) > 0 else np.array([])
            
            results.append(BacktestResult(
                total_return=total_return,
                trade_returns=trade_returns_array,
                cumulative_returns=cumulative_returns,
                trades=all_trades[i],
                num_trades=len(all_trades[i]),
                total_commission_costs=len(all_trades[i]) * 2 * commission_cost_pct,
                total_slippage_costs=len(all_trades[i]) * 2 * slippage,
                commission_cost_per_trade_pct=2 * commission_cost_pct,
                slippage_cost_per_trade=2 * slippage,
                commission_type=commission_type,
                dynamic_stepping_used=False,
                pl_array=trade_returns_array
            ))
        
        return results
    
    def _create_empty_result(self, commission_type: str) -> BacktestResult:
        """Create empty backtest result for failed backtests"""
        return BacktestResult(
            total_return=0.0,
            trade_returns=np.array([]),
            cumulative_returns=np.array([]),
            trades=[],
            num_trades=0,
            total_commission_costs=0.0,
            total_slippage_costs=0.0,
            commission_cost_per_trade_pct=0.0,
            slippage_cost_per_trade=0.0,
            commission_type=commission_type,
            dynamic_stepping_used=self.dynamic_stepping,
            pl_array=np.array([])
        )
    
    def _dynamic_stepping_backtest(
        self,
        signals: pd.Series,
        log_returns: pd.Series,
        commission_type: str,
        slippage: float
    ) -> BacktestResult:
        """
        Enhanced backtest with trade-based dynamic stepping using logarithmic differences
        
        Dynamic stepping means: ignore new entry signals while a position is active.
        This prevents overlapping trades and lookahead bias in a natural way.
        
        Returns are accumulated normally during holding periods without additional costs.
        Costs (slippage + commission) are only applied at actual entry/exit points.
        """
        position_active = False
        
        trade_returns = []
        trades = []
        
        entry_date = None
        entry_cumulative = 0.0
        
        # Calculate commission cost percentage once
        commission_cost_pct = self._calculate_commission_cost_percentage()
        
        for current_date, current_log_return in log_returns.items():
            current_signal = signals.get(current_date, 0.0)
            
            # Exit logic (close position) - always processed immediately
            if current_signal < 0 and position_active:
                # Apply slippage to exit return (slippage cost reduces the exit return)
                exit_return_with_slippage = current_log_return - slippage
                
                # Calculate trade return including current period with slippage
                trade_return = entry_cumulative + exit_return_with_slippage
                
                # Apply commission cost as percentage reduction (roundtrip = entry + exit)
                total_commission_pct = 2 * commission_cost_pct  # Entry + Exit
                net_trade_return = trade_return - total_commission_pct
                
                trade_returns.append(net_trade_return)
                
                trades.append(Trade(
                    entry_date=entry_date,  # type: ignore
                    exit_date=current_date,  # type: ignore
                    gross_trade_return=trade_return,
                    commission_cost_pct=total_commission_pct,
                    slippage_cost=2 * slippage,  # Entry + Exit slippage
                    net_trade_return=net_trade_return
                ))
                
                position_active = False
                entry_cumulative = 0.0
                entry_date = None
            
            # Entry logic (open position) - only if no position is active
            elif current_signal > 0 and not position_active:
                # Apply slippage to entry return (slippage cost reduces the entry return)
                entry_return_with_slippage = current_log_return - slippage
                
                # Start accumulating returns with slippage applied to entry
                entry_cumulative = entry_return_with_slippage
                position_active = True
                entry_date = current_date
            
            # Continue holding position - accumulate returns with NO additional costs
            elif position_active:
                # Accumulate returns while holding position (no slippage or commission during holding)
                entry_cumulative += current_log_return
                
                # Dynamic stepping effect: ignore any new entry signals while position is active
                # (This happens automatically since we only check entry signals when not position_active)
            
            # else: No position, no signal - do nothing (no need to track zeros)
        
        # Close any remaining position at the end
        if position_active:
            final_date = log_returns.index[-1]
            
            # Apply slippage to final exit (market close)
            final_return_with_slippage = -slippage  # Only exit slippage, no market return
            
            # Apply commission cost
            total_commission_pct = 2 * commission_cost_pct  # Entry + Exit
            final_trade_return = entry_cumulative + final_return_with_slippage - total_commission_pct
            
            trade_returns.append(final_trade_return)
            
            trades.append(Trade(
                entry_date=entry_date,  # type: ignore
                exit_date=final_date,  # type: ignore
                gross_trade_return=entry_cumulative + final_return_with_slippage,
                commission_cost_pct=total_commission_pct,
                slippage_cost=2 * slippage,  # Entry + Exit slippage
                net_trade_return=final_trade_return
            ))
        
        # Calculate performance metrics
        trade_returns_array = np.array(trade_returns)
        total_return = np.sum(trade_returns_array) if len(trade_returns_array) > 0 else 0.0
        cumulative_returns = np.cumsum(trade_returns_array) if len(trade_returns_array) > 0 else np.array([])
        total_commission_costs = len(trades) * 2 * commission_cost_pct  # Total commission percentage
        total_slippage_costs = len(trades) * 2 * slippage  # Total slippage costs
        
        return BacktestResult(
            total_return=total_return,
            trade_returns=trade_returns_array,
            cumulative_returns=cumulative_returns,
            trades=trades,
            num_trades=len(trades),
            total_commission_costs=total_commission_costs,
            total_slippage_costs=total_slippage_costs,
            commission_cost_per_trade_pct=2 * commission_cost_pct,
            slippage_cost_per_trade=2 * slippage,
            commission_type=commission_type,
            dynamic_stepping_used=self.dynamic_stepping,
            pl_array=trade_returns_array  # For LSM compatibility
        )
    
    def apply_trading_costs(
        self, 
        returns: pd.Series, 
        cost_per_trade: float
    ) -> pd.Series:
        """
        Applies trading costs to log returns series
        
        Args:
            returns: Series of log returns
            cost_per_trade: Cost per trade as log return
            
        Returns:
            Series of returns adjusted for trading costs
        """
        # Count number of trades (non-zero returns)
        trades = (returns != 0).sum()
        
        # Apply cost per trade
        total_cost = trades * cost_per_trade
        adjusted_returns = returns.copy()
        
        # Distribute cost across all trading periods
        if trades > 0:
            cost_per_period = total_cost / len(returns)
            adjusted_returns = returns - cost_per_period
            
        return adjusted_returns
    
    def _simple_backtest(
        self,
        signals: pd.Series,
        log_returns: pd.Series,
        commission: float,
        slippage: float
    ) -> BacktestResult:
        """
        Simple backtesting implementation using logarithmic differences
        Slippage is applied only at actual entry/exit points.
        """
        position_active = False
        
        trade_returns = []
        trades = []
        
        entry_date = None
        entry_cumulative = 0.0
        
        # Calculate commission cost percentage once
        commission_cost_pct = self._calculate_commission_cost_percentage()

        for date in log_returns.index:
            signal = signals.get(date, 0.0)
            current_log_return = log_returns.at[date]

            # Exit/Sell event (close position)
            if signal < 0 and position_active:
                # Apply slippage to exit return
                exit_return_with_slippage = current_log_return - slippage
                
                # Complete the trade
                trade_return = entry_cumulative + exit_return_with_slippage
                
                # Apply commission cost (roundtrip)
                total_commission_pct = 2 * commission_cost_pct
                net_trade_return = trade_return - total_commission_pct
                
                trade_returns.append(net_trade_return)
                
                trades.append(Trade(
                    entry_date=entry_date,  # type: ignore
                    exit_date=date,  # type: ignore
                    gross_trade_return=trade_return,
                    commission_cost_pct=total_commission_pct,
                    slippage_cost=2 * slippage,  # Entry + Exit slippage
                    net_trade_return=net_trade_return
                ))
                
                position_active = False
                entry_cumulative = 0.0
                entry_date = None

            # Entry/Buy event (open position) 
            elif signal > 0 and not position_active:
                # Apply slippage to entry return
                entry_return_with_slippage = current_log_return - slippage
                
                # Start new position
                entry_cumulative = entry_return_with_slippage
                position_active = True
                entry_date = date

            # Continue holding position
            elif position_active:
                # Accumulate returns while holding position (no slippage during holding)
                entry_cumulative += current_log_return
            else:
                # No position
                pass

        # If position is still open, close it
        if position_active:
            # Apply slippage to final exit
            final_return_with_slippage = -slippage  # Only exit slippage, no market return
            
            total_commission_pct = 2 * commission_cost_pct
            final_trade_return = entry_cumulative + final_return_with_slippage - total_commission_pct
            trade_returns.append(final_trade_return)
            
            trades.append(Trade(
                entry_date=entry_date,  # type: ignore
                exit_date=log_returns.index[-1],  # type: ignore
                gross_trade_return=entry_cumulative + final_return_with_slippage,
                commission_cost_pct=total_commission_pct,
                slippage_cost=2 * slippage,  # Entry + Exit slippage
                net_trade_return=final_trade_return
            ))

        # Calculate results
        trade_returns_array = np.array(trade_returns)
        cumulative_returns = np.cumsum(trade_returns_array)
        total_return = np.sum(trade_returns_array) if len(trade_returns_array) > 0 else 0.0
        total_slippage_costs = len(trades) * 2 * slippage  # Total slippage costs
        
        return BacktestResult(
            total_return=total_return,
            trade_returns=trade_returns_array,
            cumulative_returns=cumulative_returns,
            trades=trades,
            num_trades=len(trades),
            total_commission_costs=len(trades) * 2 * commission_cost_pct,
            total_slippage_costs=total_slippage_costs,
            commission_cost_per_trade_pct=2 * commission_cost_pct,
            slippage_cost_per_trade=2 * slippage,
            commission_type=self.commission_type,
            dynamic_stepping_used=self.dynamic_stepping,
            pl_array=trade_returns_array  # For LSM compatibility
        )
    
    def run_vectorbt_backtest(
        self,
        signals: pd.Series,
        log_returns: pd.Series
    ) -> Dict[str, Any]:
        """
        Run backtest using vectorbt (to be implemented when vectorbt is available)
        """
        raise NotImplementedError(
            "vectorbt implementation to be added when package is installed. "
            "Use run_backtest() for basic functionality."
        ) 