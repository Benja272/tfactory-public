"""
Trading Strategies Module

Enhanced to work with OHLCData objects using simple unscaled prices for:
- Direct price-based calculations
- Simpler strategy logic
- Traditional technical analysis approach

Maintains backward compatibility with DataFrame inputs.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from src.core.cache.algo_registry import register_algo_token
from src.core.result_types.backtest_results import PanelPositions
from src.core.signal_conversion import SignalCode, events_to_positions
from src.preprocessing import MultiMarketOHLC, OHLCData

# B1.14/PEC2: registers resolve_positions_batch's contract (column p ==
# resolve_positions for combos[p]) so a persistent-cache fingerprint
# invalidates cleanly if this contract's semantics ever change.
register_algo_token("signals_batch_contract", "v1")


class ParameterCombinationError(ValueError):
    """Raised when a single parameter combination fails inside batch signal
    generation (``generate_signals_batch``).

    Contract PEC1: a combo that crashes (bad params, an indicator that raises,
    an invalid derived threshold) MUST propagate — never emit an all-zero
    column and print-and-continue. A combo that legitimately never trades
    (zero signal, no crash) is NOT an error; it is gated downstream instead
    (design Contradiction C1).

    Attributes:
        index: position of the failing combo in the batch, or None when the
            failure is tied to a shared precomputed value (e.g. one openness
            value reused by several combos) rather than a single combo index.
        params: the failing parameter dict (or the offending sub-dict, when
            index is None).
    """

    def __init__(self, index: Optional[int], params: Dict[str, Any], cause: Exception) -> None:
        self.index = index
        self.params = params
        super().__init__(f"Parameter combination {index} {params} failed: {cause}")


class Strategy(ABC):
    """
    Enhanced base class for trading strategies with OHLCData support.

    Strategies work with regular price data for:
    - Traditional technical analysis calculations
    - Direct price-based comparisons
    - Simpler strategy logic

    Class-level capability flags (overridable per subclass):
      ALLOW_LONG        : strategy may take long positions (default True)
      ALLOW_SHORT       : strategy may take short positions (default False)
      SIGNALS_ARE_EVENTS: generate_signals() returns sparse event codes
                          (SignalCode) that require conversion via
                          events_to_positions().  Set False only when
                          generate_signals() already returns dense held
                          positions {-1, 0, 1}.

    Contract A — signal/execution semantics (registry item 10, P1, EC1/EC2):
      A signal (or held position) decided for bar t MAY read information up
      to and including bar t. Its EXECUTION — the P&L it is credited for and
      the transaction cost it incurs — starts from bar t+1 onward. Strategies
      MUST NOT shift their own signals to achieve this: the shift is applied
      in EXACTLY ONE place in the engine, ``Backtester._matrix_backtest_core``
      (D1), immediately after the optional event-to-position conversion and
      before any transaction-cost computation, covering both
      ``signals_are_events=True`` and ``signals_are_events=False`` call paths.
      A strategy that pre-shifts its own signals (e.g. via ``.shift(1)`` on
      the final position array) would be shifted TWICE by the engine.

      ``WalkForwardLayerConfig.enable_causality_check`` (see
      ``walk_forward_layer.py``) does NOT detect a Contract A/B mismatch of
      this kind — it only catches a strategy reading bars beyond its OOS
      window (indicator lookahead), not the engine crediting a decision bar's
      own return. The guard for THIS class of bug is
      ``tests/unit/test_execution_contract.py``, which asserts the contract
      end-to-end through the public ``run_backtest`` API (EC6).

    Non-OHLC columns (Volume, per-bar features):
      The permutation nulls move the whole bar record, so every non-OHLC
      column of the frame travels with its bar. A strategy may read such a
      column per bar. It MUST NOT compute a statistic of several bars'
      values of it (e.g. volume over its trailing mean) on the frame it is
      handed: on a permuted frame that window mixes unrelated regimes and
      the rule fires at a different rate than on the observed series, and
      nothing detects it at run time. Compute the feature once on the
      observed frame before it enters the pipeline and read it as a column
      (``docs/STATISTICAL_FRAMEWORK.md`` §1.2).
    """

    ALLOW_LONG: bool = True
    ALLOW_SHORT: bool = False
    SIGNALS_ARE_EVENTS: bool = True

    def __init__(self, parameters: Dict[str, Any], color: str = None):
        """
        Initialize strategy with parameters

        Args:
            parameters: Dictionary of strategy parameters
            color: Hex color code for consistent visualization (e.g., '#1f77b4')
        """
        self.parameters = parameters
        self.color = color
        self._validate_parameters()

    @abstractmethod
    def _validate_parameters(self) -> None:
        """Validate strategy parameters (implemented by subclasses)"""
        pass

    @abstractmethod
    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        """
        Generate entry/exit trading signals from OHLC data.

        This method generates clean entry/exit transitions for matrix backtesting.
        The strategy handles position tracking internally to prevent double entries.

        Args:
            data: OHLCData object (preferred) or DataFrame (legacy compatibility)

        Returns:
            pd.Series of trading signals: 1 (entry), -1 (exit), 0 (no action)
        """
        pass

    @abstractmethod
    def generate_holding_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        """
        Generate position-holding signals from OHLC data.

        This method generates continuous position states for position sizing analysis
        and trade validation. Shows what position the strategy would hold at each point.

        Args:
            data: OHLCData object (preferred) or DataFrame (legacy compatibility)

        Returns:
            DataFrame of position signals: 1 (long position), -1 (short position), 0 (flat)
            Always returns DataFrame format (single column acceptable)
        """
        pass

    def _ensure_ohlc_data(self, data: Union[OHLCData, pd.DataFrame]) -> OHLCData:
        """
        Convert input data to OHLCData in price space if needed.

        Args:
            data: Input data (OHLCData or DataFrame)

        Returns:
            OHLCData object in price space
        """
        if isinstance(data, OHLCData):
            return data.to_price_space()  # Ensure we're in price space
        elif isinstance(data, pd.DataFrame):
            # Legacy DataFrame support - create OHLCData in price space
            from src.preprocessing import create_ohlc_data

            return create_ohlc_data(
                dataframe=data,
                symbol="UNKNOWN",  # Fallback for legacy data
                timeframe="1d",
                log_space=False,  # Use price space for simple calculations
            )
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")

    def resolve_positions(
        self,
        data: Union[OHLCData, pd.DataFrame],
        allow_long: bool,
        allow_short: bool,
    ) -> pd.Series:
        """
        Resolve strategy signals into held positions {-1, 0, 1}.

        When SIGNALS_ARE_EVENTS is True (default), calls generate_signals() and
        converts the sparse event codes through events_to_positions() using the
        provided capability flags.

        When SIGNALS_ARE_EVENTS is False, the strategy already produces dense
        held positions internally — generate_holding_signals() is called directly
        and no conversion is applied.

        Args:
            data: OHLC data passed through to the underlying signal generator.
            allow_long: Allow opening / holding long positions.
            allow_short: Allow opening / holding short positions.

        Returns:
            pd.Series of held positions (dtype int, values in {-1, 0, 1}).
        """
        if self.SIGNALS_ARE_EVENTS:
            raw = self.generate_signals(data)
            # generate_signals may return a Series or single-column DataFrame
            if isinstance(raw, pd.DataFrame):
                raw = raw.iloc[:, 0]
            return events_to_positions(raw, allow_long=allow_long, allow_short=allow_short)
        else:
            held = self.generate_holding_signals(data)
            if isinstance(held, pd.DataFrame):
                return held.iloc[:, 0].astype(int)
            return held.astype(int)

    def resolve_positions_batch(
        self,
        data: Union[OHLCData, pd.DataFrame],
        param_combinations: List[Dict[str, Any]],
        allow_long: bool,
        allow_short: bool,
    ) -> pd.DataFrame:
        """
        Batched analogue of resolve_positions (design §1-2): column p equals
        ``self.__class__(param_combinations[p]).resolve_positions(data, allow_long,
        allow_short)``, computed for the whole grid at once.

        When SIGNALS_ARE_EVENTS is True, generate_signals_batch() (the
        strategy's own vectorized override, or the sequential default) is
        called ONCE and every column is converted through
        events_to_positions() with the SAME allow_long/allow_short flags used
        by resolve_positions — events_to_positions already processes a
        DataFrame column-wise with no state bleeding between columns.

        When SIGNALS_ARE_EVENTS is False, generate_signals_batch() is the
        WRONG method: resolve_positions calls generate_holding_signals()
        directly, never generate_signals() (Contradiction C3). Equality with
        resolve_positions therefore requires a per-combo
        generate_holding_signals() loop instead.

        Args:
            data: OHLC data passed through to the underlying signal generator(s).
            param_combinations: List of parameter dictionaries, one per column.
            allow_long: Allow opening / holding long positions.
            allow_short: Allow opening / holding short positions.

        Returns:
            (T, P) DataFrame of held positions (dtype int, values in {-1, 0, 1}).
        """
        if self.SIGNALS_ARE_EVENTS:
            raw = self.generate_signals_batch(data, param_combinations)
            return events_to_positions(raw, allow_long=allow_long, allow_short=allow_short)

        ohlc_data = self._ensure_ohlc_data(data)
        columns = {}
        for i, params in enumerate(param_combinations):
            temp_strategy = self.__class__(params, color=self.color)
            held = temp_strategy.generate_holding_signals(data)
            if isinstance(held, pd.DataFrame):
                held = held.iloc[:, 0]
            columns[f"strategy_{i}"] = held.reindex(ohlc_data.index, fill_value=0).astype(int)
        return pd.DataFrame(columns, index=ohlc_data.index)

    def resolve_universe_positions(
        self,
        universe: MultiMarketOHLC,
        allow_long: bool,
        allow_short: bool,
    ) -> PanelPositions:
        """
        Additive universe execution hook (SE1, design §1).

        CONCRETE base implementation looping the existing per-asset
        ``resolve_positions`` over every market in the universe — NOT
        abstract, so every existing single-asset ``Strategy`` subclass gains
        this method with zero edits and no subclass breaks. A scanner
        strategy that needs cross-sectional state (reading one asset's
        signal to decide another's) overrides this method directly; v1
        ships no such override.

        Args:
            universe: Aligned multi-market panel.
            allow_long: Allow opening / holding long positions.
            allow_short: Allow opening / holding short positions.

        Returns:
            PanelPositions keyed by symbol, one held-position series per market.
        """
        positions_by_symbol = {
            market.symbol: self.resolve_positions(market, allow_long, allow_short) for market in universe
        }
        return PanelPositions(symbols=list(universe.symbols), positions_by_symbol=positions_by_symbol)

    def signal_legend(self) -> Dict[int, str]:
        """
        Human-readable description of every signal code this strategy emits.

        Returns a dict keyed by raw SignalCode integer values {1, -1, 2, 0}.
        Subclasses may override to provide strategy-specific wording.
        The base implementation derives its long/short descriptions from the
        ALLOW_LONG / ALLOW_SHORT capability flags.
        """
        long_desc = (
            "Enter long position" if self.ALLOW_LONG else "Enter long (disabled: strategy is short-only or neutral)"
        )
        short_desc = "Enter short position" if self.ALLOW_SHORT else "Short-side trigger (disabled: long-only strategy)"
        return {
            int(SignalCode.GO_LONG): long_desc,
            int(SignalCode.GO_SHORT): short_desc,
            int(SignalCode.CLOSE): "Close position to flat (explicit exit)",
            int(SignalCode.NO_ACTION): "No action — hold current position",
        }

    def generate_signals_batch(
        self, data: Union[OHLCData, pd.DataFrame], param_combinations: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Generate signals for multiple parameter combinations using matrix processing.

        This method returns a single DataFrame where columns represent different
        parameter combinations and rows represent time periods - perfect for
        matrix backtesting operations.

        Default implementation provides sequential fallback for all strategies.
        Subclasses can override for strategy-specific optimizations.

        Args:
            data: OHLC data
            param_combinations: List of parameter dictionaries

        Returns:
            DataFrame with columns=strategies, rows=dates for matrix backtesting
        """
        ohlc_data = self._ensure_ohlc_data(data)

        # Initialize matrix: rows=dates, columns=parameter combinations
        signals_matrix = pd.DataFrame(
            index=ohlc_data.index, columns=[f"strategy_{i}" for i in range(len(param_combinations))], data=0, dtype=int
        )

        # Sequential fallback - populate each column
        for i, params in enumerate(param_combinations):
            try:
                # Create temporary strategy instance with these parameters
                temp_strategy = self.__class__(params, color=self.color)
                signals_df = temp_strategy.generate_signals(data)

                # Extract first column if DataFrame, or convert Series to single column
                if isinstance(signals_df, pd.DataFrame):
                    signals_column = signals_df.iloc[:, 0]  # Take first column
                else:
                    signals_column = signals_df  # Should be Series for backwards compatibility

                signals_matrix.iloc[:, i] = signals_column.reindex(ohlc_data.index, fill_value=0)

            except Exception as e:
                raise ParameterCombinationError(i, params, e) from e

        return signals_matrix


class MovingAverageCrossStrategy(Strategy):
    """
    Moving Average Cross strategy using simple price data.

    Uses regular arithmetic moving averages on price data for:
    - Traditional technical analysis approach
    - Direct price comparisons
    - Simpler calculations
    """

    def signal_legend(self) -> Dict[int, str]:
        """MA-specific signal legend with crossover wording."""
        fast = self.parameters.get("fast_window", "fast")
        slow = self.parameters.get("slow_window", "slow")
        return {
            int(SignalCode.GO_LONG): (f"Enter long — fast MA ({fast}) crosses above slow MA ({slow})"),
            int(SignalCode.GO_SHORT): (
                f"Short-side trigger (disabled: long-only) — fast MA ({fast}) crosses below slow MA ({slow})"
            ),
            int(SignalCode.CLOSE): "Close position to flat (explicit exit)",
            int(SignalCode.NO_ACTION): "No action — hold current position",
        }

    def _validate_parameters(self) -> None:
        """Validate MA cross parameters"""
        required_params = ["fast_window", "slow_window"]
        for param in required_params:
            if param not in self.parameters:
                raise ValueError(f"Missing required parameter: {param}")

        fast_window = self.parameters["fast_window"]
        slow_window = self.parameters["slow_window"]

        if not isinstance(fast_window, int) or fast_window <= 0:
            raise ValueError("fast_window must be a positive integer")

        if not isinstance(slow_window, int) or slow_window <= 0:
            raise ValueError("slow_window must be a positive integer")

        if fast_window >= slow_window:
            raise ValueError("fast_window must be less than slow_window")

    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        """
        Generate signals using moving average crossover on price data.

        Uses simple arithmetic moving averages on closing prices for:
        - Traditional technical analysis
        - Direct price-based signals
        - Clear crossover detection

        Args:
            data: OHLC data (OHLCData preferred, DataFrame for legacy compatibility)

        Returns:
            Series of signals: 1 (fast MA > slow MA), -1 (fast MA < slow MA), 0 (otherwise)
        """
        # Ensure we have OHLCData in price space
        ohlc_data = self._ensure_ohlc_data(data)

        # Extract parameters
        fast_window = self.parameters["fast_window"]
        slow_window = self.parameters["slow_window"]

        # Work with closing prices (in price space)
        close_prices = ohlc_data["Close"]

        # Calculate simple moving averages on prices
        fast_ma = close_prices.rolling(window=fast_window, min_periods=fast_window).mean()
        slow_ma = close_prices.rolling(window=slow_window, min_periods=slow_window).mean()

        # Generate signals based on crossover
        signals = pd.Series(0, index=close_prices.index, dtype=int)

        # Buy signal: fast MA crosses above slow MA
        buy_condition = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
        signals[buy_condition] = 1

        # Sell signal: fast MA crosses below slow MA
        sell_condition = (fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))
        signals[sell_condition] = -1

        return signals

    def generate_signals_batch(
        self, data: Union[OHLCData, pd.DataFrame], param_combinations: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Vectorized signal generation for Moving Average Cross strategy.

        Optimizes by computing unique moving averages once and reusing them.

        Args:
            data: OHLC data
            param_combinations: List of parameter dictionaries

        Returns:
            DataFrame with one column per parameter combination (base-class contract).
        """
        ohlc_data = self._ensure_ohlc_data(data)
        close_prices = ohlc_data["Close"]

        # Extract unique parameter values for efficient computation
        unique_fast_windows = set()
        unique_slow_windows = set()

        for params in param_combinations:
            if "fast_window" in params and "slow_window" in params:
                unique_fast_windows.add(params["fast_window"])
                unique_slow_windows.add(params["slow_window"])

        # Compute moving averages for all unique windows once (vectorized)
        ma_cache = {}
        for window in unique_fast_windows.union(unique_slow_windows):
            ma_cache[window] = close_prices.rolling(window=window, min_periods=window).mean()

        # Generate signals for all combinations using cached moving averages
        signals_dict = {}
        for i, params in enumerate(param_combinations):
            try:
                # Validate parameters for this combination
                if "fast_window" not in params or "slow_window" not in params:
                    raise ValueError(f"Missing required parameters: {params}")

                fast_window = params["fast_window"]
                slow_window = params["slow_window"]

                if fast_window >= slow_window:
                    raise ValueError(f"fast_window ({fast_window}) must be < slow_window ({slow_window})")

                # Use cached moving averages
                fast_ma = ma_cache[fast_window]
                slow_ma = ma_cache[slow_window]

                # Generate signals based on crossover (same logic as single version)
                signals = pd.Series(0, index=close_prices.index, dtype=int)

                # Buy signal: fast MA crosses above slow MA
                buy_condition = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
                signals[buy_condition] = 1

                # Sell signal: fast MA crosses below slow MA
                sell_condition = (fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))
                signals[sell_condition] = -1

                signals_dict[i] = signals

            except Exception as e:
                raise ParameterCombinationError(i, params, e) from e

        # Return DataFrame instead of list of Series
        return pd.DataFrame(signals_dict)

    def generate_holding_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        """
        Generate position-holding signals for MovingAverageCrossStrategy.

        Shows continuous position state based on moving average relationship:
        - 1: Fast MA > Slow MA (hold long position)
        - 0: Fast MA <= Slow MA (hold flat position)

        Args:
            data: OHLC data (OHLCData preferred, DataFrame for legacy compatibility)

        Returns:
            DataFrame with holding signals (1, 0) indicating position state
        """
        # Ensure we have OHLCData in price space
        ohlc_data = self._ensure_ohlc_data(data)

        # Extract parameters
        fast_window = self.parameters["fast_window"]
        slow_window = self.parameters["slow_window"]

        # Work with closing prices (in price space)
        close_prices = ohlc_data["Close"]

        # Calculate simple moving averages on prices
        fast_ma = close_prices.rolling(window=fast_window, min_periods=fast_window).mean()
        slow_ma = close_prices.rolling(window=slow_window, min_periods=slow_window).mean()

        # Generate holding signals based on MA relationship
        holding_signals = pd.DataFrame(index=close_prices.index)
        holding_signals["position"] = 0  # Default to flat

        # Long position when fast MA > slow MA
        long_condition = fast_ma > slow_ma
        holding_signals.loc[long_condition, "position"] = 1

        return holding_signals


class BreakoutStrategy(Strategy):
    """
    Breakout strategy using simple price data.

    A bar breaks out when its Close clears the highest High (or lowest Low) of the
    PREVIOUS `lookback_window` bars by a volatility-scaled band. The current bar is
    excluded from the window: Close <= High on every valid bar, so a window that
    included it could never be exceeded and the strategy would be structurally silent.

    Parameters:
        lookback_window: number of previous bars defining the range
        breakout_threshold: band width as a MULTIPLE of the rolling return volatility
            (band = breakout_threshold * rolling_std(pct_change) * Close), not a
            fraction of price. 1.0 means "one daily sigma beyond the range".
    """

    def _validate_parameters(self) -> None:
        """Validate breakout parameters"""
        required_params = ["lookback_window", "breakout_threshold"]
        for param in required_params:
            if param not in self.parameters:
                raise ValueError(f"Missing required parameter: {param}")

        lookback_window = self.parameters["lookback_window"]
        breakout_threshold = self.parameters["breakout_threshold"]

        if not isinstance(lookback_window, int) or lookback_window <= 0:
            raise ValueError("lookback_window must be a positive integer")

        if not isinstance(breakout_threshold, (int, float)) or breakout_threshold <= 0:
            raise ValueError("breakout_threshold must be a positive number")

    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        """
        Generate signals using breakout detection on price data.

        Uses direct price comparisons for:
        - Traditional breakout analysis
        - Absolute price levels
        - Support and resistance detection

        Args:
            data: OHLC data (OHLCData preferred, DataFrame for legacy compatibility)

        Returns:
            Series of signals: 1 (upward breakout), -1 (downward breakout), 0 (no breakout)
        """
        # Ensure we have OHLCData in price space
        ohlc_data = self._ensure_ohlc_data(data)

        # Extract parameters
        lookback_window = self.parameters["lookback_window"]
        breakout_threshold = self.parameters["breakout_threshold"]

        # Work with price data
        high_prices = ohlc_data["High"]
        low_prices = ohlc_data["Low"]
        close_prices = ohlc_data["Close"]

        # Range of the PREVIOUS lookback_window bars (the current bar cannot break its own High/Low)
        rolling_max = high_prices.rolling(window=lookback_window, min_periods=lookback_window).max().shift(1)
        rolling_min = low_prices.rolling(window=lookback_window, min_periods=lookback_window).min().shift(1)

        # Calculate price-based volatility for dynamic thresholding
        price_returns = close_prices.pct_change()
        rolling_vol = price_returns.rolling(window=lookback_window, min_periods=lookback_window).std()

        # Band in price units: threshold is a multiple of the rolling return volatility
        adaptive_threshold = breakout_threshold * rolling_vol * close_prices

        # Initialize signals
        signals = pd.Series(0, index=close_prices.index, dtype=int)

        # Upward breakout: price exceeds rolling max by threshold
        upward_breakout = close_prices > (rolling_max + adaptive_threshold)
        signals[upward_breakout] = 1

        # Downward breakout: price falls below rolling min by threshold
        downward_breakout = close_prices < (rolling_min - adaptive_threshold)
        signals[downward_breakout] = -1

        return signals

    def generate_holding_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        """
        Generate position-holding signals for BreakoutStrategy.

        Shows continuous position state based on breakout detection:
        - 1: Close price above rolling high + adaptive threshold (upward breakout)
        - -1: Close price below rolling low - adaptive threshold (downward breakout)
        - 0: No breakout (flat)

        Uses forward-fill to maintain position after a breakout until the opposite
        signal or a return to the range.

        Args:
            data: OHLC data (OHLCData preferred, DataFrame for legacy compatibility)

        Returns:
            DataFrame with holding signals (1, -1, 0) indicating position state
        """
        ohlc_data = self._ensure_ohlc_data(data)

        lookback_window = self.parameters["lookback_window"]
        breakout_threshold = self.parameters["breakout_threshold"]

        high_prices = ohlc_data["High"]
        low_prices = ohlc_data["Low"]
        close_prices = ohlc_data["Close"]

        rolling_max = high_prices.rolling(window=lookback_window, min_periods=lookback_window).max().shift(1)
        rolling_min = low_prices.rolling(window=lookback_window, min_periods=lookback_window).min().shift(1)

        price_returns = close_prices.pct_change()
        rolling_vol = price_returns.rolling(window=lookback_window, min_periods=lookback_window).std()
        adaptive_threshold = breakout_threshold * rolling_vol * close_prices

        holding_signals = pd.DataFrame(index=close_prices.index)
        holding_signals["position"] = 0

        upward_breakout = close_prices > (rolling_max + adaptive_threshold)
        downward_breakout = close_prices < (rolling_min - adaptive_threshold)

        holding_signals.loc[upward_breakout, "position"] = 1
        holding_signals.loc[downward_breakout, "position"] = -1

        return holding_signals


class MeanReversionStrategy(Strategy):
    """
    Mean Reversion strategy using simple price data.

    Uses direct price-based calculations for:
    - Traditional mean reversion analysis
    - Price-based Z-scores
    - Clear price level signals

    SIGNALS_ARE_EVENTS = False because generate_signals() implements a stateful
    Z-score loop that already emits dense held positions {-1, 0, 1} (it carries
    current_position internally).  resolve_positions() therefore calls
    generate_holding_signals() directly without running events_to_positions().
    """

    SIGNALS_ARE_EVENTS: bool = False

    def _validate_parameters(self) -> None:
        """Validate mean reversion parameters"""
        required_params = ["lookback_window", "entry_threshold", "exit_threshold"]
        for param in required_params:
            if param not in self.parameters:
                raise ValueError(f"Missing required parameter: {param}")

        lookback_window = self.parameters["lookback_window"]
        entry_threshold = self.parameters["entry_threshold"]
        exit_threshold = self.parameters["exit_threshold"]

        if not isinstance(lookback_window, int) or lookback_window <= 0:
            raise ValueError("lookback_window must be a positive integer")

        if not isinstance(entry_threshold, (int, float)) or entry_threshold <= 0:
            raise ValueError("entry_threshold must be a positive number")

        if not isinstance(exit_threshold, (int, float)) or exit_threshold <= 0:
            raise ValueError("exit_threshold must be a positive number")

        if exit_threshold >= entry_threshold:
            raise ValueError("exit_threshold must be less than entry_threshold")

    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        """
        Generate signals using mean reversion on price data.

        Uses price-based calculations for:
        - Traditional mean reversion analysis
        - Price Z-scores relative to moving average
        - Direct price level comparisons

        Args:
            data: OHLC data (OHLCData preferred, DataFrame for legacy compatibility)

        Returns:
            Series of signals: 1 (mean reversion buy), -1 (mean reversion sell), 0 (hold)
        """
        # Ensure we have OHLCData in price space
        ohlc_data = self._ensure_ohlc_data(data)

        # Extract parameters
        lookback_window = self.parameters["lookback_window"]
        entry_threshold = self.parameters["entry_threshold"]
        exit_threshold = self.parameters["exit_threshold"]

        # Work with closing prices
        close_prices = ohlc_data["Close"]

        # Calculate rolling statistics on prices
        rolling_mean = close_prices.rolling(window=lookback_window, min_periods=lookback_window).mean()
        rolling_std = close_prices.rolling(window=lookback_window, min_periods=lookback_window).std()

        # Z-score based on price deviation from moving average
        z_score = (close_prices - rolling_mean) / rolling_std

        # Initialize signals
        signals = pd.Series(0, index=close_prices.index, dtype=int)
        current_position = 0

        for i in range(len(z_score)):
            if pd.isna(z_score.iloc[i]):
                continue

            z = z_score.iloc[i]

            if current_position == 0:  # No position
                if z < -entry_threshold:  # Oversold - buy signal
                    signals.iloc[i] = 1
                    current_position = 1
                elif z > entry_threshold:  # Overbought - sell signal
                    signals.iloc[i] = -1
                    current_position = -1
            elif current_position == 1:  # Long position
                if z > -exit_threshold:  # Exit long
                    signals.iloc[i] = 0
                    current_position = 0
                else:
                    signals.iloc[i] = 1  # Hold long
            elif current_position == -1:  # Short position
                if z < exit_threshold:  # Exit short
                    signals.iloc[i] = 0
                    current_position = 0
                else:
                    signals.iloc[i] = -1  # Hold short

        return signals

    def generate_holding_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        """
        Generate position-holding signals for MeanReversionStrategy.

        Shows continuous position state based on Z-score mean reversion logic:
        - 1: Long position (Z-score below -entry_threshold, held until Z > -exit_threshold)
        - -1: Short position (Z-score above entry_threshold, held until Z < exit_threshold)
        - 0: Flat (no position)

        Uses the same stateful logic as generate_signals() to track positions
        through entry and exit thresholds.

        Args:
            data: OHLC data (OHLCData preferred, DataFrame for legacy compatibility)

        Returns:
            DataFrame with holding signals (1, -1, 0) indicating position state
        """
        ohlc_data = self._ensure_ohlc_data(data)

        lookback_window = self.parameters["lookback_window"]
        entry_threshold = self.parameters["entry_threshold"]
        exit_threshold = self.parameters["exit_threshold"]

        close_prices = ohlc_data["Close"]

        rolling_mean = close_prices.rolling(window=lookback_window, min_periods=lookback_window).mean()
        rolling_std = close_prices.rolling(window=lookback_window, min_periods=lookback_window).std()

        z_score = (close_prices - rolling_mean) / rolling_std

        holding_signals = pd.DataFrame(index=close_prices.index)
        holding_signals["position"] = 0
        current_position = 0

        for i in range(len(z_score)):
            if pd.isna(z_score.iloc[i]):
                continue

            z = z_score.iloc[i]

            if current_position == 0:
                if z < -entry_threshold:
                    current_position = 1
                elif z > entry_threshold:
                    current_position = -1
            elif current_position == 1:
                if z > -exit_threshold:
                    current_position = 0
            elif current_position == -1:
                if z < exit_threshold:
                    current_position = 0

            holding_signals.iloc[i, 0] = current_position

        return holding_signals
