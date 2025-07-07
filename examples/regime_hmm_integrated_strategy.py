"""
HMM-Based Regime Detection with Seasonal Risk Management

This example demonstrates a comprehensive integration of:
1. HMM regime detection for market state identification
2. Seasonal pattern analysis for additional risk context
3. Regime-aware trading strategy similar to the reference code
4. Risk management that adapts based on regime and seasonal patterns
5. Full backtesting with performance analysis

Usage:
    python examples/regime_hmm_integrated_strategy.py
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap
from typing import Dict, List, Optional, Union, Any, Tuple
from datetime import datetime, timedelta, date
import warnings
warnings.filterwarnings('ignore')

# Import our trading factory modules
from src.data_fetcher import DataFetcher
from src.preprocessing import OHLCData, create_ohlc_data, compute_log_returns
from src.strategies import Strategy, MovingAverageCrossStrategy
from src.backtest import Backtester
from src.metrics import calculate_performance_metrics
from src.position_sizing import find_optimal_f
from src.analysis import (
    RegimeDetector, 
    FeatureConfig, 
    RegimeConfig
)
from src.analysis.seasonality_analysis import SeasonalityAnalyzer
from src.analysis.persistence_analysis import TransitionAnalyzer


class RegimeAwareStrategy(Strategy):
    """
    Enhanced Moving Average Cross strategy with regime-aware risk management.
    
    Features:
    - Traditional MA crossover signals 
    - HMM regime detection for risk filtering
    - Seasonal pattern consideration
    - Dynamic position sizing based on regime confidence
    """
    
    def __init__(self, parameters: Dict[str, Any]):
        super().__init__(parameters)
        
        # Initialize regime detector with custom config
        self.regime_detector = RegimeDetector(
            feature_config=FeatureConfig(
                volatility_window=parameters.get('volatility_window', 20),
                momentum_window=parameters.get('momentum_window', 10)
            ),
            regime_config=RegimeConfig(
                n_states_range=(2, 4),
                n_iter=200,
                random_state=42
            )
        )
        
        # Initialize seasonality analyzer
        self.seasonality_analyzer = SeasonalityAnalyzer(
            min_observations_per_season=10,
            significance_level=0.05
        )
        
        # Initialize transition analyzer
        self.transition_analyzer = TransitionAnalyzer()
        
        # Risk management parameters
        self.allowed_regimes = parameters.get('allowed_regimes', ['bullish', 'neutral'])
        self.regime_confidence_threshold = parameters.get('regime_confidence_threshold', 0.7)
        self.seasonal_risk_adjustment = parameters.get('seasonal_risk_adjustment', True)
        
        # Cache regime results
        self._regime_cache = {}
        self._seasonal_cache = {}
    
    def _validate_parameters(self) -> None:
        """Validate strategy parameters"""
        required_params = ['fast_window', 'slow_window']
        for param in required_params:
            if param not in self.parameters:
                raise ValueError(f"Missing required parameter: {param}")
        
        # Validate MA parameters
        fast_window = self.parameters['fast_window']
        slow_window = self.parameters['slow_window']
        
        if not isinstance(fast_window, int) or fast_window <= 0:
            raise ValueError("fast_window must be a positive integer")
        
        if not isinstance(slow_window, int) or slow_window <= 0:
            raise ValueError("slow_window must be a positive integer")
        
        if fast_window >= slow_window:
            raise ValueError("fast_window must be less than slow_window")
    
    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        """
        Generate regime-aware trading signals.
        
        Process:
        1. Run HMM regime detection on full dataset
        2. Analyze seasonal patterns in regime behavior
        3. Generate base MA crossover signals
        4. Filter signals based on regime and seasonal risk
        5. Apply dynamic position sizing hints
        """
        # Ensure we have OHLCData in price space
        ohlc_data = self._ensure_ohlc_data(data)
        print(f"Generating regime-aware signals for {len(ohlc_data.data)} periods...")
        
        # Step 1: Run HMM regime detection
        print("Step 1: Running HMM regime detection...")
        regime_result = self.regime_detector.detect_regimes(ohlc_data)
        print(f"   Detected {regime_result.selected_n_states} regime states")
        print(f"   Current regime: {regime_result.current_state_label}")
        
        # Step 2: Analyze seasonal patterns
        print("Step 2: Analyzing seasonal patterns...")
        seasonal_data = self._prepare_seasonal_data(ohlc_data, regime_result)
        weekly_patterns = self.seasonality_analyzer.analyze_weekly_patterns(seasonal_data)
        monthly_patterns = self.seasonality_analyzer.analyze_monthly_patterns(seasonal_data)
        
        # Step 3: Generate base MA signals
        print("Step 3: Generating base MA crossover signals...")
        base_signals = self._generate_ma_signals(ohlc_data)
        
        # Step 4: Apply regime and seasonal filtering
        print("Step 4: Applying regime and seasonal risk filters...")
        regime_filtered_signals = self._apply_regime_filter(
            base_signals, regime_result, seasonal_data, weekly_patterns, monthly_patterns
        )
        
        # Step 5: Cache results for analysis
        self._regime_cache = {
            'regime_result': regime_result,
            'seasonal_data': seasonal_data,
            'weekly_patterns': weekly_patterns,
            'monthly_patterns': monthly_patterns
        }
        
        print(f"Final signals: {np.sum(regime_filtered_signals != 0)} active positions out of {len(regime_filtered_signals)} periods")
        return regime_filtered_signals
    
    def _generate_ma_signals(self, ohlc_data: OHLCData) -> pd.Series:
        """Generate base moving average crossover signals"""
        fast_window = self.parameters['fast_window']
        slow_window = self.parameters['slow_window']
        
        close_prices = ohlc_data['Close']
        
        # Calculate moving averages
        fast_ma = close_prices.rolling(window=fast_window, min_periods=fast_window).mean()
        slow_ma = close_prices.rolling(window=slow_window, min_periods=slow_window).mean()
        
        # Generate signals
        signals = pd.Series(0, index=close_prices.index, dtype=int)
        
        # Entry signals: fast MA crosses above slow MA  
        buy_condition = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
        signals[buy_condition] = 1
        
        # Exit signals: fast MA crosses below slow MA
        sell_condition = (fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))
        signals[sell_condition] = -1
        
        # Hold positions between crossovers
        signals = signals.ffill().fillna(0)
        
        return signals
    
    def _prepare_seasonal_data(self, ohlc_data: OHLCData, regime_result) -> pd.DataFrame:
        """Prepare data for seasonal analysis"""
        data = ohlc_data.dataframe.copy()  # Use .dataframe property to get pandas DataFrame
        
        # Add regime information
        if len(regime_result.hidden_states) == len(data):
            data['regime_state'] = regime_result.hidden_states
            data['regime_label'] = [regime_result.state_labels[state] for state in regime_result.hidden_states]
        else:
            # Handle length mismatch (due to feature calculation lag)
            data['regime_state'] = np.nan
            data['regime_label'] = 'unknown'
            
            valid_length = min(len(regime_result.hidden_states), len(data))
            # Create arrays for assignment
            regime_state_values = [np.nan] * len(data)
            regime_label_values = ['unknown'] * len(data)
            
            # Fill the last valid_length positions
            for i in range(valid_length):
                pos = len(data) - valid_length + i
                regime_state_values[pos] = regime_result.hidden_states[i]
                regime_label_values[pos] = regime_result.state_labels[regime_result.hidden_states[i]]
            
            data['regime_state'] = regime_state_values
            data['regime_label'] = regime_label_values
        
        # Add regime change indicator
        data['regime_change'] = (data['regime_state'] != data['regime_state'].shift(1)).astype(int)
        
        # Add persistence duration (days in current regime)
        data['duration'] = 1
        current_regime = None
        current_duration = 0
        
        for i, regime in enumerate(data['regime_state']):
            if pd.isna(regime):
                data.at[data.index[i], 'duration'] = np.nan
                continue
                
            if regime != current_regime:
                current_regime = regime
                current_duration = 1
            else:
                current_duration += 1
            
            data.at[data.index[i], 'duration'] = current_duration
        
        return data
    
    def _apply_regime_filter(
        self, 
        base_signals: pd.Series,
        regime_result,
        seasonal_data: pd.DataFrame,
        weekly_patterns: Dict,
        monthly_patterns: Dict
    ) -> pd.Series:
        """Apply regime and seasonal risk filtering to base signals"""
        
        filtered_signals = base_signals.copy()
        regime_states = seasonal_data['regime_state'].values
        regime_labels = seasonal_data['regime_label'].values
        
        # Track position state for risk management
        position_active = False
        
        for i, (date, signal) in enumerate(base_signals.items()):
            # Convert date to Timestamp if needed
            timestamp_date = pd.Timestamp(date) if hasattr(date, '__str__') else date
            
            current_regime_label = regime_labels[i] if i < len(regime_labels) else 'unknown'
            
            # Get seasonal risk context
            seasonal_risk_score = self._calculate_seasonal_risk(timestamp_date, weekly_patterns, monthly_patterns)
            
            # Entry logic: Only allow entries in favorable regimes
            if signal > 0 and not position_active:
                # Check regime filter
                if current_regime_label not in self.allowed_regimes:
                    filtered_signals.iloc[i] = 0  # Block entry
                    continue
                
                # Check seasonal risk
                if self.seasonal_risk_adjustment and seasonal_risk_score > 0.7:  # High seasonal risk
                    filtered_signals.iloc[i] = 0  # Block entry
                    continue
                
                # Allow entry
                position_active = True
                
            # Exit logic: Force exit in unfavorable regimes
            elif signal < 0 and position_active:
                # Always allow exits
                position_active = False
                
            # Risk management: Force exit if regime becomes unfavorable
            elif position_active and signal == 0:
                if current_regime_label not in self.allowed_regimes:
                    filtered_signals.iloc[i] = -1  # Force exit
                    position_active = False
                elif self.seasonal_risk_adjustment and seasonal_risk_score > 0.8:  # Very high seasonal risk
                    filtered_signals.iloc[i] = -1  # Force exit
                    position_active = False
                else:
                    # Hold position
                    filtered_signals.iloc[i] = 1 if position_active else 0
            else:
                # No signal or no position
                filtered_signals.iloc[i] = 0
        
        return filtered_signals
    
    def _calculate_seasonal_risk(
        self, 
        date: pd.Timestamp, 
        weekly_patterns: Dict, 
        monthly_patterns: Dict
    ) -> float:
        """Calculate seasonal risk score (0-1, where 1 is highest risk)"""
        risk_score = 0.0
        
        # Weekly risk component
        if 'regime_changes' in weekly_patterns:
            pattern = weekly_patterns['regime_changes']
            if pattern.is_significant:
                day_of_week = date.dayofweek
                if day_of_week in pattern.seasonal_values:
                    # Higher regime change frequency = higher risk
                    weekly_risk = pattern.seasonal_values[day_of_week]
                    risk_score += weekly_risk * 0.5  # Weight weekly patterns at 50%
        
        # Monthly risk component  
        if 'regime_changes_monthly' in monthly_patterns:
            pattern = monthly_patterns['regime_changes_monthly']
            if pattern.is_significant:
                month = date.month
                if month in pattern.seasonal_values:
                    monthly_risk = pattern.seasonal_values[month]
                    risk_score += monthly_risk * 0.5  # Weight monthly patterns at 50%
        
        return min(1.0, risk_score)  # Cap at 1.0
    
    def get_regime_analysis(self) -> Dict[str, Any]:
        """Return cached regime analysis results"""
        return self._regime_cache


class RegimeAwareRiskManager:
    """
    Risk manager that adapts position sizing based on regime and seasonal patterns.
    Similar to the reference RegimeHMMRiskManager but using our analysis modules.
    """
    
    def __init__(
        self,
        regime_detector: RegimeDetector,
        seasonality_analyzer: SeasonalityAnalyzer,
        base_position_size: float = 0.1,
        regime_adjustments: Optional[Dict[str, float]] = None
    ):
        self.regime_detector = regime_detector
        self.seasonality_analyzer = seasonality_analyzer
        self.base_position_size = base_position_size
        
        # Default regime-based position size adjustments
        self.regime_adjustments = regime_adjustments or {
            'bullish': 1.0,    # Full position size
            'neutral': 0.7,    # Reduced position size
            'bearish': 0.3     # Minimal position size
        }
        
        self.position_active = False
    
    def calculate_position_size(
        self,
        signals: pd.Series,
        log_returns: pd.Series,
        regime_result,
        seasonal_data: pd.DataFrame
    ) -> pd.Series:
        """
        Calculate dynamic position sizes based on regime and seasonal context.
        
        Returns:
            Series of position size multipliers (0-1)
        """
        position_sizes = pd.Series(0.0, index=signals.index)
        
        for i, (date, signal) in enumerate(signals.items()):
            if signal != 0:  # Only calculate for active signals
                # Get current regime
                if i < len(seasonal_data):
                    current_regime = seasonal_data['regime_label'].iloc[i]
                else:
                    current_regime = 'unknown'
                
                # Base position size from regime
                if current_regime in self.regime_adjustments:
                    regime_multiplier = self.regime_adjustments[current_regime]
                else:
                    regime_multiplier = 0.5  # Conservative default
                
                # Apply seasonal adjustment
                seasonal_risk = self._get_seasonal_risk(date, seasonal_data)
                seasonal_multiplier = max(0.3, 1.0 - seasonal_risk)  # Reduce size in high-risk periods
                
                # Calculate final position size
                final_size = self.base_position_size * regime_multiplier * seasonal_multiplier
                position_sizes.iloc[i] = min(1.0, final_size)
        
        return position_sizes
    
    def _get_seasonal_risk(self, date: pd.Timestamp, seasonal_data: pd.DataFrame) -> float:
        """Simple seasonal risk calculation based on regime change frequency"""
        # Ensure we have a Timestamp
        if not isinstance(date, pd.Timestamp):
            date = pd.Timestamp(str(date))
            
        # Use day of week as a simple seasonal indicator
        day_of_week = date.dayofweek
        
        # Calculate regime change frequency for this day of week in historical data
        if 'regime_change' in seasonal_data.columns:
            # Use pd.DatetimeIndex to access dayofweek safely
            if isinstance(seasonal_data.index, pd.DatetimeIndex):
                day_data = seasonal_data[seasonal_data.index.dayofweek == day_of_week]
                if len(day_data) > 5:  # Need minimum observations
                    change_frequency = day_data['regime_change'].mean()
                    return min(1.0, change_frequency * 2.0)  # Scale to 0-1 range
        
        return 0.5  # Default moderate risk


def analyze_regime_performance(backtest_results: Dict, regime_analysis: Dict) -> Dict[str, Any]:
    """Analyze trading performance by regime"""
    
    if not backtest_results.get('trades') or not regime_analysis:
        return {'error': 'Insufficient data for regime performance analysis'}
    
    regime_result = regime_analysis['regime_result']
    seasonal_data = regime_analysis['seasonal_data']
    
    # Map trades to regimes
    trades_by_regime = {}
    
    for trade in backtest_results['trades']:
        entry_date = trade['entry_date']
        
        # Find regime during trade entry
        if entry_date in seasonal_data.index:
            regime_label = seasonal_data.loc[entry_date, 'regime_label']
        else:
            # Find closest date
            closest_idx = seasonal_data.index.get_indexer([entry_date], method='nearest')[0]
            regime_label = seasonal_data.iloc[closest_idx]['regime_label']
        
        if regime_label not in trades_by_regime:
            trades_by_regime[regime_label] = []
        
        trades_by_regime[regime_label].append(trade['net_trade_return'])
    
    # Calculate performance by regime
    regime_performance = {}
    for regime, returns in trades_by_regime.items():
        returns_array = np.array(returns)
        regime_performance[regime] = {
            'num_trades': len(returns),
            'total_return': np.sum(returns_array),
            'mean_return': np.mean(returns_array),
            'std_return': np.std(returns_array) if len(returns) > 1 else 0.0,
            'win_rate': np.sum(returns_array > 0) / len(returns) if len(returns) > 0 else 0.0,
            'profit_factor': (np.sum(returns_array[returns_array > 0]) / 
                            abs(np.sum(returns_array[returns_array < 0]))) 
                           if np.any(returns_array < 0) else np.inf
        }
    
    return {
        'trades_by_regime': trades_by_regime,
        'regime_performance': regime_performance,
        'total_trades': len(backtest_results['trades']),
        'regimes_detected': list(regime_result.state_labels.values())
    }


def plot_regime_analysis(
    ohlc_data: OHLCData, 
    regime_result, 
    signals: pd.Series,
    save_path: Optional[str] = None
):
    """Plot comprehensive regime analysis similar to reference code"""
    
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    
    # Plot 1: Price with regime coloring
    ax1 = axes[0]
    close_prices = ohlc_data['Close']
    
    # Create regime colors using a basic color cycle
    n_states = regime_result.selected_n_states
    color_list = ['blue', 'orange', 'green', 'red', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    regime_colors = {state: color_list[i % len(color_list)] for i, state in enumerate(sorted(regime_result.state_labels.keys()))}
    
    # Plot prices colored by regime - fix indexing issue
    valid_length = min(len(regime_result.hidden_states), len(close_prices))
    plot_data = close_prices.iloc[-valid_length:].copy()
    plot_regimes = regime_result.hidden_states[-valid_length:]
    
    for state in regime_colors:
        # Create boolean mask properly
        mask = (plot_regimes == state)
        if np.any(mask):
            state_label = regime_result.state_labels[state]
            # Use .loc with boolean indexing
            masked_dates = plot_data.index[mask]
            masked_prices = plot_data.loc[masked_dates]
            
            ax1.scatter(
                masked_dates, 
                masked_prices, 
                c=regime_colors[state], 
                alpha=0.6, 
                s=20,
                label=f'{state_label.title()} Regime'
            )
    
    ax1.set_title(f'Price Action by HMM Regime ({n_states} states)')
    ax1.set_ylabel('Price')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Regime sequence over time
    ax2 = axes[1]
    regime_sequence = pd.Series(plot_regimes, index=plot_data.index)
    
    for state in regime_colors:
        mask = (regime_sequence == state)
        if np.any(mask):
            state_label = regime_result.state_labels[state]
            masked_dates = regime_sequence.index[mask]
            masked_states = regime_sequence.loc[masked_dates]
            
            ax2.scatter(
                masked_dates,
                masked_states,
                c=regime_colors[state],
                alpha=0.8,
                s=30,
                label=f'{state_label.title()}'
            )
    
    ax2.set_title('Regime Sequence Over Time')
    ax2.set_ylabel('Regime State')
    ax2.set_ylim(-0.5, n_states - 0.5)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Trading signals with regime context
    ax3 = axes[2]
    
    # Plot signals - reindex to match plot_data
    signal_data = signals.reindex(plot_data.index, fill_value=0)
    
    buy_mask = (signal_data == 1)
    sell_mask = (signal_data == -1)
    
    if np.any(buy_mask):
        buy_dates = signal_data.index[buy_mask]
        buy_prices = plot_data.loc[buy_dates]
        ax3.scatter(
            buy_dates,
            buy_prices,
            marker='^', 
            color='green', 
            s=100, 
            label='Buy Signal',
            alpha=0.8
        )
    
    if np.any(sell_mask):
        sell_dates = signal_data.index[sell_mask]
        sell_prices = plot_data.loc[sell_dates]
        ax3.scatter(
            sell_dates,
            sell_prices,
            marker='v', 
            color='red', 
            s=100, 
            label='Sell Signal',
            alpha=0.8
        )
    
    # Background coloring by regime - simplified approach
    for state in regime_colors:
        mask = (plot_regimes == state)
        if np.any(mask):
            state_label = regime_result.state_labels[state]
            state_dates = plot_data.index[mask]
            
            # Plot as vertical lines instead of spans to avoid indexing issues
            for date in state_dates[::5]:  # Sample every 5th point to avoid clutter
                ax3.axvline(
                    x=date,
                    alpha=0.1,
                    color=regime_colors[state],
                    linewidth=1
                )
    
    # Plot price line
    ax3.plot(plot_data.index, plot_data, 'k-', alpha=0.7, linewidth=1, label='Price')
    ax3.set_title('Trading Signals with Regime Context')
    ax3.set_ylabel('Price')
    ax3.set_xlabel('Date')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Regime analysis plot saved to: {save_path}")
    
    plt.show()


def analyze_seasonal_patterns(weekly_patterns: Dict, monthly_patterns: Dict) -> Dict[str, Any]:
    """Provide detailed analysis of detected seasonal patterns"""
    
    analysis = {
        'weekly_analysis': {},
        'monthly_analysis': {},
        'recommendations': []
    }
    
    # Analyze weekly patterns
    for pattern_name, pattern in weekly_patterns.items():
        if pattern.is_significant:
            day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            
            if pattern.pattern_metric == 'regime_changes':
                # Find days with highest/lowest regime change frequency
                sorted_days = sorted(pattern.seasonal_values.items(), key=lambda x: x[1])
                most_stable_day = day_names[sorted_days[0][0]]
                most_volatile_day = day_names[sorted_days[-1][0]]
                
                analysis['weekly_analysis'][pattern_name] = {
                    'type': 'Regime Change Frequency',
                    'most_stable_day': most_stable_day,
                    'most_volatile_day': most_volatile_day,
                    'stability_ratio': sorted_days[0][1] / sorted_days[-1][1],
                    'pattern_strength': pattern.pattern_strength,
                    'p_value': pattern.p_value
                }
                
                analysis['recommendations'].append(
                    f"Avoid new positions on {most_volatile_day}s (high regime change risk)"
                )
                analysis['recommendations'].append(
                    f"Consider larger positions on {most_stable_day}s (regime stability)"
                )
    
    # Analyze monthly patterns
    for pattern_name, pattern in monthly_patterns.items():
        if pattern.is_significant:
            month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            
            if pattern.pattern_metric == 'persistence_duration':
                # Find months with longest/shortest regime persistence
                sorted_months = sorted(pattern.seasonal_values.items(), key=lambda x: x[1])
                shortest_persistence_month = month_names[sorted_months[0][0] - 1]
                longest_persistence_month = month_names[sorted_months[-1][0] - 1]
                
                analysis['monthly_analysis'][pattern_name] = {
                    'type': 'Regime Persistence Duration',
                    'shortest_persistence_month': shortest_persistence_month,
                    'longest_persistence_month': longest_persistence_month,
                    'persistence_ratio': sorted_months[-1][1] / sorted_months[0][1],
                    'pattern_strength': pattern.pattern_strength,
                    'p_value': pattern.p_value
                }
                
                analysis['recommendations'].append(
                    f"Expect frequent regime changes in {shortest_persistence_month}"
                )
                analysis['recommendations'].append(
                    f"Expect stable regimes in {longest_persistence_month}"
                )
    
    return analysis


def main():
    """Main execution function demonstrating HMM regime detection with seasonal risk management"""
    
    print("🚀 HMM Regime Detection with Seasonal Risk Management")
    print("=" * 60)
    
    # Configuration - Extended time period for more trades
    symbol = "BTC-USD"
    start_date = datetime(2015, 1, 1).date()  # Extended to 9 years
    end_date = datetime(2024, 1, 1).date()
    
    print(f"Analyzing {symbol} from {start_date} to {end_date}")
    
    # Step 1: Fetch and prepare data
    print("\n📊 Step 1: Fetching and preparing data...")
    data_fetcher = DataFetcher()
    
    try:
        df = data_fetcher.get_historical(symbol, start_date, end_date, return_ohlc_data=False)
        print(f"   Fetched {len(df)} daily bars")
        
        # Create OHLCData object - ensure we pass a DataFrame
        if isinstance(df, pd.DataFrame):
            ohlc_data = create_ohlc_data(dataframe=df, symbol=symbol, timeframe="1d", log_space=False)
            print(f"   Created OHLCData with {len(ohlc_data.data)} bars")
        else:
            print(f"   Error: Expected DataFrame but got {type(df)}")
            return
        
    except Exception as e:
        print(f"   Error fetching data: {e}")
        return
    
    # Step 2: Initialize regime-aware strategy
    print("\n🎯 Step 2: Initializing regime-aware strategy...")
    
    strategy_params = {
        'fast_window': 10,
        'slow_window': 30,
        'volatility_window': 20,
        'momentum_window': 10,
        'allowed_regimes': ['bullish', 'neutral_bullish'],  # More selective - exclude neutral_bearish 
        'regime_confidence_threshold': 0.7,
        'seasonal_risk_adjustment': True  # Enable seasonal filtering to see more filtering
    }
    
    regime_strategy = RegimeAwareStrategy(strategy_params)
    print(f"   Strategy configured with regime filtering: {strategy_params['allowed_regimes']}")
    print(f"   Seasonal risk adjustment: {'Enabled' if strategy_params['seasonal_risk_adjustment'] else 'Disabled'}")
    
    # Step 3: Generate regime-aware signals
    print("\n🔮 Step 3: Generating regime-aware trading signals...")
    try:
        signals = regime_strategy.generate_signals(ohlc_data)
        regime_analysis = regime_strategy.get_regime_analysis()
        
        signal_counts = {
            'buy_signals': np.sum(signals == 1),
            'sell_signals': np.sum(signals == -1),
            'hold_periods': np.sum(signals == 0)
        }
        print(f"   Generated signals: {signal_counts}")
        
        # Print detailed regime characteristics if analysis is available
        if regime_analysis and 'regime_result' in regime_analysis:
            regime_result = regime_analysis['regime_result']
            
            # Get the original features used for analysis
            from src.analysis.features import FeatureEngineer, FeatureConfig
            feature_engineer = FeatureEngineer(FeatureConfig())
            features = feature_engineer.extract_features(ohlc_data.data)
            
            # Create a temporary detector instance to use the print method
            from src.analysis import RegimeDetector
            temp_detector = RegimeDetector()
            temp_detector.print_state_characteristics(regime_result, features)
        
    except Exception as e:
        print(f"   Error generating signals: {e}")
        return
    
    # Step 4: Run backtests (with and without regime filtering)
    print("\n📈 Step 4: Running comparative backtests...")
    
    # Calculate log returns
    log_returns = compute_log_returns(ohlc_data['Close'])
    
    # Backtest with regime filtering
    backtester_regime = Backtester(
        initial_capital=10000,
        estimated_trade_size_pct=0.1,
        slippage=0.001,
        commission=0.001,
        dynamic_stepping=True
    )
    
    regime_results = backtester_regime.run_backtest(signals, log_returns)
    
    # Backtest without regime filtering (baseline MA strategy)
    baseline_strategy = MovingAverageCrossStrategy({
        'fast_window': strategy_params['fast_window'],
        'slow_window': strategy_params['slow_window']
    })
    
    baseline_signals = baseline_strategy.generate_signals(ohlc_data)
    baseline_results = backtester_regime.run_backtest(baseline_signals, log_returns)
    
    print(f"   Regime-aware trades: {regime_results['num_trades']}")
    print(f"   Baseline trades: {baseline_results['num_trades']}")
    
    # Calculate filtering effectiveness
    if baseline_results['num_trades'] > 0:
        filtering_rate = 1.0 - (regime_results['num_trades'] / baseline_results['num_trades'])
        print(f"   Filtering rate: {filtering_rate:.1%} (filtered out {baseline_results['num_trades'] - regime_results['num_trades']} trades)")
    
    # Step 5: Performance analysis
    print("\n📊 Step 5: Performance analysis...")
    
    # Calculate performance metrics
    if len(regime_results['trade_returns']) > 0:
        regime_performance = calculate_performance_metrics(
            regime_results['trade_returns'], 'egm', 'log'
        )
    else:
        regime_performance = 0.0
    
    if len(baseline_results['trade_returns']) > 0:
        baseline_performance = calculate_performance_metrics(
            baseline_results['trade_returns'], 'egm', 'log'
        )
    else:
        baseline_performance = 0.0
    
    print(f"   Regime-aware performance: {regime_performance:.4f}")
    print(f"   Baseline performance: {baseline_performance:.4f}")
    print(f"   Improvement: {regime_performance - baseline_performance:.4f}")
    
    # Calculate win rates
    if len(regime_results['trade_returns']) > 0:
        regime_win_rate = np.sum(np.array(regime_results['trade_returns']) > 0) / len(regime_results['trade_returns'])
        print(f"   Regime-aware win rate: {regime_win_rate:.1%}")
    
    if len(baseline_results['trade_returns']) > 0:
        baseline_win_rate = np.sum(np.array(baseline_results['trade_returns']) > 0) / len(baseline_results['trade_returns'])
        print(f"   Baseline win rate: {baseline_win_rate:.1%}")
    
    # Step 6: Regime-specific performance analysis
    print("\n🔍 Step 6: Regime-specific performance analysis...")
    
    if regime_analysis and len(regime_results['trades']) > 0:
        regime_perf_analysis = analyze_regime_performance(regime_results, regime_analysis)
        
        if 'regime_performance' in regime_perf_analysis:
            print("   Performance by regime:")
            for regime, perf in regime_perf_analysis['regime_performance'].items():
                print(f"     {regime.title()}: {perf['num_trades']} trades, "
                     f"mean return: {perf['mean_return']:.4f}, "
                     f"win rate: {perf['win_rate']:.2%}")
    
    # Step 7: Detailed seasonal pattern analysis  
    print("\n📅 Step 7: Detailed seasonal pattern analysis...")
    
    if regime_analysis and 'weekly_patterns' in regime_analysis:
        weekly_patterns = regime_analysis['weekly_patterns']
        monthly_patterns = regime_analysis['monthly_patterns']
        
        # Get detailed pattern analysis
        pattern_analysis = analyze_seasonal_patterns(weekly_patterns, monthly_patterns)
        
        significant_weekly = [p for p in weekly_patterns.values() if p.is_significant]
        significant_monthly = [p for p in monthly_patterns.values() if p.is_significant]
        
        print(f"   Significant weekly patterns: {len(significant_weekly)}")
        print(f"   Significant monthly patterns: {len(significant_monthly)}")
        
        # Show detailed weekly analysis
        if pattern_analysis['weekly_analysis']:
            print("\n   📅 Weekly Pattern Details:")
            for pattern_name, analysis in pattern_analysis['weekly_analysis'].items():
                print(f"     • {analysis['type']}:")
                print(f"       - Most stable day: {analysis['most_stable_day']}")
                print(f"       - Most volatile day: {analysis['most_volatile_day']}")
                print(f"       - Stability ratio: {analysis['stability_ratio']:.3f}")
                print(f"       - Statistical significance: p={analysis['p_value']:.3f}")
        
        # Show detailed monthly analysis
        if pattern_analysis['monthly_analysis']:
            print("\n   📅 Monthly Pattern Details:")
            for pattern_name, analysis in pattern_analysis['monthly_analysis'].items():
                print(f"     • {analysis['type']}:")
                print(f"       - Shortest persistence: {analysis['shortest_persistence_month']}")
                print(f"       - Longest persistence: {analysis['longest_persistence_month']}")
                print(f"       - Persistence ratio: {analysis['persistence_ratio']:.3f}")
                print(f"       - Statistical significance: p={analysis['p_value']:.3f}")
        
        # Show recommendations
        if pattern_analysis['recommendations']:
            print("\n   💡 Trading Recommendations:")
            for rec in pattern_analysis['recommendations']:
                print(f"     • {rec}")
    
    # Step 8: Advanced risk management demonstration
    print("\n⚠️  Step 8: Advanced risk management with position sizing...")
    
    try:
        if len(regime_results['trade_returns']) >= 10:  # Need minimum trades
            # Apply LSM position sizing to regime-filtered trades
            log_returns_matrix = np.array(regime_results['trade_returns']).reshape(-1, 1)
            
            sizing_result = find_optimal_f(
                log_returns_matrix=log_returns_matrix,
                n_clusters=5,
                max_dd_threshold=0.15,
                use_car=True,
                car_confidence=0.95,
                optimization_method='scipy'
            )
            
            if sizing_result['success'] and sizing_result['constraint_satisfied']:
                optimal_f = sizing_result['optimal_f_vector'][0]
                print(f"   Optimal position size (f): {optimal_f:.3f} ({optimal_f*100:.1f}% of capital)")
                print(f"   Risk constraint satisfied: {sizing_result['constraint_type']} = {sizing_result['constraint_value']:.3f}")
                
                # Calculate sized performance
                from src.metrics import compute_hpr
                sized_hprs = compute_hpr(
                    np.array(regime_results['trade_returns']), 
                    optimal_f, 
                    1.0  # Using simplified largest loss
                )
                sized_simple_returns = sized_hprs - 1.0
                sized_performance = calculate_performance_metrics(sized_simple_returns, 'egm', 'simple')
                
                print(f"   Unsized performance: {regime_performance:.4f}")
                print(f"   Sized performance: {sized_performance:.4f}")
                print(f"   Position sizing benefit: {sized_performance - regime_performance:.4f}")
            else:
                print(f"   Position sizing failed: {sizing_result.get('error', 'Unknown error')}")
        else:
            print(f"   Insufficient trades ({len(regime_results['trade_returns'])}) for position sizing analysis")
    
    except Exception as e:
        print(f"   Error in position sizing: {e}")
    
    # Step 9: Visualization
    print("\n🎨 Step 9: Creating regime analysis visualization...")
    
    try:
        if regime_analysis and 'regime_result' in regime_analysis:
            plot_regime_analysis(
                ohlc_data, 
                regime_analysis['regime_result'], 
                signals,
                save_path=f"regime_analysis_{symbol.replace('-', '_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.png"
            )
        else:
            print("   Skipping visualization - no regime analysis available")
    
    except Exception as e:
        print(f"   Error creating visualization: {e}")
    
    # Summary
    print("\n" + "=" * 60)
    print("🎯 SUMMARY")
    print("=" * 60)
    
    if regime_analysis and 'regime_result' in regime_analysis:
        regime_result = regime_analysis['regime_result']
        print(f"📊 HMM Analysis:")
        print(f"   • {regime_result.selected_n_states} regime states detected")
        print(f"   • Current regime: {regime_result.current_state_label}")
        print(f"   • States: {', '.join(regime_result.state_labels.values())}")
    
    print(f"\n📈 Trading Performance:")
    print(f"   • Regime-aware: {regime_results['num_trades']} trades, performance: {regime_performance:.4f}")
    print(f"   • Baseline MA: {baseline_results['num_trades']} trades, performance: {baseline_performance:.4f}")
    print(f"   • Improvement: {regime_performance - baseline_performance:.4f}")
    
    if baseline_results['num_trades'] > 0:
        filtering_rate = 1.0 - (regime_results['num_trades'] / baseline_results['num_trades'])
        print(f"   • Filtering effectiveness: {filtering_rate:.1%} trades filtered")
    
    if regime_analysis and 'weekly_patterns' in regime_analysis:
        weekly_sig = sum(1 for p in regime_analysis['weekly_patterns'].values() if p.is_significant)
        monthly_sig = sum(1 for p in regime_analysis['monthly_patterns'].values() if p.is_significant)
        print(f"\n📅 Seasonal Patterns:")
        print(f"   • Significant weekly patterns: {weekly_sig}")
        print(f"   • Significant monthly patterns: {monthly_sig}")
    
    print(f"\n⚠️  Risk Management:")
    print(f"   • Regime filtering active: {strategy_params['allowed_regimes']}")
    print(f"   • Seasonal adjustment: {'Enabled' if strategy_params['seasonal_risk_adjustment'] else 'Disabled'}")
    print(f"   • Dynamic position sizing: Applied when sufficient trade data available")
    
    print("\n✅ Analysis complete!")


if __name__ == "__main__":
    main() 