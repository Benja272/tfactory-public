"""
Preprocessing Module

Data preprocessing functions including logarithmic returns calculation and signal alignment.
All backtesting works with logarithmic differences, not raw prices.
"""

from typing import Tuple
import pandas as pd
import numpy as np


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """
    Calculates logarithmic price differences
    
    Args:
        prices: Series of price data
        
    Returns:
        Series of logarithmic returns (log differences)
        
    Example:
        >>> prices = pd.Series([100, 110, 105, 115])
        >>> returns = compute_log_returns(prices)
        >>> # Returns log(110/100), log(105/110), log(115/105)
    """
    if prices.empty:
        return pd.Series(dtype=float)
    
    log_returns = (prices / prices.shift(1)).apply(np.log)
    
    return log_returns.dropna()


def align_signals_and_prices(
    signals: pd.Series, 
    log_returns: pd.Series
) -> Tuple[pd.Series, pd.Series]:
    """
    Synchronizes signals and log returns series temporally
    
    Note: Despite the function name mentioning 'prices', this function
    now works with log returns as the second parameter for backtesting.
    
    Args:
        signals: Series of trading signals
        log_returns: Series of logarithmic returns (not raw prices)
        
    Returns:
        Tuple of (aligned_signals, aligned_log_returns)
        
    Example:
        >>> signals = pd.Series([1, 0, -1], index=['2023-01-01', '2023-01-02', '2023-01-03'])
        >>> log_returns = pd.Series([0.095, -0.048, 0.091], index=['2023-01-01', '2023-01-02', '2023-01-03'])
        >>> aligned_signals, aligned_returns = align_signals_and_prices(signals, log_returns)
    """
    # Ensure both series have datetime index
    if not isinstance(signals.index, pd.DatetimeIndex):
        signals.index = pd.to_datetime(signals.index)
    
    if not isinstance(log_returns.index, pd.DatetimeIndex):
        log_returns.index = pd.to_datetime(log_returns.index)
    
    # Find common dates
    common_dates = signals.index.intersection(log_returns.index)
    
    if len(common_dates) == 0:
        raise ValueError("No common dates found between signals and log returns")
    
    # Align both series to common dates
    aligned_signals = signals.loc[common_dates].sort_index()
    aligned_log_returns = log_returns.loc[common_dates].sort_index()
    
    return aligned_signals, aligned_log_returns


def validate_data_quality(data: pd.DataFrame) -> dict:
    """
    Validates data quality and reports issues
    
    Args:
        data: DataFrame with OHLCV data
        
    Returns:
        Dictionary with validation results
    """
    validation_report = {
        'total_rows': len(data),
        'missing_values': data.isnull().sum().to_dict(),
        'duplicate_dates': data.index.duplicated().sum(),
        'date_gaps': None,
        'price_anomalies': None
    }
    
    # Check for date gaps (more than 1 day for daily data)
    if len(data) > 1:
        date_diff = data.index.to_series().diff()
        expected_freq = pd.Timedelta(days=1)  # Assuming daily data
        gaps = (date_diff > expected_freq * 1.5).sum()  # Allow for weekends
        validation_report['date_gaps'] = gaps
    
    # Check for price anomalies (extreme price movements)
    if 'Close' in data.columns:
        price_changes = data['Close'].pct_change().abs()
        extreme_moves = (price_changes > 0.5).sum()  # >50% daily moves
        validation_report['price_anomalies'] = extreme_moves
    elif 'close' in data.columns:
        price_changes = data['close'].pct_change().abs()
        extreme_moves = (price_changes > 0.5).sum()  # >50% daily moves
        validation_report['price_anomalies'] = extreme_moves
    
    return validation_report


def fill_missing_data(
    data: pd.DataFrame, 
    method: str = 'forward_fill'
) -> pd.DataFrame:
    """
    Fills missing data using specified method
    
    Args:
        data: DataFrame with potential missing values
        method: Method to use ('forward_fill', 'interpolate', 'drop')
        
    Returns:
        DataFrame with missing data handled
    """
    data_filled = data.copy()
    
    if method == 'forward_fill':
        data_filled = data_filled.ffill()
    elif method == 'interpolate':
        data_filled = data_filled.interpolate(method='linear')
    elif method == 'drop':
        data_filled = data_filled.dropna()
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return data_filled 