"""
Features Module

OHLCV feature engineering for HMM-based regime detection.
Extracts financial features from OHLC data for Hidden Markov Model analysis.
"""

import numpy as np
import pandas as pd
from typing import Union, Optional
from dataclasses import dataclass

from src.core.preprocessing import OHLCData


@dataclass
class FeatureConfig:
    """Configuration for feature engineering"""
    volatility_window: int = 20
    momentum_window: int = 10
    volume_smooth_window: int = 5
    spread_smooth_window: int = 3


class FeatureEngineer:
    """
    OHLCV feature engineering for regime detection.
    
    Extracts features:
    1. Return: Log return of close prices
    2. Volatility: Rolling standard deviation of returns
    3. Volume Change: Log change in volume
    4. Momentum: Rolling return (price change over N periods)
    5. Spread: Normalized high-low spread
    """
    
    def __init__(self, config: Optional[FeatureConfig] = None):
        """
        Initialize feature engineer.
        
        Args:
            config: Feature configuration, uses defaults if None
        """
        self.config = config or FeatureConfig()
    
    def extract_features(
        self, 
        data: Union[pd.DataFrame, OHLCData],
        config_override: Optional[FeatureConfig] = None
    ) -> pd.DataFrame:
        """
        Extract OHLCV features for HMM regime detection.
        
        Args:
            data: OHLC data (DataFrame or OHLCData object)
            config_override: Optional config override for this extraction
            
        Returns:
            DataFrame with engineered features
        """
        config = config_override or self.config
        
        # Handle OHLCData input - work in price space
        if isinstance(data, OHLCData):
            df = data.to_price_space().data
        else:
            df = data
        
        # Validate required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Initialize features DataFrame
        features = pd.DataFrame(index=df.index)
        
        # Feature 1: Returns (log returns)
        features['return'] = df['Close'].apply(np.log).diff()
        
        # Feature 2: Volatility (rolling standard deviation of returns)
        features['volatility'] = features['return'].rolling(
            window=config.volatility_window, 
            min_periods=max(1, config.volatility_window // 4)
        ).std()
        
        # Feature 3: Volume Change (log change in volume)
        # Handle zero volume by adding small epsilon
        volume_safe = df['Volume'].replace(0, np.nan).fillna(df['Volume'].median())
        features['volume_change'] = volume_safe.apply(np.log).diff()
        
        # Smooth volume change to reduce noise
        features['volume_change'] = features['volume_change'].rolling(
            window=config.volume_smooth_window,
            min_periods=1
        ).mean()
        
        # Feature 4: Momentum (rolling return over momentum_window periods)
        features['momentum'] = df['Close'].pct_change(config.momentum_window)
        
        # Feature 5: Spread (normalized high-low range)
        raw_spread = (df['High'] - df['Low']) / df['Close']
        features['spread'] = raw_spread.rolling(
            window=config.spread_smooth_window,
            min_periods=1
        ).mean()
        
        # Clean features - remove NaN and infinite values
        features = features.replace([np.inf, -np.inf], np.nan)
        
        # Forward fill limited NaN values at the beginning
        max_fill = max(config.volatility_window, config.momentum_window)
        for col in features.columns:
            # Only forward fill the first few rows, not all NaNs
            first_valid = features[col].first_valid_index()
            if first_valid is not None:
                first_valid_pos = features.index.get_loc(first_valid)
                # Handle case where get_loc returns slice or array
                if isinstance(first_valid_pos, int) and first_valid_pos <= max_fill:
                    # Fill only the initial NaNs before first valid value
                    features.loc[features.index[:first_valid_pos], col] = features[col].iloc[first_valid_pos]
        
        # Drop remaining rows with any NaN values
        features_clean = features.dropna()
        
        if len(features_clean) == 0:
            raise ValueError("No valid features after cleaning. Check input data quality.")
        
        return features_clean
    
    def validate_features(self, features: pd.DataFrame) -> bool:
        """
        Validate that features are suitable for HMM fitting.
        
        Args:
            features: Feature DataFrame
            
        Returns:
            True if features are valid
        """
        if len(features) < 50:
            raise ValueError(f"Insufficient data: {len(features)} rows. Need at least 50 for HMM fitting.")
        
        # Check for infinite or extremely large values
        for col in features.columns:
            if features[col].abs().max() > 1e6:
                raise ValueError(f"Feature {col} contains extremely large values. Check data scaling.")
        
        # Check feature variance (constant features break HMM)
        for col in features.columns:
            if features[col].std() < 1e-8:
                raise ValueError(f"Feature {col} has zero variance. Remove constant features.")
        
        return True 