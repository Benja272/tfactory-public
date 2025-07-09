"""
Seasonality Analysis Module - Phase 7.3

Weekly and monthly pattern detection for regime changes and persistence.
Provides seasonal quantile adjustments and cross-asset seasonality analysis.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from scipy import stats

# Import RegimeAnalysisResult for direct integration
from .regime_detection import RegimeAnalysisResult
from src.core.preprocessing import OHLCData


@dataclass
class SeasonalPattern:
    """Detected seasonal pattern in regime behavior"""
    pattern_type: str  # 'weekly', 'monthly', 'quarterly'
    pattern_metric: str  # 'regime_changes', 'persistence_duration', 'indicator_values'
    seasonal_values: Dict[Union[int, str], float]  # season -> average value
    pattern_strength: float  # 0-1, strength of seasonality
    p_value: float  # Statistical significance
    is_significant: bool


@dataclass 
class SeasonalityTestResult:
    """Results from seasonality testing"""
    season_type: str  # 'weekly', 'monthly'
    h_statistic: float  # Kruskal-Wallis H statistic
    p_value: float
    is_seasonal: bool
    seasonal_patterns: Dict[int, float]  # season -> mean value
    effect_size: float  # Eta squared


@dataclass
class SeasonalQuantiles:
    """Seasonal quantile adjustments"""
    indicator: str
    base_quantile: float
    seasonal_adjustments: Dict[str, Dict[int, float]]  # season_type -> season -> quantile
    adjustment_strength: float  # How much seasonality affects quantiles


class SeasonalityAnalyzer:
    """
    Analyzes seasonal patterns in regime behavior and provides seasonal adjustments.
    
    Detects:
    - Weekly patterns (day-of-week effects)
    - Monthly patterns (month-of-year, week-of-month)
    - Seasonal persistence differences
    - Cross-asset seasonal correlations
    """
    
    def __init__(
        self,
        min_observations_per_season: int = 10,
        significance_level: float = 0.05
    ):
        """
        Initialize seasonality analyzer.
        
        Args:
            min_observations_per_season: Minimum observations needed per season
            significance_level: Significance level for seasonal tests
        """
        self.min_observations_per_season = min_observations_per_season
        self.significance_level = significance_level
        
    def analyze_weekly_patterns(
        self,
        regime_data: pd.DataFrame,
        pattern_types: Optional[List[str]] = None
    ) -> Dict[str, SeasonalPattern]:
        """
        Analyze weekly (day-of-week) patterns in regime behavior.
        
        Args:
            regime_data: DataFrame with regime information and timestamps
            pattern_types: Types of patterns to analyze
            
        Returns:
            Dictionary mapping pattern type to SeasonalPattern
        """
        if pattern_types is None:
            pattern_types = ['regime_changes', 'persistence_duration']
            
        patterns = {}
        
        # Ensure we have datetime index
        if not isinstance(regime_data.index, pd.DatetimeIndex):
            regime_data.index = pd.to_datetime(regime_data.index)
            
        # Add day of week
        regime_data['dayofweek'] = regime_data.index.dayofweek
        
        for pattern_type in pattern_types:
            if pattern_type == 'regime_changes':
                pattern = self._analyze_regime_change_seasonality(
                    regime_data, 'weekly', 'dayofweek'
                )
            elif pattern_type == 'persistence_duration':
                pattern = self._analyze_persistence_seasonality(
                    regime_data, 'weekly', 'dayofweek'
                )
            else:
                continue
                
            if pattern:
                patterns[pattern_type] = pattern
                
        return patterns
    
    def analyze_monthly_patterns(
        self,
        regime_data: pd.DataFrame,
        pattern_types: Optional[List[str]] = None,
        include_week_of_month: bool = True
    ) -> Dict[str, SeasonalPattern]:
        """
        Analyze monthly patterns in regime behavior.
        
        Args:
            regime_data: DataFrame with regime information
            pattern_types: Types of patterns to analyze
            include_week_of_month: Whether to analyze week-of-month patterns
            
        Returns:
            Dictionary mapping pattern type to SeasonalPattern
        """
        if pattern_types is None:
            pattern_types = ['regime_changes', 'persistence_duration']
            
        patterns = {}
        
        # Ensure datetime index
        if not isinstance(regime_data.index, pd.DatetimeIndex):
            regime_data.index = pd.to_datetime(regime_data.index)
            
        # Add temporal features
        regime_data['month'] = regime_data.index.month
        if include_week_of_month:
            regime_data['week_of_month'] = (regime_data.index.day - 1) // 7 + 1
            
        # Analyze month-of-year patterns
        for pattern_type in pattern_types:
            if pattern_type == 'regime_changes':
                pattern = self._analyze_regime_change_seasonality(
                    regime_data, 'monthly', 'month'
                )
            elif pattern_type == 'persistence_duration':
                pattern = self._analyze_persistence_seasonality(
                    regime_data, 'monthly', 'month'
                )
            else:
                continue
                
            if pattern:
                patterns[f"{pattern_type}_monthly"] = pattern
                
        # Analyze week-of-month patterns if requested
        if include_week_of_month:
            for pattern_type in pattern_types:
                if pattern_type == 'regime_changes':
                    pattern = self._analyze_regime_change_seasonality(
                        regime_data, 'week_of_month', 'week_of_month'
                    )
                elif pattern_type == 'persistence_duration':
                    pattern = self._analyze_persistence_seasonality(
                        regime_data, 'week_of_month', 'week_of_month'  
                    )
                else:
                    continue
                    
                if pattern:
                    patterns[f"{pattern_type}_week_of_month"] = pattern
                    
        return patterns
    
    def calculate_seasonal_quantiles(
        self,
        indicator_data: pd.DataFrame,
        seasons: Optional[List[str]] = None,
        base_quantile: float = 0.5
    ) -> Dict[str, SeasonalQuantiles]:
        """
        Calculate seasonally adjusted quantile thresholds.
        
        Args:
            indicator_data: DataFrame with indicator values
            seasons: Season types to calculate ('weekly', 'monthly')
            base_quantile: Base quantile level
            
        Returns:
            Dictionary mapping indicator to SeasonalQuantiles
        """
        if seasons is None:
            seasons = ['weekly', 'monthly']
            
        seasonal_quantiles = {}
        
        # Ensure datetime index
        if not isinstance(indicator_data.index, pd.DatetimeIndex):
            indicator_data.index = pd.to_datetime(indicator_data.index)
            
        for indicator in indicator_data.columns:
            if indicator_data[indicator].isna().all():
                continue
                
            adjustments = {}
            total_adjustment_strength = 0.0
            
            for season_type in seasons:
                if season_type == 'weekly':
                    season_col = pd.Series(indicator_data.index.dayofweek, index=indicator_data.index)
                    season_name = 'dayofweek'
                elif season_type == 'monthly':
                    season_col = pd.Series(indicator_data.index.month, index=indicator_data.index)
                    season_name = 'month'
                else:
                    continue
                    
                # Calculate quantiles per season
                seasonal_quantile_values = {}
                season_counts = {}
                
                for season_value in sorted(season_col.unique()):
                    season_mask = season_col == season_value
                    season_data = indicator_data[indicator][season_mask].dropna()
                    
                    if len(season_data) >= self.min_observations_per_season:
                        seasonal_quantile_values[int(season_value)] = float(
                            season_data.quantile(base_quantile)
                        )
                        season_counts[int(season_value)] = len(season_data)
                
                if len(seasonal_quantile_values) >= 2:
                    # Test if seasonal differences are significant
                    test_result = self._test_seasonal_quantile_differences(
                        indicator_data[indicator],
                        season_col,
                        base_quantile
                    )
                    
                    if test_result['is_significant']:
                        adjustments[season_type] = seasonal_quantile_values
                        total_adjustment_strength += test_result['effect_size']
                        
            if adjustments:
                seasonal_quantiles[indicator] = SeasonalQuantiles(
                    indicator=indicator,
                    base_quantile=base_quantile,
                    seasonal_adjustments=adjustments,
                    adjustment_strength=min(1.0, total_adjustment_strength)
                )
                
        return seasonal_quantiles
    
    
    def _analyze_regime_change_seasonality(
        self,
        regime_data: pd.DataFrame,
        pattern_name: str,
        season_column: str
    ) -> Optional[SeasonalPattern]:
        """Analyze seasonality in regime change frequency"""
        
        if 'regime_change' not in regime_data.columns:
            return None
            
        # Count regime changes per season
        seasonal_changes = {}
        seasonal_counts = {}
        
        for season in sorted(regime_data[season_column].unique()):
            season_data = regime_data[regime_data[season_column] == season]
            season_data_length = len(season_data)
            if season_data_length >= self.min_observations_per_season:
                changes = season_data['regime_change'].sum()
                seasonal_changes[int(season)] = float(changes) / season_data_length
                seasonal_counts[int(season)] = season_data_length
                
        if len(seasonal_changes) < 2:
            return None
            
        # Test significance
        groups = []
        for season in seasonal_changes:
            season_data = regime_data[regime_data[season_column] == season]['regime_change']
            groups.append(season_data.values)
            
        try:
            _, p_value = stats.kruskal(*groups)
        except:
            p_value = 1.0
            
        # Calculate pattern strength (coefficient of variation)
        values = list(seasonal_changes.values())
        pattern_strength = np.std(values) / np.mean(values) if np.mean(values) > 0 else 0
        
        return SeasonalPattern(
            pattern_type=pattern_name,
            pattern_metric='regime_changes',
            seasonal_values=seasonal_changes,
            pattern_strength=float(min(1.0, float(pattern_strength))),
            p_value=float(p_value),
            is_significant=(p_value < self.significance_level)
        )
    
    def _analyze_persistence_seasonality(
        self,
        regime_data: pd.DataFrame,
        pattern_name: str,
        season_column: str
    ) -> Optional[SeasonalPattern]:
        """Analyze seasonality in regime persistence duration"""
        
        if 'duration' not in regime_data.columns:
            return None
            
        # Calculate average duration per season
        seasonal_durations = {}
        
        for season in sorted(regime_data[season_column].unique()):
            season_data = regime_data[regime_data[season_column] == season]['duration']
            if len(season_data) >= self.min_observations_per_season:
                seasonal_durations[int(season)] = float(season_data.mean())
                
        if len(seasonal_durations) < 2:
            return None
            
        # Test significance using Kruskal-Wallis
        groups = []
        for season in seasonal_durations:
            season_data = regime_data[regime_data[season_column] == season]['duration']
            groups.append(season_data.values)
            
        try:
            h_stat, p_value = stats.kruskal(*groups)
        except:
            p_value = 1.0
            h_stat = 0.0
            
        # Calculate pattern strength
        values = list(seasonal_durations.values())
        pattern_strength = np.std(values) / np.mean(values) if np.mean(values) > 0 else 0
        
        return SeasonalPattern(
            pattern_type=pattern_name,
            pattern_metric='persistence_duration',
            seasonal_values=seasonal_durations,
            pattern_strength=float(min(1.0, float(pattern_strength))),
            p_value=float(p_value),
            is_significant=(p_value < self.significance_level)
        )
    
    def _test_seasonal_quantile_differences(
        self,
        indicator_series: pd.Series,
        season_column: pd.Series,
        quantile: float
    ) -> Dict[str, Union[float, bool]]:
        """Test if quantile differences across seasons are significant"""
        
        # Group data by season
        seasonal_groups = []
        for season in sorted(season_column.unique()):
            season_data = indicator_series[season_column == season].dropna()
            if len(season_data) >= self.min_observations_per_season:
                seasonal_groups.append(season_data.values)
                
        if len(seasonal_groups) < 2:
            return {'is_significant': False, 'effect_size': 0.0}
            
        # Kruskal-Wallis test on the raw data
        try:
            h_stat, p_value = stats.kruskal(*seasonal_groups)
            
            # Effect size
            n_total = sum(len(group) for group in seasonal_groups)
            eta_squared = (h_stat - len(seasonal_groups) + 1) / (n_total - len(seasonal_groups))
            eta_squared = max(0, min(1, eta_squared))
            
            return {
                'is_significant': p_value < self.significance_level,
                'effect_size': float(eta_squared),
                'p_value': float(p_value)
            }
        except:
            return {'is_significant': False, 'effect_size': 0.0}
    
    def analyze_regime_seasonality(
        self,
        regime_result: RegimeAnalysisResult,
        ohlc_data: OHLCData,
        pattern_types: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, SeasonalPattern]]:
        """
        Analyze seasonal patterns directly from RegimeAnalysisResult.
        
        Args:
            regime_result: Results from RegimeDetector.detect_regimes()
            ohlc_data: Original OHLC data used for regime detection
            pattern_types: Types of patterns to analyze ('weekly', 'monthly')
            
        Returns:
            Dict mapping pattern type to seasonal analysis results
        """
        if pattern_types is None:
            pattern_types = ['weekly', 'monthly']
        
        # Convert RegimeAnalysisResult to analysis DataFrame
        regime_data = self._convert_regime_result_to_dataframe(regime_result, ohlc_data)
        
        results = {}
        
        if 'weekly' in pattern_types:
            results['weekly'] = self.analyze_weekly_patterns(regime_data)
            
        if 'monthly' in pattern_types:
            results['monthly'] = self.analyze_monthly_patterns(regime_data)
        
        return results
    
    
    def _convert_regime_result_to_dataframe(
        self,
        regime_result: RegimeAnalysisResult,
        ohlc_data: OHLCData
    ) -> pd.DataFrame:
        """
        Convert RegimeAnalysisResult to DataFrame format expected by analysis methods.
        
        Args:
            regime_result: HMM regime analysis results
            ohlc_data: Original OHLC data
            
        Returns:
            DataFrame with regime information in expected format
        """
        # Create base DataFrame with datetime index
        dates = ohlc_data.index
        regime_data = pd.DataFrame(index=dates)
        
        # Add regime states and labels
        regime_data['regime_state'] = regime_result.hidden_states
        regime_data['regime_label'] = [
            regime_result.state_labels[state] for state in regime_result.hidden_states
        ]
        
        # Calculate regime changes
        regime_data['regime_change'] = (regime_data['regime_state'].diff() != 0).astype(int)
        regime_data.loc[regime_data.index[0], 'regime_change'] = 0  # First observation is not a change
        
        # Calculate regime durations
        regime_data['duration'] = self._calculate_regime_durations(regime_result.hidden_states)
        
        # Add transition matrix information
        transition_matrix = regime_result.fitted_model.transmat_
        regime_data['expected_duration'] = [
            1.0 / (1.0 - transition_matrix[state, state]) if transition_matrix[state, state] < 1.0 else np.inf
            for state in regime_result.hidden_states
        ]
        
        return regime_data
    
    def _calculate_regime_durations(self, hidden_states: np.ndarray) -> List[int]:
        """Calculate how long each regime state has persisted up to each point"""
        durations = []
        current_duration = 1
        
        for i in range(len(hidden_states)):
            if i == 0:
                durations.append(1)
            elif int(hidden_states[i]) == int(hidden_states[i-1]):
                current_duration += 1
                durations.append(current_duration)
            else:
                current_duration = 1
                durations.append(current_duration)
        
        return durations 