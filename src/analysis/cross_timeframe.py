"""
Cross-Timeframe Analysis Module - Phase 7.3

Multi-timeframe regime comparison and consistency analysis.
Analyzes regime alignment across different timeframes (daily, weekly, monthly).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from scipy import stats

# Import from preprocessing
from ..preprocessing import OHLCData

# Import from analysis modules
from .regime_detection import EnhancedSTATN, RegimeAnalysisResult, STATNConfig
from .market_states import RegimeState, CurrentRegimeInfo


@dataclass
class TimeframeAlignment:
    """Alignment between regime states across timeframes"""
    base_timeframe: str
    comparison_timeframe: str
    alignment_score: float  # 0-1, how well aligned the regimes are
    directional_consistency: float  # -1 to 1, direction of regimes
    lag_periods: int  # Optimal lag for best alignment
    p_value: float  # Statistical significance of alignment


@dataclass
class CrossTimeframeResult:
    """Complete cross-timeframe analysis results"""
    asset_symbol: str
    analysis_timestamp: pd.Timestamp
    timeframes_analyzed: List[str]
    
    # Regime results per timeframe
    regime_results: Dict[str, RegimeAnalysisResult]
    
    # Cross-timeframe alignments
    alignments: Dict[Tuple[str, str], TimeframeAlignment]
    
    # Overall consistency metrics
    overall_consistency: float  # 0-1
    dominant_regime: Dict[str, str]  # indicator -> dominant state across timeframes
    timeframe_divergences: List[str]  # Indicators with divergent timeframes


class CrossTimeframeAnalyzer:
    """
    Analyzes regime consistency and alignment across multiple timeframes.
    
    Features:
    - Multi-timeframe regime detection
    - Timeframe alignment analysis
    - Lead/lag relationship detection
    - Regime consistency scoring
    """
    
    def __init__(
        self,
        statn_config: Optional[STATNConfig] = None,
        alignment_threshold: float = 0.7
    ):
        """
        Initialize cross-timeframe analyzer.
        
        Args:
            statn_config: Configuration for STATN analysis
            alignment_threshold: Threshold for considering timeframes aligned
        """
        self.statn_config = statn_config or STATNConfig()
        self.alignment_threshold = alignment_threshold
        
    def analyze_multiple_timeframes(
        self,
        data: Union[pd.DataFrame, OHLCData],
        timeframes: Optional[List[str]] = None,
        base_timeframe: str = 'daily'
    ) -> CrossTimeframeResult:
        """
        Perform regime analysis across multiple timeframes.
        
        Args:
            data: OHLC data at the highest frequency
            timeframes: List of timeframes to analyze
            base_timeframe: Primary timeframe for comparison
            
        Returns:
            CrossTimeframeResult with multi-timeframe analysis
        """
        if timeframes is None:
            timeframes = ['daily', 'weekly', 'monthly']
            
        # Convert data if needed
        if isinstance(data, OHLCData):
            df = data.to_price_space().data
        else:
            df = data
            
        # Resample data to different timeframes
        resampled_data = self._resample_to_timeframes(df, timeframes)
        
        # Run STATN analysis for each timeframe
        regime_results = {}
        for timeframe in timeframes:
            if timeframe in resampled_data:
                # Skip if insufficient data for analysis
                if len(resampled_data[timeframe]) < 50:
                    print(f"Warning: Skipping {timeframe} timeframe - insufficient data ({len(resampled_data[timeframe])} bars)")
                    continue
                    
                statn = EnhancedSTATN(
                    indicators=self.statn_config.indicators,
                    quantile=self.statn_config.quantile,
                    bins=self.statn_config.bins,
                    rolling_window=self.statn_config.rolling_window,
                    seasonal_adjustment=self.statn_config.seasonal_adjustment,
                    enable_statistical_validation=False,  # Skip for speed
                    enable_persistence_analysis=False
                )
                
                result = statn.analyze_regimes(
                    resampled_data[timeframe],
                    statistical_validation=False
                )
                result.timeframe = timeframe
                regime_results[timeframe] = result
                
        # Calculate alignments between timeframes
        alignments = self._calculate_timeframe_alignments(
            regime_results, base_timeframe
        )
        
        # Ensure we have base timeframe results
        if base_timeframe not in regime_results:
            # Try to use any available timeframe as base
            if regime_results:
                base_timeframe = list(regime_results.keys())[0]
            else:
                raise ValueError("No timeframes had sufficient data for analysis")
        
        # Calculate overall consistency
        overall_consistency = self._calculate_overall_consistency(alignments)
        
        # Determine dominant regimes
        dominant_regime = self._determine_dominant_regimes(regime_results)
        
        # Identify divergences
        divergences = self._identify_timeframe_divergences(
            regime_results, alignments
        )
        
        return CrossTimeframeResult(
            asset_symbol=regime_results[base_timeframe].asset_symbol,
            analysis_timestamp=pd.Timestamp.now(),
            timeframes_analyzed=timeframes,
            regime_results=regime_results,
            alignments=alignments,
            overall_consistency=overall_consistency,
            dominant_regime=dominant_regime,
            timeframe_divergences=divergences
        )
    
    def compare_timeframe_persistence(
        self,
        regime_results: Dict[str, RegimeAnalysisResult]
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare persistence patterns across timeframes.
        
        Args:
            regime_results: Regime analysis results per timeframe
            
        Returns:
            Dict of persistence comparisons per indicator
        """
        persistence_comparison = {}
        
        # Get all indicators
        all_indicators = set()
        for result in regime_results.values():
            all_indicators.update(result.current_regime_states.keys())
            
        for indicator in all_indicators:
            persistence_comparison[indicator] = {}
            
            for timeframe, result in regime_results.items():
                if indicator in result.current_durations:
                    # Normalize duration by timeframe
                    normalized_duration = self._normalize_duration_by_timeframe(
                        result.current_durations[indicator],
                        timeframe
                    )
                    persistence_comparison[indicator][timeframe] = normalized_duration
                    
        return persistence_comparison
    
    def detect_timeframe_leads_lags(
        self,
        regime_results: Dict[str, RegimeAnalysisResult],
        max_lag: int = 5
    ) -> Dict[Tuple[str, str], int]:
        """
        Detect lead/lag relationships between timeframes.
        
        Args:
            regime_results: Regime results per timeframe
            max_lag: Maximum lag periods to test
            
        Returns:
            Dict mapping timeframe pairs to optimal lag
        """
        leads_lags = {}
        
        timeframes = list(regime_results.keys())
        
        for i in range(len(timeframes)):
            for j in range(i + 1, len(timeframes)):
                tf1, tf2 = timeframes[i], timeframes[j]
                
                # Compare regime sequences with different lags
                optimal_lag = self._find_optimal_lag(
                    regime_results[tf1],
                    regime_results[tf2],
                    max_lag
                )
                
                leads_lags[(tf1, tf2)] = optimal_lag
                
        return leads_lags
    
    def _resample_to_timeframes(
        self,
        data: pd.DataFrame,
        timeframes: List[str]
    ) -> Dict[str, pd.DataFrame]:
        """Resample OHLC data to different timeframes"""
        
        resampled = {}
        
        # Ensure datetime index
        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index)
            
        for timeframe in timeframes:
            if timeframe == 'daily':
                resampled[timeframe] = data
            elif timeframe == 'weekly':
                resampled[timeframe] = data.resample('W').agg({
                    'Open': 'first',
                    'High': 'max',
                    'Low': 'min',
                    'Close': 'last',
                    'Volume': 'sum'
                }).dropna()
            elif timeframe == 'monthly':
                resampled[timeframe] = data.resample('ME').agg({
                    'Open': 'first',
                    'High': 'max',
                    'Low': 'min',
                    'Close': 'last',
                    'Volume': 'sum'
                }).dropna()
                
        return resampled
    
    def _calculate_timeframe_alignments(
        self,
        regime_results: Dict[str, RegimeAnalysisResult],
        base_timeframe: str
    ) -> Dict[Tuple[str, str], TimeframeAlignment]:
        """Calculate alignment between different timeframes"""
        
        alignments = {}
        
        if base_timeframe not in regime_results:
            return alignments
            
        base_result = regime_results[base_timeframe]
        
        for timeframe, result in regime_results.items():
            if timeframe == base_timeframe:
                continue
                
            # Calculate alignment for each indicator
            indicator_alignments = []
            
            for indicator in base_result.current_regime_states:
                if indicator not in result.current_regime_states:
                    continue
                    
                # Simple alignment based on current states
                base_state = base_result.current_regime_states[indicator]
                comp_state = result.current_regime_states[indicator]
                
                alignment = 1.0 if base_state == comp_state else 0.0
                indicator_alignments.append(alignment)
                
            if indicator_alignments:
                avg_alignment = np.mean(indicator_alignments)
                
                # Calculate directional consistency
                direction = 1.0 if avg_alignment > 0.5 else -1.0
                
                alignments[(base_timeframe, timeframe)] = TimeframeAlignment(
                    base_timeframe=base_timeframe,
                    comparison_timeframe=timeframe,
                    alignment_score=float(avg_alignment),
                    directional_consistency=float(direction * avg_alignment),
                    lag_periods=0,  # Simplified for now
                    p_value=0.05  # Placeholder
                )
                
        return alignments
    
    def _calculate_overall_consistency(
        self,
        alignments: Dict[Tuple[str, str], TimeframeAlignment]
    ) -> float:
        """Calculate overall consistency across all timeframe pairs"""
        
        if not alignments:
            return 0.0
            
        alignment_scores = [align.alignment_score for align in alignments.values()]
        return float(np.mean(alignment_scores))
    
    def _determine_dominant_regimes(
        self,
        regime_results: Dict[str, RegimeAnalysisResult]
    ) -> Dict[str, str]:
        """Determine dominant regime state across timeframes"""
        
        dominant_regimes = {}
        
        # Get all indicators
        all_indicators = set()
        for result in regime_results.values():
            all_indicators.update(result.current_regime_states.keys())
            
        for indicator in all_indicators:
            state_counts = {'high': 0, 'low': 0}
            
            for result in regime_results.values():
                if indicator in result.current_regime_states:
                    state = result.current_regime_states[indicator]
                    if state in state_counts:
                        state_counts[state] += 1
                        
            # Determine dominant state
            if state_counts['high'] > state_counts['low']:
                dominant_regimes[indicator] = 'high'
            elif state_counts['low'] > state_counts['high']:
                dominant_regimes[indicator] = 'low'
            else:
                dominant_regimes[indicator] = 'mixed'
                
        return dominant_regimes
    
    def _identify_timeframe_divergences(
        self,
        regime_results: Dict[str, RegimeAnalysisResult],
        alignments: Dict[Tuple[str, str], TimeframeAlignment]
    ) -> List[str]:
        """Identify indicators with divergent timeframe signals"""
        
        divergences = []
        
        # Check alignment scores
        low_alignment_pairs = [
            pair for pair, align in alignments.items()
            if align.alignment_score < self.alignment_threshold
        ]
        
        # Extract divergent indicators
        for pair in low_alignment_pairs:
            tf1, tf2 = pair
            
            # Find which indicators are divergent
            if tf1 in regime_results and tf2 in regime_results:
                result1 = regime_results[tf1]
                result2 = regime_results[tf2]
                
                for indicator in result1.current_regime_states:
                    if indicator in result2.current_regime_states:
                        if result1.current_regime_states[indicator] != result2.current_regime_states[indicator]:
                            divergence_desc = f"{indicator}: {tf1}={result1.current_regime_states[indicator]}, {tf2}={result2.current_regime_states[indicator]}"
                            if divergence_desc not in divergences:
                                divergences.append(divergence_desc)
                                
        return divergences
    
    def _normalize_duration_by_timeframe(
        self,
        duration: int,
        timeframe: str
    ) -> float:
        """Normalize duration to daily equivalent"""
        
        if timeframe == 'daily':
            return float(duration)
        elif timeframe == 'weekly':
            return float(duration * 5)  # Approximate trading days per week
        elif timeframe == 'monthly':
            return float(duration * 21)  # Approximate trading days per month
        else:
            return float(duration)
            
    def _find_optimal_lag(
        self,
        result1: RegimeAnalysisResult,
        result2: RegimeAnalysisResult,
        max_lag: int
    ) -> int:
        """Find optimal lag between two timeframe results"""
        
        # Simplified implementation - returns 0 for now
        # In a full implementation, this would compare regime change sequences
        # with different lags to find the best correlation
        
        return 0 