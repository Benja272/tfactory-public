"""
Cross-Timeframe Regime Analysis

This module provides tools to analyze regime consistency and timing relationships
across different timeframes (daily, weekly, monthly). It helps understand:

1. Regime alignment: How often do timeframes agree on regime state?
2. Lead/lag relationships: Which timeframe predicts regime changes?
3. Transition timing: When do regime changes propagate across timeframes?
4. Divergence analysis: What happens when timeframes disagree?

Usage:
    # Analyze with pre-resampled data
    analyzer = CrossTimeframeAnalyzer()
    
    # Add regime results from different timeframes
    analyzer.add_timeframe("daily", daily_regime_result, daily_data)
    analyzer.add_timeframe("weekly", weekly_regime_result, weekly_data)
    analyzer.add_timeframe("monthly", monthly_regime_result, monthly_data)
    
    # Run analysis
    alignment = analyzer.analyze_alignment()
    lead_lag = analyzer.analyze_lead_lag_relationships()
    transitions = analyzer.analyze_transition_timing()
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
from datetime import datetime
import warnings

from src.core.preprocessing import OHLCData
from src.analysis.regime_detection import RegimeAnalysisResult


@dataclass
class TimeframeData:
    """Container for timeframe-specific regime data"""
    name: str
    regime_result: RegimeAnalysisResult
    ohlc_data: OHLCData
    regime_series: pd.Series  # Date-indexed regime states
    regime_labels: pd.Series  # Date-indexed regime labels


@dataclass
class AlignmentResult:
    """Results of cross-timeframe alignment analysis"""
    agreement_matrix: pd.DataFrame  # Pairwise agreement percentages
    alignment_score: float  # Overall alignment (0-1)
    dominant_combinations: Dict[str, float]  # Most common regime combinations
    divergence_periods: pd.DataFrame  # When timeframes disagree
    alignment_by_period: pd.Series  # Time series of alignment strength


@dataclass
class LeadLagResult:
    """Results of lead/lag relationship analysis"""
    correlation_matrix: pd.DataFrame  # Cross-correlation at different lags
    optimal_lags: Dict[str, int]  # Best predictive lag for each timeframe pair
    predictive_power: Dict[str, float]  # Correlation strength at optimal lag
    significance: Dict[str, float]  # Statistical significance of relationships
    lead_lag_summary: str  # Human-readable summary


@dataclass
class TransitionTimingResult:
    """Results of regime transition timing analysis"""
    transition_delays: Dict[str, pd.Series]  # How long transitions take to propagate
    cascade_patterns: pd.DataFrame  # Common transition sequences
    early_warning_signals: Dict[str, pd.Series]  # Leading indicators of regime changes
    transition_success_rate: Dict[str, float]  # How often transitions propagate


class CrossTimeframeAnalyzer:
    """
    Analyzes regime relationships across multiple timeframes
    
    This tool helps understand how market regimes behave across different
    time horizons, providing insights for strategy development and risk management.
    """
    
    def __init__(self, max_lag: int = 30):
        """
        Initialize cross-timeframe analyzer
        
        Args:
            max_lag: Maximum lag periods to test for lead/lag relationships
        """
        self.timeframes: Dict[str, TimeframeData] = {}
        self.max_lag = max_lag
        self.aligned_data: Optional[pd.DataFrame] = None
        
    def add_timeframe(
        self, 
        name: str, 
        regime_result: RegimeAnalysisResult, 
        ohlc_data: OHLCData
    ) -> None:
        """
        Add regime analysis results for a specific timeframe
        
        Args:
            name: Timeframe identifier (e.g., 'daily', 'weekly', 'monthly')
            regime_result: Results from RegimeDetector.detect_regimes()
            ohlc_data: Original OHLC data used for regime detection
        """
        # Create date-indexed series for regime states and labels
        dates = ohlc_data.index
        regime_series = pd.Series(regime_result.hidden_states, index=dates, name=f'{name}_state')
        
        # Map states to labels
        label_mapping = regime_result.state_labels
        # Convert int keys to handle pandas dtype conversion
        label_mapping_converted = {float(k): v for k, v in label_mapping.items()}
        regime_labels = regime_series.map(label_mapping_converted)
        regime_labels.name = f'{name}_label'
        
        timeframe_data = TimeframeData(
            name=name,
            regime_result=regime_result,
            ohlc_data=ohlc_data,
            regime_series=regime_series,
            regime_labels=regime_labels
        )
        
        self.timeframes[name] = timeframe_data
        print(f"✅ Added {name} timeframe: {len(regime_series)} periods, "
              f"{regime_result.selected_n_states} states")
    
    def _align_timeframes(self) -> pd.DataFrame:
        """
        Align all timeframes to common date index
        
        Returns:
            DataFrame with regime states/labels for all timeframes
        """
        if len(self.timeframes) < 2:
            raise ValueError("Need at least 2 timeframes for cross-timeframe analysis")
        
        # Find common date range
        all_dates = [tf.regime_series.index for tf in self.timeframes.values()]
        common_start = max(dates.min() for dates in all_dates)
        common_end = min(dates.max() for dates in all_dates)
        
        print(f"📅 Common date range: {common_start.date()} to {common_end.date()}")
        
        # Create aligned DataFrame
        aligned_data = pd.DataFrame()
        
        for name, tf_data in self.timeframes.items():
            # Filter to common range
            mask = (tf_data.regime_series.index >= common_start) & \
                   (tf_data.regime_series.index <= common_end)
            
            aligned_data[f'{name}_state'] = tf_data.regime_series[mask]
            aligned_data[f'{name}_label'] = tf_data.regime_labels[mask]
        
        # Forward fill for lower frequency data (weekly/monthly)
        aligned_data = aligned_data.ffill()
        
        print(f"📊 Aligned data shape: {aligned_data.shape}")
        return aligned_data.dropna()
    
    def analyze_alignment(self) -> AlignmentResult:
        """
        Analyze how often different timeframes agree on regime state
        
        Returns:
            AlignmentResult with agreement statistics and patterns
        """
        self.aligned_data = self._align_timeframes()
        
        # Get state columns
        state_cols = [col for col in self.aligned_data.columns if col.endswith('_state')]
        label_cols = [col for col in self.aligned_data.columns if col.endswith('_label')]
        
        # Calculate pairwise agreement matrix
        agreement_matrix = pd.DataFrame(index=state_cols, columns=state_cols, dtype=float)
        
        for i, col1 in enumerate(state_cols):
            for j, col2 in enumerate(state_cols):
                if i == j:
                    agreement_matrix.loc[col1, col2] = 1.0
                else:
                    # Calculate agreement percentage
                    agreement = (self.aligned_data[col1] == self.aligned_data[col2]).mean()
                    agreement_matrix.loc[col1, col2] = agreement
        
        # Overall alignment score (average of off-diagonal elements)
        n = len(state_cols)
        if n > 1:
            off_diagonal = agreement_matrix.values[np.triu_indices(n, k=1)]
            alignment_score = float(np.mean(off_diagonal))
        else:
            alignment_score = 1.0
        
        # Find dominant regime combinations
        if len(label_cols) >= 2:
            combination_counts = self.aligned_data[label_cols].value_counts(normalize=True)
            dominant_combinations = {str(k): float(v) for k, v in combination_counts.head(10).items()}
        else:
            dominant_combinations = {}
        
        # Identify divergence periods (when timeframes disagree)
        divergence_periods = []
        if len(state_cols) >= 2:
            for i in range(len(self.aligned_data)):
                row = self.aligned_data.iloc[i]
                states = [row[col] for col in state_cols]
                if len(set(states)) > 1:  # Not all states are the same
                    divergence_periods.append({
                        'date': self.aligned_data.index[i],
                        **{col: row[col] for col in state_cols + label_cols}
                    })
        
        divergence_df = pd.DataFrame(divergence_periods)
        
        # Calculate rolling alignment strength
        window = min(30, len(self.aligned_data) // 10)  # Adaptive window
        alignment_by_period = pd.Series(index=self.aligned_data.index, dtype=float)
        
        if len(state_cols) >= 2:
            for i in range(len(self.aligned_data)):
                start_idx = max(0, i - window)
                end_idx = i + 1
                window_data = self.aligned_data.iloc[start_idx:end_idx]
                
                # Calculate agreement in this window
                agreements = []
                for j in range(len(state_cols)):
                    for k in range(j + 1, len(state_cols)):
                        col1, col2 = state_cols[j], state_cols[k]
                        agreement = (window_data[col1] == window_data[col2]).mean()
                        agreements.append(agreement)
                
                alignment_by_period.iloc[i] = np.mean(agreements) if agreements else 1.0
        
        return AlignmentResult(
            agreement_matrix=agreement_matrix,
            alignment_score=alignment_score,
            dominant_combinations=dominant_combinations,
            divergence_periods=divergence_df,
            alignment_by_period=alignment_by_period
        )
    
    def analyze_lead_lag_relationships(self) -> LeadLagResult:
        """
        Analyze which timeframes lead or lag in regime changes
        
        Returns:
            LeadLagResult with correlation analysis and predictive relationships
        """
        if self.aligned_data is None:
            self.aligned_data = self._align_timeframes()
        
        state_cols = [col for col in self.aligned_data.columns if col.endswith('_state')]
        
        if len(state_cols) < 2:
            raise ValueError("Need at least 2 timeframes for lead/lag analysis")
        
        # Calculate cross-correlations at different lags
        correlation_matrix = pd.DataFrame(
            index=state_cols, 
            columns=[f'lag_{lag}' for lag in range(-self.max_lag, self.max_lag + 1)],
            dtype=float
        )
        
        optimal_lags = {}
        predictive_power = {}
        significance = {}
        
        # For each pair of timeframes
        for i, col1 in enumerate(state_cols):
            for j, col2 in enumerate(state_cols):
                if i == j:
                    continue
                    
                pair_key = f"{col1}_predicts_{col2}"
                correlations = []
                lags = []
                
                # Test different lags
                for lag in range(-self.max_lag, self.max_lag + 1):
                    try:
                        if lag >= 0:
                            # col1 leads col2
                            series1 = self.aligned_data[col1].iloc[:-lag or None]
                            series2 = self.aligned_data[col2].iloc[lag:]
                        else:
                            # col2 leads col1 (negative lag)
                            series1 = self.aligned_data[col1].iloc[-lag:]
                            series2 = self.aligned_data[col2].iloc[:lag or None]
                        
                        # Calculate correlation (treating states as ordinal)
                        if len(series1) > 0 and len(series2) > 0:
                            correlation = np.corrcoef(series1, series2)[0, 1]
                            if not np.isnan(correlation):
                                correlations.append(correlation)
                                lags.append(lag)
                    except (IndexError, ValueError):
                        continue
                
                if correlations:
                    # Find optimal lag (highest absolute correlation)
                    best_idx = np.argmax(np.abs(correlations))
                    optimal_lags[pair_key] = lags[best_idx]
                    predictive_power[pair_key] = abs(correlations[best_idx])
                    
                    # Simple significance test (correlation > 0.1 threshold)
                    significance[pair_key] = abs(correlations[best_idx]) > 0.1
        
        # Create summary
        lead_lag_summary = self._create_lead_lag_summary(optimal_lags, predictive_power)
        
        return LeadLagResult(
            correlation_matrix=correlation_matrix,
            optimal_lags=optimal_lags,
            predictive_power=predictive_power,
            significance=significance,
            lead_lag_summary=lead_lag_summary
        )
    
    def analyze_transition_timing(self) -> TransitionTimingResult:
        """
        Analyze how regime transitions propagate across timeframes
        
        Returns:
            TransitionTimingResult with transition timing patterns
        """
        if self.aligned_data is None:
            self.aligned_data = self._align_timeframes()
        
        state_cols = [col for col in self.aligned_data.columns if col.endswith('_state')]
        
        # Detect regime changes for each timeframe
        regime_changes = {}
        for col in state_cols:
            changes = self.aligned_data[col].diff() != 0
            regime_changes[col] = self.aligned_data.index[changes]
        
        # Calculate transition delays between timeframes
        transition_delays = {}
        cascade_patterns = []
        
        for source_col in state_cols:
            for target_col in state_cols:
                if source_col == target_col:
                    continue
                    
                delays = []
                source_changes = regime_changes[source_col]
                target_changes = regime_changes[target_col]
                
                # For each source change, find nearest target change
                for source_change in source_changes:
                    # Look for target changes within reasonable window
                    future_changes = target_changes[target_changes > source_change]
                    if len(future_changes) > 0:
                        nearest_change = future_changes[0]
                        delay = (nearest_change - source_change).days
                        if delay <= 30:  # Reasonable propagation window
                            delays.append(delay)
                            cascade_patterns.append({
                                'source': source_col,
                                'target': target_col,
                                'source_date': source_change,
                                'target_date': nearest_change,
                                'delay_days': delay
                            })
                
                if delays:
                    transition_delays[f"{source_col}_to_{target_col}"] = pd.Series(delays)
        
        cascade_df = pd.DataFrame(cascade_patterns)
        
        # Early warning signals (simplified)
        early_warning_signals = {}
        for col in state_cols:
            # Look for patterns before regime changes
            changes = regime_changes[col]
            warning_periods = []
            for change_date in changes:
                # Simple warning: increased volatility before change
                pre_change_period = self.aligned_data.index <= change_date
                if pre_change_period.sum() > 5:
                    warning_periods.append(change_date)
            
            early_warning_signals[col] = pd.Series(warning_periods)
        
        # Transition success rate
        transition_success_rate = {}
        for key, delays in transition_delays.items():
            success_rate = len(delays) / max(1, len(regime_changes[key.split('_to_')[0]]))
            transition_success_rate[key] = success_rate
        
        return TransitionTimingResult(
            transition_delays=transition_delays,
            cascade_patterns=cascade_df,
            early_warning_signals=early_warning_signals,
            transition_success_rate=transition_success_rate
        )
    
    def _create_lead_lag_summary(
        self, 
        optimal_lags: Dict[str, int], 
        predictive_power: Dict[str, float]
    ) -> str:
        """Create human-readable summary of lead/lag relationships"""
        
        if not optimal_lags:
            return "No significant lead/lag relationships found."
        
        summary_lines = ["Lead/Lag Relationship Summary:", "=" * 35]
        
        # Group by timeframe pairs
        timeframe_pairs = {}
        for key, lag in optimal_lags.items():
            if key in predictive_power and predictive_power[key] > 0.1:
                parts = key.split('_predicts_')
                source = parts[0].replace('_state', '')
                target = parts[1].replace('_state', '')
                pair = f"{source}-{target}"
                
                timeframe_pairs[pair] = {
                    'lag': lag,
                    'correlation': predictive_power[key],
                    'direction': 'leads' if lag > 0 else 'follows' if lag < 0 else 'simultaneous'
                }
        
        for pair, info in timeframe_pairs.items():
            correlation_str = f"{info['correlation']:.3f}"
            if info['direction'] == 'leads':
                summary_lines.append(
                    f"• {pair}: {abs(info['lag'])} days lead (r={correlation_str})"
                )
            elif info['direction'] == 'follows':
                summary_lines.append(
                    f"• {pair}: {abs(info['lag'])} days lag (r={correlation_str})"
                )
            else:
                summary_lines.append(
                    f"• {pair}: simultaneous (r={correlation_str})"
                )
        
        return "\n".join(summary_lines)
    
    def get_analysis_summary(self) -> str:
        """
        Get comprehensive summary of all cross-timeframe analysis results
        
        Returns:
            Formatted string with key insights
        """
        if not self.timeframes:
            return "No timeframes added for analysis."
        
        summary_lines = [
            "Cross-Timeframe Regime Analysis Summary",
            "=" * 45,
            f"Timeframes analyzed: {list(self.timeframes.keys())}",
            ""
        ]
        
        try:
            # Alignment analysis
            alignment = self.analyze_alignment()
            summary_lines.extend([
                f"📊 Regime Alignment:",
                f"   Overall agreement: {alignment.alignment_score:.1%}",
                f"   Divergence periods: {len(alignment.divergence_periods)} of {len(self.aligned_data) if self.aligned_data is not None else 0}",
                ""
            ])
            
            # Lead/lag analysis
            lead_lag = self.analyze_lead_lag_relationships()
            summary_lines.extend([
                "🔄 Lead/Lag Relationships:",
                lead_lag.lead_lag_summary,
                ""
            ])
            
            # Transition timing
            transitions = self.analyze_transition_timing()
            summary_lines.extend([
                "⏱️ Transition Timing:",
                f"   Transition patterns detected: {len(transitions.cascade_patterns)}",
                f"   Average success rates: {np.mean(list(transitions.transition_success_rate.values())):.1%}",
                ""
            ])
            
        except Exception as e:
            summary_lines.append(f"Analysis error: {str(e)}")
        
        return "\n".join(summary_lines)


# Convenience functions for quick analysis
def quick_alignment_analysis(
    daily_result: RegimeAnalysisResult, 
    daily_data: OHLCData,
    weekly_result: RegimeAnalysisResult, 
    weekly_data: OHLCData,
    monthly_result: Optional[RegimeAnalysisResult] = None,
    monthly_data: Optional[OHLCData] = None
) -> AlignmentResult:
    """
    Quick alignment analysis for common daily/weekly/monthly setup
    
    Args:
        daily_result: Daily regime detection results
        daily_data: Daily OHLC data
        weekly_result: Weekly regime detection results
        weekly_data: Weekly OHLC data
        monthly_result: Optional monthly regime detection results
        monthly_data: Optional monthly OHLC data
        
    Returns:
        AlignmentResult with cross-timeframe agreement analysis
    """
    analyzer = CrossTimeframeAnalyzer()
    analyzer.add_timeframe("daily", daily_result, daily_data)
    analyzer.add_timeframe("weekly", weekly_result, weekly_data)
    
    if monthly_result is not None and monthly_data is not None:
        analyzer.add_timeframe("monthly", monthly_result, monthly_data)
    
    return analyzer.analyze_alignment()


def quick_lead_lag_analysis(
    daily_result: RegimeAnalysisResult, 
    daily_data: OHLCData,
    weekly_result: RegimeAnalysisResult, 
    weekly_data: OHLCData,
    max_lag: int = 20
) -> LeadLagResult:
    """
    Quick lead/lag analysis for daily vs weekly timeframes
    
    Args:
        daily_result: Daily regime detection results
        daily_data: Daily OHLC data
        weekly_result: Weekly regime detection results
        weekly_data: Weekly OHLC data
        max_lag: Maximum lag to test (default 20 days)
        
    Returns:
        LeadLagResult with predictive relationship analysis
    """
    analyzer = CrossTimeframeAnalyzer(max_lag=max_lag)
    analyzer.add_timeframe("daily", daily_result, daily_data)
    analyzer.add_timeframe("weekly", weekly_result, weekly_data)
    
    return analyzer.analyze_lead_lag_relationships() 