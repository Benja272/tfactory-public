"""
Regime Analysis Report Generator

Generates comprehensive HMM regime detection reports using Jinja2 templates.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
from datetime import datetime

from .base_generator import BaseGenerator
from src.analysis.regime_detection import RegimeAnalysisResult
from src.visualization.charts.regime_charts import RegimeCharts


class RegimeAnalysisGenerator(BaseGenerator):
    """Generator for HMM regime analysis reports."""
    
    def __init__(self):
        super().__init__()
        self.chart_factory = RegimeCharts()
    
    def generate_regime_report(
        self,
        regime_result: RegimeAnalysisResult,
        performance_data: Optional[pd.Series] = None,
        output_path: Optional[str] = None,
        include_performance_breakdown: bool = True,
        include_transition_analysis: bool = True,
        include_duration_analysis: bool = True
    ) -> str:
        """
        Generate a comprehensive regime analysis report.
        
        Parameters
        ----------
        regime_result : RegimeAnalysisResult
            Results from HMM regime detection analysis
        performance_data : pd.Series, optional
            Performance data to align with regime states
        output_path : str, optional
            Path to save the HTML report
        include_performance_breakdown : bool, default True
            Whether to include performance breakdown by regime
        include_transition_analysis : bool, default True
            Whether to include regime transition analysis
        include_duration_analysis : bool, default True
            Whether to include regime duration analysis
            
        Returns
        -------
        str
            Generated HTML content
        """
        # Calculate regime statistics
        regime_stats = self._calculate_regime_statistics(regime_result)
        
        # Extract model metrics
        selected_metrics = regime_result.model_selection_results.get(
            regime_result.selected_n_states, {}
        )
        model_metrics = {
            'AIC': selected_metrics.get('aic', 0),
            'BIC': selected_metrics.get('bic', 0),
            'Log Likelihood': selected_metrics.get('log_likelihood', 0)
        }
        
        # Generate timeline chart (keep lightweight since it works)
        timeline_fig = self.chart_factory.create_regime_timeline(regime_result)
        timeline_chart = timeline_fig.to_html(
            full_html=False,
            include_plotlyjs=False,  # Keep False since timeline works
            div_id="regime-timeline-chart",
            config={'displayModeBar': True, 'displaylogo': False}
        )
        
        # Generate optional charts
        transition_chart = None
        performance_chart = None
        duration_chart = None
        
        if include_transition_analysis:
            transition_fig = self.chart_factory.create_transition_heatmap(regime_result)
            transition_chart = transition_fig.to_html(
                full_html=False,
                include_plotlyjs='cdn',  # Use CDN like base template
                div_id="transition-matrix-chart",
                config={'displayModeBar': True, 'displaylogo': False}
            )
        
        if include_performance_breakdown and performance_data is not None:
            performance_fig = self.chart_factory.create_performance_breakdown(
                regime_result, performance_data
            )
            performance_chart = performance_fig.to_html(
                full_html=False,
                include_plotlyjs='cdn',  # Use CDN like base template
                div_id="performance-breakdown-chart",
                config={'displayModeBar': True, 'displaylogo': False}
            )
        
        if include_duration_analysis:
            duration_fig = self.chart_factory.create_duration_distribution(regime_result)
            duration_chart = duration_fig.to_html(
                full_html=False,
                include_plotlyjs='cdn',  # Use CDN like base template
                div_id="duration-analysis-chart",
                config={'displayModeBar': True, 'displaylogo': False}
            )
        
        # Prepare template context
        context = {
            'title': f'Regime Analysis Report - {regime_result.asset_symbol}',
            'subtitle': 'HMM-based Market Regime Detection Analysis',
            'analysis_data': regime_result,
            'regime_stats': regime_stats,
            'model_metrics': model_metrics,
            'timeline_chart': timeline_chart,
            'transition_chart': transition_chart,
            'performance_chart': performance_chart,
            'duration_chart': duration_chart,
            'timestamp': datetime.now(),
            'metadata': {
                'generator': 'Trading Factory - Regime Analysis',
                'version': '1.0.0'
            }
        }
        
        # Render template
        html_content = self.render_template('regime_analysis.html', context)
        
        # Save if path provided
        if output_path:
            self.save_html(html_content, output_path)
        
        return html_content
    
    def _calculate_regime_statistics(self, regime_result: RegimeAnalysisResult) -> Dict[str, Dict[str, Any]]:
        """
        Calculate comprehensive statistics for each regime state.
        
        Parameters
        ----------
        regime_result : RegimeAnalysisResult
            Results from regime detection
            
        Returns
        -------
        Dict[str, Dict[str, Any]]
            Statistics for each regime state
        """
        hidden_states = regime_result.hidden_states
        state_labels = regime_result.state_labels
        
        stats = {}
        total_periods = len(hidden_states)
        
        for state_id, state_label in state_labels.items():
            # Count periods in this state
            state_mask = hidden_states == state_id
            state_periods = np.sum(state_mask)
            state_percentage = (state_periods / total_periods) * 100
            
            # Calculate average duration (consecutive periods)
            durations = self._calculate_state_durations(hidden_states, state_id)
            avg_duration = np.mean(durations) if durations else 0
            
            stats[state_id] = {
                'label': state_label,
                'periods': int(state_periods),
                'percentage': float(state_percentage),
                'avg_duration': float(avg_duration),
                'max_duration': int(np.max(durations)) if durations else 0,
                'min_duration': int(np.min(durations)) if durations else 0,
                'num_episodes': len(durations)
            }
        
        return stats
    
    def _calculate_state_durations(self, hidden_states: np.ndarray, state_id: int) -> List[int]:
        """
        Calculate consecutive durations for a specific state.
        
        Parameters
        ----------
        hidden_states : np.ndarray
            Array of hidden state sequences
        state_id : int
            State ID to analyze
            
        Returns
        -------
        List[int]
            List of consecutive durations for the state
        """
        durations = []
        current_duration = 0
        
        for state in hidden_states:
            if state == state_id:
                current_duration += 1
            else:
                if current_duration > 0:
                    durations.append(current_duration)
                    current_duration = 0
        
        # Add final duration if sequence ends in target state
        if current_duration > 0:
            durations.append(current_duration)
        
        return durations
    
    def generate_regime_comparison_report(
        self,
        regime_results: List[RegimeAnalysisResult],
        comparison_names: Optional[List[str]] = None,
        output_path: Optional[str] = None
    ) -> str:
        """
        Generate a comparison report for multiple regime analyses.
        
        Parameters
        ----------
        regime_results : List[RegimeAnalysisResult]
            List of regime analysis results to compare
        comparison_names : List[str], optional
            Names for each analysis (default: Asset symbols)
        output_path : str, optional
            Path to save the HTML report
            
        Returns
        -------
        str
            Generated HTML content
        """
        if not regime_results:
            raise ValueError("At least one regime result is required")
        
        if comparison_names is None:
            comparison_names = [result.asset_symbol for result in regime_results]
        
        if len(comparison_names) != len(regime_results):
            raise ValueError("comparison_names length must match regime_results length")
        
        # Prepare comparison data
        comparison_data = []
        for i, (name, result) in enumerate(zip(comparison_names, regime_results)):
            stats = self._calculate_regime_statistics(result)
            comparison_data.append({
                'name': name,
                'result': result,
                'stats': stats
            })
        
        # Create comparison charts
        comparison_charts = self._create_comparison_charts(comparison_data)
        
        # Template context for comparison
        context = {
            'comparison_data': comparison_data,
            'comparison_charts': comparison_charts,
            'num_analyses': len(regime_results),
            'timestamp': datetime.now(),
            'metadata': {
                'generator': 'Trading Factory - Regime Comparison',
                'version': '1.0.0'
            }
        }
        
        # Note: Would need a separate comparison template
        # For now, return a basic report focusing on the first result
        return self.generate_regime_report(regime_results[0], output_path=output_path)
    
    def _create_comparison_charts(self, comparison_data: List[Dict]) -> Dict[str, Any]:
        """Create charts for comparing multiple regime analyses."""
        # Placeholder for comparison chart creation
        # Would implement regime distribution comparisons, 
        # model performance comparisons, etc.
        return {}