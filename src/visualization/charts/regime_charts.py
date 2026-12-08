"""
Regime Detection Visualization Charts

This module provides charts for HMM regime detection analysis,
including regime state timelines, performance breakdowns, and transition analysis.
"""

from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analysis.regime_detection import RegimeAnalysisResult


class RegimeCharts:
    """Factory class for creating regime detection charts."""

    # Regime-specific styling
    REGIME_CONFIG = {
        "bearish_color": "#d62728",  # Red
        "neutral_color": "#ff7f0e",  # Orange
        "bullish_color": "#2ca02c",  # Green
        "unknown_color": "#7f7f7f",  # Gray
        "background_color": "#f8f9fa",
        "grid_color": "#e0e0e0",
        "font_size": 12,
        "title_font_size": 16,
        "width": 1200,
        "height": 600,
    }

    @staticmethod
    def align_regime_with_performance(
        regime_states: pd.Series, performance_data: pd.Series, trade_dates: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Modular function to align regime states with performance data using timestamps.

        Parameters
        ----------
        regime_states : pd.Series
            Series with timestamps as index and regime labels as values
        performance_data : pd.Series
            Series with timestamps as index and performance values
        trade_dates : pd.Series, optional
            Series with timestamps for trade markers

        Returns
        -------
        pd.DataFrame
            Aligned data with regime, performance, and optional trade info
        """
        # Ensure both series have datetime indices
        if not isinstance(regime_states.index, pd.DatetimeIndex):
            raise ValueError("regime_states must have DatetimeIndex")
        if not isinstance(performance_data.index, pd.DatetimeIndex):
            raise ValueError("performance_data must have DatetimeIndex")

        # Find overlapping time period
        start_date = max(regime_states.index.min(), performance_data.index.min())
        end_date = min(regime_states.index.max(), performance_data.index.max())

        # Filter both series to overlapping period
        regime_filtered = regime_states.loc[start_date:end_date]
        performance_filtered = performance_data.loc[start_date:end_date]

        # Align using outer join to preserve all timestamps
        aligned = pd.DataFrame({"regime": regime_filtered, "performance": performance_filtered})

        # Forward fill regime states (regime changes are typically persistent)
        aligned["regime"] = aligned["regime"].ffill()

        # Add trade markers if provided
        if trade_dates is not None:
            trade_mask = trade_dates.index.isin(aligned.index)
            aligned["has_trade"] = False
            aligned.loc[trade_dates.index[trade_mask], "has_trade"] = True

        # Remove rows where regime is still NaN (before first regime observation)
        aligned = aligned.dropna(subset=["regime"])

        return aligned

    @staticmethod
    def create_regime_timeline(
        regime_result: RegimeAnalysisResult, title: Optional[str] = None, config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create regime state timeline visualization.

        Parameters
        ----------
        regime_result : RegimeAnalysisResult
            Regime detection results
        title : str, optional
            Chart title
        config : dict, optional
            Chart configuration

        Returns
        -------
        go.Figure
            Interactive regime timeline chart
        """
        # Merge configuration
        chart_config = {**RegimeCharts.REGIME_CONFIG, **(config or {})}

        # Get regime time series
        regime_series = regime_result.to_series()

        if regime_series.empty:
            # Create empty chart
            fig = go.Figure()
            fig.add_annotation(
                text="No regime data available", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
            )
            return fig

        # Map regime labels to colors
        color_map = {
            "bearish": chart_config["bearish_color"],
            "neutral": chart_config["neutral_color"],
            "bullish": chart_config["bullish_color"],
        }

        # Handle additional states if present
        unique_states = regime_series.unique()
        for state in unique_states:
            if state not in color_map:
                color_map[state] = chart_config["unknown_color"]

        # Create figure
        fig = go.Figure()

        # Add regime timeline as colored segments
        for i, (timestamp, regime) in enumerate(regime_series.items()):
            # Determine segment end (next timestamp or end of series)
            if i < len(regime_series) - 1:
                next_timestamp = regime_series.index[i + 1]
            else:
                # For last segment, extend by typical interval
                if len(regime_series) > 1:
                    typical_interval = regime_series.index[1] - regime_series.index[0]
                    next_timestamp = timestamp + typical_interval
                else:
                    next_timestamp = timestamp + pd.Timedelta(days=1)

            # Add colored segment
            fig.add_trace(
                go.Scatter(
                    x=[timestamp, next_timestamp],
                    y=[1, 1],  # Single horizontal line
                    mode="lines",
                    line=dict(color=color_map[regime], width=20),
                    name=regime,
                    showlegend=i == 0 or regime != regime_series.iloc[i - 1],  # Show legend only for first occurrence
                    hovertemplate=f"<b>Regime:</b> {regime}<br>" + "<b>Period:</b> %{x}<br>" + "<extra></extra>",
                )
            )

        # Calculate regime statistics for subtitle
        regime_stats = regime_result.get_regime_statistics()
        stats_text = []
        for regime, stats in regime_stats.items():
            stats_text.append(f"{regime.title()}: {stats['percentage']:.1f}%")

        if title is None:
            title = f"Market Regime Timeline ({regime_result.asset_symbol})"

        subtitle = " | ".join(stats_text) if stats_text else "Regime Analysis"

        fig.update_layout(
            title={
                "text": f"{title}<br><span style='font-size:{chart_config['font_size']}px; color: gray'>{subtitle}</span>",
                "x": 0.5,
                "xanchor": "center",
            },
            xaxis_title="Date",
            yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, range=[0.5, 1.5]),
            width=chart_config["width"],
            height=chart_config["height"] // 3,  # Shorter height for timeline
            template="plotly_white",
            hovermode="x unified",
        )

        return fig

    @staticmethod
    def create_regime_performance_summary(
        regime_states: pd.Series,
        performance_data: pd.Series,
        title: Optional[str] = None,
        config: Optional[dict] = None,
    ) -> go.Figure:
        """
        Create regime-performance breakdown chart showing aggregate performance by regime.

        Parameters
        ----------
        regime_states : pd.Series
            Regime states with timestamps
        performance_data : pd.Series
            Performance data with timestamps
        title : str, optional
            Chart title
        config : dict, optional
            Chart configuration

        Returns
        -------
        go.Figure
            Performance breakdown by regime chart
        """
        chart_config = {**RegimeCharts.REGIME_CONFIG, **(config or {})}

        # Align regime and performance data
        aligned_data = RegimeCharts.align_regime_with_performance(regime_states, performance_data)

        if aligned_data.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="No overlapping regime and performance data",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
            )
            return fig

        # Calculate performance statistics by regime
        regime_performance = (
            aligned_data.groupby("regime")["performance"].agg(["mean", "std", "count", "min", "max"]).reset_index()
        )

        # Map colors to regimes
        color_map = {
            "bearish": chart_config["bearish_color"],
            "neutral": chart_config["neutral_color"],
            "bullish": chart_config["bullish_color"],
        }

        colors = [color_map.get(regime, chart_config["unknown_color"]) for regime in regime_performance["regime"]]

        # Create subplots: performance statistics
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Average Performance by Regime", "Performance Distribution"),
            specs=[[{"type": "bar"}, {"type": "box"}]],
        )

        RegimeCharts._add_regime_average_bar(fig, regime_performance, colors)
        RegimeCharts._add_regime_distribution_boxes(fig, regime_performance, aligned_data, colors)

        # Add horizontal line at 0%
        for col in [1, 2]:
            fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5, row=1, col=col)

        if title is None:
            title = "Performance by Market Regime"

        RegimeCharts._apply_regime_summary_layout(fig, aligned_data, title, chart_config)

        return fig

    @staticmethod
    def _add_regime_average_bar(fig: go.Figure, regime_performance: pd.DataFrame, colors: List[str]) -> None:
        """Add the average performance bar chart (percent) to the left panel."""
        # Performance is in log returns: display the mean as a simple percent, exp(mean) - 1.
        mean_pct = (np.exp(regime_performance["mean"]) - 1.0) * 100
        fig.add_trace(
            go.Bar(
                x=regime_performance["regime"],
                y=mean_pct,  # log mean -> simple percent
                marker_color=colors,
                text=[f"{val:.2f}%" for val in mean_pct],
                textposition="auto",
                name="Avg Performance",
                hovertemplate="<b>Regime:</b> %{x}<br>"
                + "<b>Avg Return:</b> %{y:.2f}%<br>"
                + "<b>Periods:</b> %{customdata}<br>"
                + "<extra></extra>",
                customdata=regime_performance["count"],
            ),
            row=1,
            col=1,
        )

    @staticmethod
    def _add_regime_distribution_boxes(
        fig: go.Figure, regime_performance: pd.DataFrame, aligned_data: pd.DataFrame, colors: List[str]
    ) -> None:
        """Add one performance box plot per regime to the right panel."""
        for i, regime in enumerate(regime_performance["regime"]):
            regime_data = (np.exp(aligned_data[aligned_data["regime"] == regime]["performance"]) - 1.0) * 100

            fig.add_trace(
                go.Box(
                    y=regime_data,
                    name=regime,
                    marker_color=colors[i],
                    boxpoints="outliers",
                    hovertemplate="<b>Regime:</b> "
                    + regime
                    + "<br>"
                    + "<b>Return:</b> %{y:.2f}%<br>"
                    + "<extra></extra>",
                ),
                row=1,
                col=2,
            )

    @staticmethod
    def _apply_regime_summary_layout(
        fig: go.Figure, aligned_data: pd.DataFrame, title: str, chart_config: dict
    ) -> None:
        """Apply the titled layout with overall statistics subtitle and axis labels."""
        total_periods = len(aligned_data)
        avg_return = (np.exp(aligned_data["performance"].mean()) - 1.0) * 100
        subtitle = f"Total Periods: {total_periods} | Overall Avg: {avg_return:.2f}%"

        fig.update_layout(
            title={
                "text": f"{title}<br><span style='font-size:{chart_config['font_size']}px; color: gray'>{subtitle}</span>",
                "x": 0.5,
                "xanchor": "center",
            },
            width=chart_config["width"],
            height=chart_config["height"] // 2,
            template="plotly_white",
            showlegend=False,
        )

        # Update axis labels
        fig.update_yaxes(title_text="Return (%)", row=1, col=1)
        fig.update_yaxes(title_text="Return (%)", row=1, col=2)
        fig.update_xaxes(title_text="Regime", row=1, col=1)
        fig.update_xaxes(title_text="Regime", row=1, col=2)

    @staticmethod
    def create_transition_heatmap(
        regime_result: RegimeAnalysisResult, title: Optional[str] = None, config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create regime transition probability heatmap.

        Parameters
        ----------
        regime_result : RegimeAnalysisResult
            Regime detection results
        title : str, optional
            Chart title
        config : dict, optional
            Chart configuration

        Returns
        -------
        go.Figure
            Transition probability heatmap
        """
        # Merge configuration
        chart_config = {**RegimeCharts.REGIME_CONFIG, **(config or {})}

        # Get transition matrix
        transition_matrix = regime_result.get_transition_matrix()

        if transition_matrix.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="No transition data available", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
            )
            return fig

        # Create heatmap
        fig = go.Figure(
            data=go.Heatmap(
                z=transition_matrix.values,
                x=transition_matrix.columns,
                y=transition_matrix.index,
                colorscale="RdYlBu_r",
                text=[[f"{val:.2%}" for val in row] for row in transition_matrix.values],
                texttemplate="%{text}",
                textfont={"size": chart_config["font_size"]},
                hovertemplate="<b>From:</b> %{y}<br>"
                + "<b>To:</b> %{x}<br>"
                + "<b>Probability:</b> %{z:.2%}<br>"
                + "<extra></extra>",
            )
        )

        if title is None:
            title = "Regime Transition Probabilities"

        # Calculate persistence (diagonal elements) for subtitle
        persistence_scores = [transition_matrix.iloc[i, i] for i in range(len(transition_matrix))]
        avg_persistence = np.mean(persistence_scores)
        subtitle = f"Average Persistence: {avg_persistence:.1%}"

        fig.update_layout(
            title={
                "text": f"{title}<br><span style='font-size:{chart_config['font_size']}px; color: gray'>{subtitle}</span>",
                "x": 0.5,
                "xanchor": "center",
            },
            xaxis_title="To Regime",
            yaxis_title="From Regime",
            width=chart_config["width"] // 2,
            height=chart_config["height"] // 2,
            template="plotly_white",
        )

        return fig

    @staticmethod
    def create_performance_breakdown(
        regime_result: RegimeAnalysisResult,
        performance_data: pd.Series,
        title: Optional[str] = None,
        config: Optional[dict] = None,
    ) -> go.Figure:
        """
        Create performance breakdown by regime states.

        Parameters
        ----------
        regime_result : RegimeAnalysisResult
            Regime detection results
        performance_data : pd.Series
            Performance data to analyze by regime
        title : str, optional
            Chart title
        config : dict, optional
            Chart configuration

        Returns
        -------
        go.Figure
            Performance breakdown chart
        """
        # Get regime time series
        regime_series = regime_result.to_series()

        # Use the existing performance summary method
        return RegimeCharts.create_regime_performance_summary(regime_series, performance_data, title, config)

    @staticmethod
    def create_duration_distribution(
        regime_result: RegimeAnalysisResult, title: Optional[str] = None, config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create regime duration distribution chart.

        Parameters
        ----------
        regime_result : RegimeAnalysisResult
            Regime detection results
        title : str, optional
            Chart title
        config : dict, optional
            Chart configuration

        Returns
        -------
        go.Figure
            Duration distribution chart
        """
        # Merge configuration
        chart_config = {**RegimeCharts.REGIME_CONFIG, **(config or {})}

        # Calculate durations for each regime
        hidden_states = regime_result.hidden_states
        state_labels = regime_result.state_labels

        duration_data = []
        for state_id, state_label in state_labels.items():
            durations = RegimeCharts._calculate_state_durations(hidden_states, state_id)
            for duration in durations:
                duration_data.append({"regime": state_label, "duration": duration})

        if not duration_data:
            fig = go.Figure()
            fig.add_annotation(
                text="No duration data available", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
            )
            return fig

        duration_df = pd.DataFrame(duration_data)

        # Color mapping
        color_map = {
            "bearish": chart_config["bearish_color"],
            "neutral": chart_config["neutral_color"],
            "bullish": chart_config["bullish_color"],
        }

        # Create box plot
        fig = go.Figure()

        for regime in duration_df["regime"].unique():
            regime_durations = duration_df[duration_df["regime"] == regime]["duration"]

            fig.add_trace(
                go.Box(
                    y=regime_durations,
                    name=regime,
                    marker_color=color_map.get(regime, chart_config["unknown_color"]),
                    boxpoints="outliers",
                    hovertemplate="<b>Regime:</b> "
                    + regime
                    + "<br>"
                    + "<b>Duration:</b> %{y} periods<br>"
                    + "<extra></extra>",
                )
            )

        if title is None:
            title = "Regime Duration Distribution"

        # Calculate statistics for subtitle
        avg_duration = duration_df["duration"].mean()
        max_duration = duration_df["duration"].max()
        subtitle = f"Average: {avg_duration:.1f} periods | Maximum: {max_duration} periods"

        fig.update_layout(
            title={
                "text": f"{title}<br><span style='font-size:{chart_config['font_size']}px; color: gray'>{subtitle}</span>",
                "x": 0.5,
                "xanchor": "center",
            },
            xaxis_title="Regime",
            yaxis_title="Duration (periods)",
            width=chart_config["width"] // 2,
            height=chart_config["height"] // 2,
            template="plotly_white",
            showlegend=False,
        )

        return fig

    @staticmethod
    def _calculate_state_durations(hidden_states: np.ndarray, state_id: int) -> List[int]:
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
