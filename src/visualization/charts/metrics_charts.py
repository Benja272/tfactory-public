"""
LSM Metrics Visualization Charts

This module provides charts specifically for Leverage Space Model (LSM) metrics,
position sizing analysis, and risk constraint visualization.
"""

from typing import Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.result_types.metrics_results import LSMMetricsResult
from src.core.result_types.position_sizing_results import OptimalFResult


class MetricsCharts:
    """Factory class for creating LSM and position sizing charts."""

    # LSM-specific styling
    LSM_CONFIG = {
        "positive_color": "#2ca02c",
        "negative_color": "#d62728",
        "neutral_color": "#1f77b4",
        "warning_color": "#ff7f0e",
        "background_color": "#f8f9fa",
        "grid_color": "#e0e0e0",
        "font_size": 12,
        "title_font_size": 16,
        "width": 1200,
        "height": 600,
    }

    @staticmethod
    def create_lsm_dashboard(
        lsm_result: LSMMetricsResult, title: Optional[str] = None, config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create comprehensive LSM metrics dashboard.

        Parameters
        ----------
        lsm_result : LSMMetricsResult
            LSM metrics result object
        title : str, optional
            Dashboard title
        config : dict, optional
            Chart styling configuration

        Returns
        -------
        go.Figure
            Interactive dashboard with LSM metrics
        """
        # Merge configuration
        chart_config = {**MetricsCharts.LSM_CONFIG, **(config or {})}

        # Create subplots: 2x2 grid with better spacing
        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=(
                "Key Performance Metrics",
                "Risk-Return Profile",
                "Position Sizing Analysis",
                "Trading Statistics",
            ),
            specs=[[{"type": "table"}, {"type": "scatter"}], [{"type": "bar"}, {"type": "indicator"}]],
            vertical_spacing=0.15,  # Increased vertical spacing
            horizontal_spacing=0.12,  # Increased horizontal spacing
        )

        # Panels: 1 metrics table, 2 risk-return, 3 position sizing, 4 trades gauge
        MetricsCharts._add_metrics_table_panel(
            fig,
            lsm_result,
            chart_config["positive_color"],
            chart_config["neutral_color"],
            chart_config["background_color"],
            chart_config["font_size"],
        )
        MetricsCharts._add_risk_return_panel(
            fig, lsm_result, chart_config["positive_color"], chart_config["negative_color"]
        )
        MetricsCharts._add_position_sizing_panel(
            fig,
            lsm_result,
            chart_config["positive_color"],
            chart_config["neutral_color"],
            chart_config["background_color"],
        )
        MetricsCharts._add_trades_gauge_panel(
            fig,
            lsm_result,
            chart_config["positive_color"],
            chart_config["warning_color"],
            chart_config["background_color"],
            chart_config["font_size"],
        )

        # Overall layout
        if title is None:
            title = "LSM Strategy Analysis Dashboard"

        subtitle = MetricsCharts._lsm_score_subtitle(lsm_result)

        fig.update_layout(
            title={
                "text": f"{title}<br><span style='font-size:{chart_config['font_size']}px; color: gray'>{subtitle}</span>",
                "x": 0.5,
                "xanchor": "center",
                "y": 0.98,  # Move title up slightly
            },
            width=chart_config["width"],
            height=chart_config["height"] + 50,  # Add extra height for better spacing
            showlegend=False,
            template="plotly_white",
            margin=dict(t=100, b=50, l=50, r=50),  # Adjust margins
        )

        return fig

    @staticmethod
    def _add_metrics_table_panel(
        fig: go.Figure,
        lsm_result: LSMMetricsResult,
        positive_color: str,
        neutral_color: str,
        background_color: str,
        font_size: int,
    ) -> None:
        """Add the key performance metrics table (row 1, col 1)."""
        metrics_df = lsm_result.to_dataframe()

        # Color code values based on performance
        colors = []
        for _, row in metrics_df.iterrows():
            metric, value = row["Metric"], row["Value"]
            if metric in ["GHPR"] and value > 1.0:
                colors.append(positive_color)
            elif metric in ["Total Return (%)"] and value > 0:
                colors.append(positive_color)
            elif metric in ["Max Drawdown (%)"] and value < 10:
                colors.append(positive_color)
            elif metric in ["RoMaD", "Sharpe Ratio"] and value > 1.0:
                colors.append(positive_color)
            elif metric in ["Profit Factor"] and value > 1.2:
                colors.append(positive_color)
            else:
                colors.append(neutral_color)

        fig.add_trace(
            go.Table(
                header=dict(
                    values=["<b>Metric</b>", "<b>Value</b>"],
                    fill_color=background_color,
                    align="left",
                    font=dict(size=font_size),
                ),
                cells=dict(
                    values=[
                        metrics_df["Metric"],
                        [f"{val:.4f}" if isinstance(val, float) else str(val) for val in metrics_df["Value"]],
                    ],
                    fill_color=[colors, ["white"] * len(colors)],
                    align="left",
                    font=dict(size=font_size - 1),
                ),
            ),
            row=1,
            col=1,
        )

    @staticmethod
    def _add_risk_return_panel(
        fig: go.Figure,
        lsm_result: LSMMetricsResult,
        positive_color: str,
        negative_color: str,
    ) -> None:
        """Add the risk-return scatter with reference lines (row 1, col 2)."""
        # 2. Risk-Return Profile (top-right)
        fig.add_trace(
            go.Scatter(
                x=[lsm_result.max_drawdown * 100],
                y=[lsm_result.total_return * 100],
                mode="markers",
                marker=dict(
                    size=20,
                    color=positive_color if lsm_result.is_profitable else negative_color,
                    symbol="diamond",
                    line=dict(width=2, color="white"),
                ),
                name="Strategy",
                hovertemplate="<b>Strategy Performance</b><br>"
                + "Drawdown: %{x:.2f}%<br>"
                + "Return: %{y:.2f}%<br>"
                + f"RoMaD: {lsm_result.romad:.3f}<br>"
                + "<extra></extra>",
            ),
            row=1,
            col=2,
        )

        # Add benchmark reference lines to the scatter plot
        fig.add_shape(
            type="line",
            x0=0,
            x1=max(30, lsm_result.max_drawdown * 120),
            y0=0,
            y1=0,
            line=dict(dash="dash", color="gray", width=1),
            row=1,
            col=2,
        )
        fig.add_shape(
            type="line",
            x0=0,
            x1=0,
            y0=-20,
            y1=max(50, lsm_result.total_return * 120),
            line=dict(dash="dash", color="gray", width=1),
            row=1,
            col=2,
        )

        # Update risk-return subplot
        fig.update_xaxes(title_text="Max Drawdown (%)", row=1, col=2)
        fig.update_yaxes(title_text="Total Return (%)", row=1, col=2)

    @staticmethod
    def _add_position_sizing_panel(
        fig: go.Figure,
        lsm_result: LSMMetricsResult,
        positive_color: str,
        neutral_color: str,
        background_color: str,
    ) -> None:
        """Add the position sizing bar chart (row 2, col 1)."""
        # 3. Position Sizing Analysis (bottom-left)
        sizing_data = {
            "Component": ["Optimal f", "Used Leverage", "Risk Capacity"],
            "Value": [
                lsm_result.f_fraction,
                lsm_result.f_fraction,  # Assuming full utilization
                1.0,  # Maximum allowed
            ],
            "Color": [positive_color, neutral_color, background_color],
        }

        fig.add_trace(
            go.Bar(
                x=sizing_data["Component"],
                y=sizing_data["Value"],
                marker_color=sizing_data["Color"],
                text=[f"{val:.3f}" for val in sizing_data["Value"]],
                textposition="auto",
                name="Position Sizing",
                hovertemplate="<b>%{x}</b><br>Value: %{y:.3f}<extra></extra>",
            ),
            row=2,
            col=1,
        )

        fig.update_yaxes(title_text="Fraction", range=[0, 1], row=2, col=1)

    @staticmethod
    def _add_trades_gauge_panel(
        fig: go.Figure,
        lsm_result: LSMMetricsResult,
        positive_color: str,
        warning_color: str,
        background_color: str,
        font_size: int,
    ) -> None:
        """Add the trade-count gauge (row 2, col 2)."""
        # 4. Trading Statistics Gauge (bottom-right)
        # Create a simple indicator for win rate
        win_rate_color = positive_color if lsm_result.n_trades > 30 else warning_color

        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=lsm_result.n_trades,
                title={"text": f"<b>Trades</b><br><span style='font-size:{font_size - 3}px'>Sample Size</span>"},
                gauge={
                    "axis": {"range": [None, max(100, lsm_result.n_trades * 1.2)]},
                    "bar": {"color": win_rate_color},
                    "steps": [
                        {"range": [0, 30], "color": background_color},
                        {"range": [30, 100], "color": "lightgray"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 3},
                        "thickness": 0.75,
                        "value": 30,  # Minimum recommended trades
                    },
                },
                number={"font": {"size": font_size + 8}},  # Larger number font
            ),
            row=2,
            col=2,
        )

    @staticmethod
    def _lsm_score_subtitle(lsm_result: LSMMetricsResult) -> str:
        """Build the dashboard subtitle from pass/fail quality checks."""
        # Calculate overall score for subtitle
        score_components = []
        if lsm_result.is_profitable:
            score_components.append("✓ Profitable")
        if lsm_result.ghpr > 1.1:
            score_components.append("✓ Strong GHPR")
        if lsm_result.romad > 1.0:
            score_components.append("✓ Good RoMaD")
        if lsm_result.n_trades >= 30:
            score_components.append("✓ Adequate Sample")

        subtitle = " | ".join(score_components) if score_components else "⚠ Needs Improvement"

        return subtitle

    @staticmethod
    def create_position_sizing_evolution(
        optimal_f_result: OptimalFResult, title: Optional[str] = None, config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create position sizing evolution chart showing optimal f values.

        Parameters
        ----------
        optimal_f_result : OptimalFResult
            Position sizing optimization result
        title : str, optional
            Chart title
        config : dict, optional
            Chart configuration

        Returns
        -------
        go.Figure
            Position sizing evolution chart
        """
        # Merge configuration
        chart_config = {**MetricsCharts.LSM_CONFIG, **(config or {})}

        # Get f vector data
        f_series = optimal_f_result.get_f_vector_series()

        # Create figure
        fig = go.Figure()

        # Add optimal f values as bar chart
        colors = [
            chart_config["positive_color"]
            if f > 0.1
            else chart_config["warning_color"]
            if f > 0.05
            else chart_config["negative_color"]
            for f in f_series.values
        ]

        fig.add_trace(
            go.Bar(
                x=f_series.index,
                y=f_series.values,
                marker_color=colors,
                text=[f"{val:.3f}" for val in f_series.values],
                textposition="auto",
                name="Optimal f",
                hovertemplate="<b>%{x}</b><br>Optimal f: %{y:.4f}<br>"
                + f"GHPR: {optimal_f_result.optimal_ghpr:.4f}<br>"
                + "<extra></extra>",
            )
        )

        # Add constraint line
        constraint_level = optimal_f_result.constraint_threshold
        fig.add_hline(
            y=constraint_level,
            line_dash="dash",
            line_color=chart_config["warning_color"],
            annotation_text=f"Constraint: {constraint_level:.3f}",
            annotation_position="top right",
        )

        # Add utilization summary
        utilization = optimal_f_result.utilization_ratio
        utilization_color = (
            chart_config["positive_color"]
            if 0.5 <= utilization <= 0.9
            else chart_config["warning_color"]
            if utilization < 0.5
            else chart_config["negative_color"]
        )

        if title is None:
            title = "Position Sizing Analysis"

        subtitle = (
            f"Total Utilization: {utilization:.1%} | "
            f"GHPR: {optimal_f_result.optimal_ghpr:.3f} | "
            f"Constraint: {optimal_f_result.constraint_type}"
        )

        fig.update_layout(
            title={
                "text": f"{title}<br><span style='font-size:{chart_config['font_size']}px; color: {utilization_color}'>{subtitle}</span>",
                "x": 0.5,
                "xanchor": "center",
            },
            xaxis_title="Trading Systems",
            yaxis_title="Optimal f (Position Size Fraction)",
            width=chart_config["width"],
            height=chart_config["height"] // 2,
            template="plotly_white",
            showlegend=False,
        )

        return fig

    @staticmethod
    def create_risk_constraint_chart(
        optimal_f_result: OptimalFResult, title: Optional[str] = None, config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create risk constraint visualization showing CAR/MaxDD analysis.

        Parameters
        ----------
        optimal_f_result : OptimalFResult
            Position sizing result with risk constraints
        title : str, optional
            Chart title
        config : dict, optional
            Chart configuration

        Returns
        -------
        go.Figure
            Risk constraint analysis chart
        """
        # Merge configuration
        chart_config = {**MetricsCharts.LSM_CONFIG, **(config or {})}

        # Get risk metrics
        risk_df = optimal_f_result.get_risk_metrics_dataframe()

        # Create figure with subplots
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Risk Metrics Summary", "Constraint Analysis"),
            specs=[[{"type": "table"}, {"type": "indicator"}]],
        )

        # 1. Risk metrics table
        fig.add_trace(
            go.Table(
                header=dict(
                    values=["<b>Metric</b>", "<b>Value</b>"], fill_color=chart_config["background_color"], align="left"
                ),
                cells=dict(
                    values=[
                        risk_df["Metric"],
                        [f"{val:.3f}" if not np.isnan(val) else "N/A" for val in risk_df["Value"]],
                    ],
                    align="left",
                ),
            ),
            row=1,
            col=1,
        )

        # 2. Constraint gauge
        constraint_value = optimal_f_result.constraint_value * 100  # Convert to percentage
        constraint_threshold = optimal_f_result.constraint_threshold * 100

        gauge_color = (
            chart_config["positive_color"] if optimal_f_result.constraint_satisfied else chart_config["negative_color"]
        )

        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=constraint_value,
                title={"text": f"<b>{optimal_f_result.constraint_type}</b><br>Current vs Threshold"},
                gauge={
                    "axis": {"range": [0, max(constraint_threshold * 1.5, constraint_value * 1.2)]},
                    "bar": {"color": gauge_color},
                    "steps": [
                        {"range": [0, constraint_threshold], "color": "lightgreen"},
                        {"range": [constraint_threshold, constraint_threshold * 1.5], "color": "yellow"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": constraint_threshold,
                    },
                },
                number={"suffix": "%"},
            ),
            row=1,
            col=2,
        )

        if title is None:
            title = "Risk Constraint Analysis"

        constraint_status = "✓ Satisfied" if optimal_f_result.constraint_satisfied else "✗ Violated"
        subtitle = f"Constraint {constraint_status} | Threshold: {constraint_threshold:.1f}%"

        fig.update_layout(
            title={
                "text": f"{title}<br><span style='font-size:{chart_config['font_size']}px'>{subtitle}</span>",
                "x": 0.5,
                "xanchor": "center",
            },
            width=chart_config["width"],
            height=chart_config["height"] // 2,
            showlegend=False,
            template="plotly_white",
        )

        return fig
