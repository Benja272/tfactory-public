"""
Validation Charts Module

Comprehensive visualization components for the 5-layer validation system.
Creates detailed charts for validation layer analysis, walk-forward results,
and statistical significance testing.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.result_types.tester_results import (
    LAYERS_PASSED_NOTE,
    ComprehensiveResults,
    EffectSizeAnalysis,
    PermutationResults,
    StatisticalPowerAnalysis,
    ValidationLayerDetail,
    WalkForwardResults,
)


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert a #RRGGBB hex color to an rgba() string with the given alpha.

    Plotly gauge ``steps`` do not accept an ``opacity`` key; transparency must be
    baked into the color itself via rgba().
    """
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


class ValidationCharts:
    """
    Factory class for creating validation visualization charts.

    Provides comprehensive chart creation for the 5-layer validation system
    with detailed failure analysis and statistical significance testing.
    """

    # Default styling configuration
    DEFAULT_CONFIG = {
        "theme": "plotly_white",
        "width": 1200,
        "height": 600,
        "font_size": 12,
        "pass_color": "#2ca02c",
        "fail_color": "#d62728",
        "skip_color": "#ff7f0e",
        "neutral_color": "#1f77b4",
    }

    @staticmethod
    def create_5_layer_dashboard(
        comprehensive_results: ComprehensiveResults, config: Optional[Dict[str, Any]] = None
    ) -> go.Figure:
        """
        Create comprehensive 5-layer validation dashboard.

        Parameters
        ----------
        comprehensive_results : ComprehensiveResults
            Complete validation results from all layers
        config : dict, optional
            Chart styling configuration

        Returns
        -------
        go.Figure
            Interactive dashboard showing all validation layers
        """
        chart_config = {**ValidationCharts.DEFAULT_CONFIG, **(config or {})}

        # Get layer details
        layer_details = comprehensive_results.get_validation_layer_details()
        failure_analysis = comprehensive_results.get_failure_analysis()

        # Create subplots: 2x3 grid (layer status + metrics)
        fig = make_subplots(
            rows=2,
            cols=3,
            subplot_titles=[
                "Validation Layer Status",
                "Layer Performance Metrics",
                "Failure Analysis",
                "Overall Progress",
                "Statistical Significance",
                "Deployment Readiness",
            ],
            specs=[
                [{"type": "indicator"}, {"type": "bar"}, {"type": "table"}],
                [{"type": "indicator"}, {"type": "scatter"}, {"type": "indicator"}],
            ],
            vertical_spacing=0.12,
            horizontal_spacing=0.08,
        )

        # 1. Layer Status Indicators (Row 1, Col 1)
        ValidationCharts._add_layer_status_indicators(fig, layer_details, chart_config, row=1, col=1)

        # 2. Performance Metrics Bar Chart (Row 1, Col 2)
        ValidationCharts._add_performance_metrics_bars(fig, layer_details, chart_config, row=1, col=2)

        # 3. Failure Analysis Table (Row 1, Col 3) - will be added as annotation
        ValidationCharts._add_failure_analysis_table(fig, failure_analysis, chart_config)

        # 4. Overall Progress Gauge (Row 2, Col 1)
        ValidationCharts._add_overall_progress_gauge(fig, comprehensive_results, chart_config, row=2, col=1)

        # 5. Statistical Significance Scatter (Row 2, Col 2)
        ValidationCharts._add_statistical_significance_scatter(fig, layer_details, chart_config, row=2, col=2)

        # 6. Deployment Readiness Indicator (Row 2, Col 3)
        ValidationCharts._add_deployment_readiness(fig, comprehensive_results, chart_config, row=2, col=3)

        # Update layout
        fig.update_layout(
            title={
                "text": f"5-Layer Validation Dashboard - {comprehensive_results.validation_strength}",
                "x": 0.5,
                "xanchor": "center",
                "font": {"size": 20},
            },
            width=chart_config["width"],
            height=chart_config["height"] + 200,  # Extra height for complex dashboard
            template=chart_config["theme"],
            showlegend=False,
        )

        return fig

    @staticmethod
    def _add_layer_status_indicators(
        fig: go.Figure, layer_details: Dict[str, ValidationLayerDetail], config: Dict[str, Any], row: int, col: int
    ):
        """Add layer status indicators to the dashboard."""
        passed_count = sum(1 for detail in layer_details.values() if detail.passed)
        total_count = len([d for d in layer_details.values() if d.status != "SKIPPED"])

        # Create status summary as gauge. The numerator can only ever reach the
        # four formal gates while the denominator counts every executed layer,
        # so the note travels with the number that cannot reach it.
        fig.add_trace(
            go.Indicator(
                mode="gauge+number+delta",
                value=passed_count,
                domain={"x": [0, 1], "y": [0, 1]},
                title={
                    "text": (
                        f"Layers Passed<br><span style='font-size:0.8em'>{passed_count}/{total_count} layers</span>"
                        f"<br><span style='font-size:0.6em'>{LAYERS_PASSED_NOTE}</span>"
                    )
                },
                delta={"reference": total_count, "valueformat": ".0f"},
                gauge={
                    "axis": {"range": [None, total_count]},
                    "bar": {"color": config["pass_color"]},
                    "steps": [
                        {"range": [0, total_count * 0.4], "color": "lightgray"},
                        {"range": [total_count * 0.4, total_count * 0.8], "color": "gray"},
                    ],
                    "threshold": {
                        "line": {"color": config["fail_color"], "width": 4},
                        "thickness": 0.75,
                        "value": total_count * 0.8,
                    },
                },
            ),
            row=row,
            col=col,
        )

    @staticmethod
    def _add_performance_metrics_bars(
        fig: go.Figure, layer_details: Dict[str, ValidationLayerDetail], config: Dict[str, Any], row: int, col: int
    ):
        """Add performance metrics as horizontal bar chart."""
        layer_names = []
        metric_values = []
        colors = []

        for layer_name, detail in layer_details.items():
            if detail.status != "SKIPPED":
                display_name = layer_name.replace("_", " ").replace("layer ", "L").title()
                layer_names.append(display_name)

                # Extract primary metric for this layer.
                # A NaN p_value (e.g. NOT_VALIDATABLE degenerate permutation null) is
                # excluded here so the layer falls through to the next available metric
                # instead of plotting a NaN bar.
                if detail.p_value is not None and np.isfinite(detail.p_value):
                    metric_values.append(1 - detail.p_value)  # Convert p-value to "significance score"
                elif detail.mean_oos_performance is not None:
                    metric_values.append(max(0, detail.mean_oos_performance))
                elif detail.sizing_success_rate is not None:
                    metric_values.append(detail.sizing_success_rate)
                elif detail.percentile_rank is not None:
                    metric_values.append(detail.percentile_rank / 100)
                else:
                    metric_values.append(0.5 if detail.passed else 0.1)

                # A DESCRIPTIVE layer is drawn neutral: it ran no gate, and the
                # fail red is a verdict this bar has no business reporting.
                if detail.is_descriptive:
                    colors.append(config["neutral_color"])
                else:
                    colors.append(config["pass_color"] if detail.passed else config["fail_color"])

        fig.add_trace(
            go.Bar(
                y=layer_names,
                x=metric_values,
                orientation="h",
                marker_color=colors,
                name="Performance Score",
                hovertemplate="<b>%{y}</b><br>Score: %{x:.2f}<extra></extra>",
            ),
            row=row,
            col=col,
        )

    @staticmethod
    def _add_failure_analysis_table(fig: go.Figure, failure_analysis: Dict[str, List[str]], config: Dict[str, Any]):
        """Add failure analysis as table annotation."""
        if not failure_analysis:
            return

        # Create failure summary text
        failure_text = "<b>Failure Analysis:</b><br><br>"
        for layer_name, reasons in failure_analysis.items():
            layer_display = layer_name.replace("_", " ").title()
            failure_text += f"<b>{layer_display}:</b><br>"
            for reason in reasons[:2]:  # Limit to top 2 reasons for space
                failure_text += f"• {reason}<br>"
            if len(reasons) > 2:
                failure_text += f"• ... and {len(reasons) - 2} more<br>"
            failure_text += "<br>"

        fig.add_annotation(
            x=0.85,
            y=0.85,
            xref="paper",
            yref="paper",
            text=failure_text,
            showarrow=False,
            align="left",
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor=config["fail_color"],
            borderwidth=1,
            font={"size": 10},
        )

    @staticmethod
    def _add_overall_progress_gauge(
        fig: go.Figure, comprehensive_results: ComprehensiveResults, config: Dict[str, Any], row: int, col: int
    ):
        """Add overall validation progress gauge."""
        overall_score = comprehensive_results.overall_score

        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=overall_score * 100,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Overall<br>Validation Score"},
                number={"suffix": "%", "font": {"size": 20}},
                gauge={
                    "axis": {"range": [None, 100]},
                    "bar": {"color": config["neutral_color"]},
                    "steps": [
                        {"range": [0, 40], "color": _hex_to_rgba(config["fail_color"], 0.3)},
                        {"range": [40, 80], "color": _hex_to_rgba(config["skip_color"], 0.3)},
                        {"range": [80, 100], "color": _hex_to_rgba(config["pass_color"], 0.3)},
                    ],
                    "threshold": {"line": {"color": "black", "width": 4}, "thickness": 0.75, "value": 80},
                },
            ),
            row=row,
            col=col,
        )

    @staticmethod
    def _add_statistical_significance_scatter(
        fig: go.Figure, layer_details: Dict[str, ValidationLayerDetail], config: Dict[str, Any], row: int, col: int
    ):
        """Add statistical significance scatter plot."""
        p_values = []
        effect_sizes = []
        layer_names = []
        colors = []

        for layer_name, detail in layer_details.items():
            # A NaN p_value (e.g. NOT_VALIDATABLE degenerate permutation null) is
            # excluded here rather than plotted — a NaN marker/effect-size estimate
            # is not a real statistical point and would also corrupt the min/max
            # bounds used for the alpha threshold line below.
            if detail.p_value is not None and np.isfinite(detail.p_value):
                p_values.append(detail.p_value)
                # Estimate effect size based on p-value (rough approximation)
                effect_sizes.append(-np.log10(detail.p_value + 1e-10) / 5)  # Rough conversion
                layer_names.append(layer_name.replace("_", " ").title())
                colors.append(config["pass_color"] if detail.is_significant else config["fail_color"])

        if p_values:
            fig.add_trace(
                go.Scatter(
                    x=effect_sizes,
                    y=p_values,
                    mode="markers",
                    marker=dict(size=10, color=colors, line=dict(width=1, color="black")),
                    text=layer_names,
                    hovertemplate="<b>%{text}</b><br>P-value: %{y:.3f}<br>Effect Size: %{x:.2f}<extra></extra>",
                    name="Statistical Tests",
                ),
                row=row,
                col=col,
            )

            # Significance threshold at p=0.05, drawn as a cell-scoped Scatter line.
            # add_hline/add_vline scan every subplot (including indicator cells, which
            # have no x/y axis) and raise PlotlyKeyError under the installed plotly version.
            x_lo, x_hi = min(effect_sizes), max(effect_sizes)
            if x_lo == x_hi:
                x_lo, x_hi = x_lo - 0.1, x_hi + 0.1
            fig.add_trace(
                go.Scatter(
                    x=[x_lo, x_hi],
                    y=[0.05, 0.05],
                    mode="lines",
                    line=dict(dash="dash", color="red"),
                    name="α = 0.05",
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=row,
                col=col,
            )

    @staticmethod
    def _add_deployment_readiness(
        fig: go.Figure, comprehensive_results: ComprehensiveResults, config: Dict[str, Any], row: int, col: int
    ):
        """Add deployment readiness indicator."""
        readiness_score = 1.0 if comprehensive_results.deployment_ready else 0.0
        readiness_color = config["pass_color"] if comprehensive_results.deployment_ready else config["fail_color"]

        fig.add_trace(
            go.Indicator(
                mode="number+delta",
                value=readiness_score,
                domain={"x": [0, 1], "y": [0, 1]},
                title={
                    "text": f"Deployment<br>Status<br><span style='font-size:0.8em'>{comprehensive_results.robustness_rating}</span>"
                },
                delta={
                    "reference": 0.5,
                    "increasing": {"color": config["pass_color"]},
                    "decreasing": {"color": config["fail_color"]},
                },
                number={"font": {"size": 40, "color": readiness_color}, "valueformat": ".0%"},
            ),
            row=row,
            col=col,
        )

    @staticmethod
    def create_walkforward_comparison_table(
        walk_forward_results: WalkForwardResults, config: Optional[Dict[str, Any]] = None
    ) -> go.Figure:
        """
        Create detailed walk-forward comparison table.

        Parameters
        ----------
        walk_forward_results : WalkForwardResults
            Walk-forward validation results
        config : dict, optional
            Chart styling configuration

        Returns
        -------
        go.Figure
            Interactive table with period-by-period comparison
        """
        chart_config = {**ValidationCharts.DEFAULT_CONFIG, **(config or {})}

        # Get comparison data
        comparison_df = walk_forward_results.get_period_comparison_table()

        if comparison_df.empty:
            # Create empty table message
            fig = go.Figure()
            fig.add_annotation(
                text="No walk-forward data available",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=16),
            )
            return fig

        # Create interactive table
        fig = go.Figure(
            data=[
                go.Table(
                    header=dict(
                        values=list(comparison_df.columns),
                        fill_color="lightblue",
                        align="center",
                        font=dict(size=12, color="black"),
                    ),
                    cells=dict(
                        values=[comparison_df[col] for col in comparison_df.columns],
                        fill_color=[
                            [
                                "lightgreen"
                                if isinstance(val, (int, float)) and val > 0
                                else "lightcoral"
                                if isinstance(val, (int, float)) and val < 0
                                else "white"
                                for val in comparison_df[col]
                            ]
                            for col in comparison_df.columns
                        ],
                        align="center",
                        font=dict(size=11),
                    ),
                )
            ]
        )

        fig.update_layout(
            title="Walk-Forward Period Comparison",
            width=chart_config["width"],
            height=600,
            template=chart_config["theme"],
        )

        return fig

    @staticmethod
    def create_walkforward_performance_charts(
        walk_forward_results: WalkForwardResults, config: Optional[Dict[str, Any]] = None
    ) -> go.Figure:
        """
        Create walk-forward performance evolution charts.

        Parameters
        ----------
        walk_forward_results : WalkForwardResults
            Walk-forward validation results
        config : dict, optional
            Chart styling configuration

        Returns
        -------
        go.Figure
            Multi-panel chart showing performance evolution
        """
        chart_config = {**ValidationCharts.DEFAULT_CONFIG, **(config or {})}

        # Get time series data
        time_series_df = walk_forward_results.get_performance_time_series()

        if time_series_df.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="No time series data available",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=16),
            )
            return fig

        # Create subplots
        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=[
                "IS vs OOS Performance Over Time",
                "Cumulative OOS Performance",
                "Performance Ratio (OOS/IS)",
                "Parameter Stability",
            ],
            vertical_spacing=0.12,
        )

        ValidationCharts._add_walkforward_is_oos_panel(fig, time_series_df, chart_config)
        ValidationCharts._add_walkforward_cumulative_panel(fig, time_series_df, chart_config)
        ValidationCharts._add_walkforward_ratio_panel(fig, time_series_df, chart_config)
        ValidationCharts._add_walkforward_stability_panel(fig, time_series_df)

        fig.update_layout(
            title="Walk-Forward Performance Analysis",
            width=chart_config["width"],
            height=chart_config["height"] + 100,
            template=chart_config["theme"],
            showlegend=True,
        )

        return fig

    @staticmethod
    def _add_walkforward_is_oos_panel(fig: go.Figure, time_series_df: pd.DataFrame, config: Dict[str, Any]) -> None:
        """Add the in-sample vs out-of-sample performance lines (row 1, col 1)."""
        fig.add_trace(
            go.Scatter(
                x=time_series_df["Period"],
                y=time_series_df["IS_Performance"],
                mode="lines+markers",
                name="In-Sample",
                line=dict(color=config["pass_color"]),
                hovertemplate="Period %{x}<br>IS Performance: %{y:.3f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=time_series_df["Period"],
                y=time_series_df["OOS_Performance"],
                mode="lines+markers",
                name="Out-of-Sample",
                line=dict(color=config["fail_color"]),
                hovertemplate="Period %{x}<br>OOS Performance: %{y:.3f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    @staticmethod
    def _add_walkforward_cumulative_panel(fig: go.Figure, time_series_df: pd.DataFrame, config: Dict[str, Any]) -> None:
        """Add the cumulative out-of-sample performance line (row 1, col 2)."""
        fig.add_trace(
            go.Scatter(
                x=time_series_df["Period"],
                y=time_series_df["Cumulative_OOS"],
                mode="lines+markers",
                name="Cumulative OOS",
                line=dict(color=config["neutral_color"]),
                hovertemplate="Period %{x}<br>Cumulative: %{y:.3f}<extra></extra>",
            ),
            row=1,
            col=2,
        )

    @staticmethod
    def _add_walkforward_ratio_panel(fig: go.Figure, time_series_df: pd.DataFrame, config: Dict[str, Any]) -> None:
        """Add the OOS/IS performance ratio line with its 1.0 reference (row 2, col 1)."""
        fig.add_trace(
            go.Scatter(
                x=time_series_df["Period"],
                y=time_series_df["Performance_Ratio"],
                mode="lines+markers",
                name="OOS/IS Ratio",
                line=dict(color=config["skip_color"]),
                hovertemplate="Period %{x}<br>Ratio: %{y:.3f}<extra></extra>",
            ),
            row=2,
            col=1,
        )

        # Add ratio reference line at 1.0
        fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=2, col=1)

    @staticmethod
    def _add_walkforward_stability_panel(fig: go.Figure, time_series_df: pd.DataFrame) -> None:
        """Add the Optimal F evolution line when available (row 2, col 2)."""
        if "Optimal_F" in time_series_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=time_series_df["Period"],
                    y=time_series_df["Optimal_F"],
                    mode="lines+markers",
                    name="Optimal F",
                    line=dict(color="purple"),
                    hovertemplate="Period %{x}<br>Optimal F: %{y:.3f}<extra></extra>",
                ),
                row=2,
                col=2,
            )

    @staticmethod
    def create_statistical_significance_suite(
        permutation_results: PermutationResults, config: Optional[Dict[str, Any]] = None
    ) -> go.Figure:
        """
        Create comprehensive statistical significance visualization suite.

        Parameters
        ----------
        permutation_results : PermutationResults
            Permutation test results
        config : dict, optional
            Chart styling configuration

        Returns
        -------
        go.Figure
            Multi-panel statistical analysis dashboard
        """
        chart_config = {**ValidationCharts.DEFAULT_CONFIG, **(config or {})}

        # Get statistical analysis data
        effect_analysis = permutation_results.get_effect_size_analysis()
        power_analysis = permutation_results.get_statistical_power_analysis()
        pvalue_dist = permutation_results.get_pvalue_distribution()

        # NOT_COMPUTABLE guard: get_effect_size_analysis()/get_statistical_power_analysis()
        # return all-None numeric fields (never a faked/capped number) when the observed
        # test statistic or effect size is non-finite (e.g. -inf from a fully-filtered
        # permutation baseline, see Phase 1 min-trades gate). Render an explicit
        # "not computable" annotation for the affected subplot(s) instead of crashing
        # on abs(None)/None*100, matching the Phase 2 report's convention.
        #
        # A NaN p_value (e.g. NOT_VALIDATABLE degenerate permutation null, see
        # PermutationLayer) can coexist with a FINITE test_statistic and effect_size —
        # in that case every panel below must still be gated on p_value_finite, not
        # just stat_finite/effect_computable. Without this, the P-value Distribution
        # histogram falls back to get_pvalue_distribution()'s synthetic
        # np.random.beta(...) draw (max(0.1, nan * 100) silently returns 0.1 because
        # Python's max() short-circuits on the first argument when compared to NaN),
        # the Effect Size gauge renders a real-looking Cohen's d, and the Statistical
        # Power bar renders a fabricated "current power" — none of which are backed
        # by a real p-value.
        p_value_finite = bool(np.isfinite(permutation_results.p_value))
        effect_computable = effect_analysis.effect_size_magnitude != "NOT_COMPUTABLE" and p_value_finite
        power_computable = power_analysis.power_assessment != "NOT_COMPUTABLE" and p_value_finite
        stat_finite = bool(np.isfinite(permutation_results.test_statistic))

        # The Effect Size cell renders a go.Indicator (a "domain"-type subplot) when
        # computable; a domain-type subplot cannot host fig.add_annotation, so fall
        # back to a plain "xy" cell (no axes shown) to carry the not-computable text.
        effect_spec = {"type": "indicator"} if effect_computable else {"type": "xy"}

        # Create subplots
        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=[
                "P-value Distribution",
                "Effect Size Analysis",
                "Statistical Power Analysis",
                "Confidence Intervals",
            ],
            specs=[[{"type": "histogram"}, effect_spec], [{"type": "bar"}, {"type": "scatter"}]],
            vertical_spacing=0.15,
        )

        ValidationCharts._add_pvalue_panel(fig, pvalue_dist, p_value_finite, chart_config["neutral_color"])
        ValidationCharts._add_effect_size_panel(
            fig,
            effect_analysis,
            effect_computable,
            chart_config["pass_color"],
            chart_config["skip_color"],
        )
        ValidationCharts._add_power_panel(
            fig,
            power_analysis,
            power_computable,
            chart_config["pass_color"],
            chart_config["fail_color"],
        )
        ValidationCharts._add_confidence_interval_panel(
            fig,
            permutation_results,
            effect_analysis,
            stat_finite,
            effect_computable,
            p_value_finite,
            chart_config["neutral_color"],
        )

        fig.update_layout(
            title="Statistical Significance Analysis Suite",
            width=chart_config["width"],
            height=chart_config["height"] + 100,
            template=chart_config["theme"],
            showlegend=False,
        )

        return fig

    @staticmethod
    def _add_pvalue_panel(
        fig: go.Figure,
        pvalue_dist: np.ndarray,
        p_value_finite: bool,
        neutral_color: str,
    ) -> None:
        """Add the p-value histogram (row 1, col 1) or a not-computable note."""
        if p_value_finite:
            fig.add_trace(
                go.Histogram(
                    x=pvalue_dist,
                    nbinsx=50,
                    name="P-value Distribution",
                    marker_color=neutral_color,
                    opacity=0.7,
                    hovertemplate="P-value Range: %{x}<br>Count: %{y}<extra></extra>",
                ),
                row=1,
                col=1,
            )

            # Significance threshold at α=0.05, drawn as a cell-scoped Scatter line.
            # add_vline scans every subplot (incl. the indicator cell at (1,2)) and raises
            # PlotlyKeyError under the installed plotly version; a Scatter avoids that path.
            counts, _ = np.histogram(pvalue_dist, bins=50)
            y_hi = float(counts.max()) if counts.size and counts.max() > 0 else 1.0
            fig.add_trace(
                go.Scatter(
                    x=[0.05, 0.05],
                    y=[0, y_hi],
                    mode="lines",
                    line=dict(dash="dash", color="red"),
                    name="α = 0.05",
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )
        else:
            fig.update_xaxes(visible=False, row=1, col=1)
            fig.update_yaxes(visible=False, row=1, col=1)
            fig.add_annotation(
                text="Not computable — p-value is not finite (degenerate permutation null).",
                xref="x domain",
                yref="y domain",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=13, color="#dc3545"),
                align="center",
                row=1,
                col=1,
            )

    @staticmethod
    def _add_effect_size_panel(
        fig: go.Figure,
        effect_analysis: EffectSizeAnalysis,
        effect_computable: bool,
        pass_color: str,
        skip_color: str,
    ) -> None:
        """Add the effect size gauge (row 1, col 2) or a not-computable note."""
        if effect_computable:
            effect_color = pass_color if effect_analysis.practical_significance else skip_color

            fig.add_trace(
                go.Indicator(
                    mode="gauge+number",
                    value=abs(effect_analysis.cohens_d),
                    domain={"x": [0, 1], "y": [0, 1]},
                    title={
                        "text": f"Effect Size<br><span style='font-size:0.8em'>{effect_analysis.effect_size_magnitude}</span>"
                    },
                    number={"font": {"size": 20}},
                    gauge={
                        "axis": {"range": [None, 2.0]},
                        "bar": {"color": effect_color},
                        "steps": [
                            {"range": [0, 0.2], "color": "lightgray"},
                            {"range": [0.2, 0.5], "color": "gray"},
                            {"range": [0.5, 0.8], "color": "darkgray"},
                        ],
                        "threshold": {
                            "line": {"color": "black", "width": 4},
                            "thickness": 0.75,
                            "value": 0.3,  # Practical significance threshold
                        },
                    },
                ),
                row=1,
                col=2,
            )
        else:
            fig.update_xaxes(visible=False, row=1, col=2)
            fig.update_yaxes(visible=False, row=1, col=2)
            fig.add_annotation(
                text="Not computable — observed statistic is not finite (see Phase 1).",
                xref="x domain",
                yref="y domain",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=13, color="#dc3545"),
                align="center",
                row=1,
                col=2,
            )

    @staticmethod
    def _add_power_panel(
        fig: go.Figure,
        power_analysis: StatisticalPowerAnalysis,
        power_computable: bool,
        pass_color: str,
        fail_color: str,
    ) -> None:
        """Add the statistical power bars (row 2, col 1) or a not-computable note."""
        if power_computable:
            power_categories = ["Current Power", "80% Power", "90% Power", "95% Power"]
            power_values = [power_analysis.estimated_power * 100, 80, 90, 95]

            fig.add_trace(
                go.Bar(
                    x=power_categories,
                    y=power_values,
                    name="Power %",
                    marker_color=[pass_color if p >= 80 else fail_color for p in power_values],
                    hovertemplate="%{x}<br>Power: %{y:.1f}%<extra></extra>",
                ),
                row=2,
                col=1,
            )
        else:
            fig.update_xaxes(visible=False, row=2, col=1)
            fig.update_yaxes(visible=False, row=2, col=1)
            fig.add_annotation(
                text="Not computable — observed statistic is not finite (see Phase 1).",
                xref="x domain",
                yref="y domain",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=13, color="#dc3545"),
                align="center",
                row=2,
                col=1,
            )

    @staticmethod
    def _add_confidence_interval_panel(
        fig: go.Figure,
        permutation_results: PermutationResults,
        effect_analysis: EffectSizeAnalysis,
        stat_finite: bool,
        effect_computable: bool,
        p_value_finite: bool,
        neutral_color: str,
    ) -> None:
        """Add the confidence interval panel (row 2, col 2) and the omission note."""
        # 4. Confidence Intervals
        # Non-finite metrics (test statistic and/or effect size, see NOT_COMPUTABLE
        # guard above) are excluded row-by-row rather than plotted as -inf points —
        # a marker/error-bar "at infinity" is not a real confidence interval.
        ci_rows: List[Dict[str, Any]] = []
        if stat_finite:
            ci_rows.append(
                {
                    "Metric": "Test Statistic",
                    "Point_Estimate": permutation_results.test_statistic,
                    "CI_Lower": permutation_results.confidence_interval[0],
                    "CI_Upper": permutation_results.confidence_interval[1],
                }
            )
        if effect_computable:
            ci_rows.append(
                {
                    "Metric": "Effect Size",
                    "Point_Estimate": effect_analysis.cohens_d,
                    "CI_Lower": effect_analysis.effect_size_ci_lower,
                    "CI_Upper": effect_analysis.effect_size_ci_upper,
                }
            )
        # A NaN p_value (e.g. NOT_VALIDATABLE degenerate permutation null) must not
        # fabricate a CI row via max(0, nan - 0.01) — `nan > 0` is False in Python,
        # so max() silently returns 0, faking a confidence interval that was never
        # computed. Skip the row entirely instead.
        if p_value_finite:
            ci_rows.append(
                {
                    "Metric": "P-value",
                    "Point_Estimate": permutation_results.p_value,
                    "CI_Lower": max(0.0, permutation_results.p_value - 0.01),  # Rough CI for p-value
                    "CI_Upper": min(1.0, permutation_results.p_value + 0.01),  # Rough CI for p-value
                }
            )
        ci_data = pd.DataFrame(ci_rows)

        if not ci_data.empty:
            fig.add_trace(
                go.Scatter(
                    x=ci_data["Point_Estimate"],
                    y=ci_data["Metric"],
                    mode="markers",
                    marker=dict(size=10, color=neutral_color),
                    name="Point Estimates",
                    hovertemplate="%{y}<br>Estimate: %{x:.3f}<extra></extra>",
                ),
                row=2,
                col=2,
            )

            # Add confidence interval error bars
            for i, row_data in ci_data.iterrows():
                fig.add_shape(
                    type="line",
                    x0=row_data["CI_Lower"],
                    x1=row_data["CI_Upper"],
                    y0=i,
                    y1=i,
                    line=dict(color=neutral_color, width=3),
                    row=2,
                    col=2,
                )
        else:
            fig.update_xaxes(visible=False, row=2, col=2)
            fig.update_yaxes(visible=False, row=2, col=2)
            fig.add_annotation(
                text="No confidence intervals computable (see Phase 1).",
                xref="x domain",
                yref="y domain",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=13, color="#dc3545"),
                align="center",
                row=2,
                col=2,
            )

        if not stat_finite or not effect_computable or not p_value_finite:
            fig.add_annotation(
                text="Test Statistic / Effect Size / P-value omitted — not computable (see Phase 1).",
                xref="x domain",
                yref="y domain",
                x=0.5,
                y=1.08,
                showarrow=False,
                font=dict(size=11, color="#dc3545"),
                align="center",
                row=2,
                col=2,
            )

    @staticmethod
    def create_failure_analysis_dashboard(
        comprehensive_results: ComprehensiveResults, config: Optional[Dict[str, Any]] = None
    ) -> go.Figure:
        """
        Create detailed failure analysis dashboard.

        Parameters
        ----------
        comprehensive_results : ComprehensiveResults
            Complete validation results
        config : dict, optional
            Chart styling configuration

        Returns
        -------
        go.Figure
            Detailed failure analysis with recommendations
        """
        chart_config = {**ValidationCharts.DEFAULT_CONFIG, **(config or {})}

        failure_analysis = comprehensive_results.get_failure_analysis()

        if not failure_analysis:
            fig = go.Figure()
            fig.add_annotation(
                text="🎉 All validation layers passed successfully!<br>No failure analysis needed.",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=18, color=chart_config["pass_color"]),
            )
            fig.update_layout(title="Failure Analysis - All Tests Passed", template=chart_config["theme"])
            return fig

        # Create failure summary visualization
        fig = make_subplots(
            rows=2,
            cols=1,
            subplot_titles=["Failed Layers Overview", "Detailed Failure Reasons"],
            specs=[[{"type": "bar"}], [{"type": "table"}]],
            row_heights=[0.4, 0.6],
            vertical_spacing=0.15,
        )

        # 1. Failed layers bar chart
        failed_layers = []
        failure_counts = []
        colors = []

        for layer_name, reasons in failure_analysis.items():
            display_name = layer_name.replace("_", " ").title()
            failed_layers.append(display_name)
            failure_counts.append(len(reasons))
            colors.append(chart_config["fail_color"])

        fig.add_trace(
            go.Bar(
                x=failed_layers,
                y=failure_counts,
                marker_color=colors,
                name="Failure Count",
                hovertemplate="<b>%{x}</b><br>Issues: %{y}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        # 2. Detailed failure table
        table_data = []
        for layer_name, reasons in failure_analysis.items():
            for i, reason in enumerate(reasons):
                table_data.append(
                    {
                        "Layer": layer_name.replace("_", " ").title(),
                        "Issue #": i + 1,
                        "Failure Reason": reason,
                        "Severity": "HIGH"
                        if "significant" in reason.lower() or "negative" in reason.lower()
                        else "MEDIUM",
                    }
                )

        if table_data:
            table_df = pd.DataFrame(table_data)

            fig.add_trace(
                go.Table(
                    header=dict(
                        values=list(table_df.columns),
                        fill_color="lightcoral",
                        align="center",
                        font=dict(size=12, color="white"),
                    ),
                    cells=dict(
                        values=[table_df[col] for col in table_df.columns],
                        fill_color=[
                            ["lightcoral" if severity == "HIGH" else "lightyellow" for severity in table_df["Severity"]]
                            if col == "Failure Reason"
                            else "white"
                            for col in table_df.columns
                        ],
                        align="left",
                        font=dict(size=10),
                    ),
                ),
                row=2,
                col=1,
            )

        fig.update_layout(
            title=f"Failure Analysis Dashboard - {len(failure_analysis)} Failed Layers",
            width=chart_config["width"],
            height=800,
            template=chart_config["theme"],
            showlegend=False,
        )

        return fig
