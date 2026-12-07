"""
Phase 3: Walk-Forward Testing Report Generator

Generates detailed HTML reports for Phase 3 walk-forward results including:
- Per-period IS vs OOS performance bar chart
- Cumulative OOS equity curve
- Parameter stability across periods
- Summary statistics and statistical test results
- A DESCRIPTIVE consistency panel — Layer 3 reports no PASS/FAIL verdict (P4b)
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.core.validation.results.walk_forward_results import L3_PANEL_STATUS
from src.visualization.core.chart_factory import ChartFactory
from src.visualization.generators.phase_generators.base_phase_generator import BasePhaseGenerator

if TYPE_CHECKING:
    from src.core.result_types.tester_results import WalkForwardResults


class WalkForwardReportGenerator(BasePhaseGenerator):
    """
    Generate Phase 3 Walk-Forward Testing detailed reports.

    Creates comprehensive analysis of walk-forward results including
    per-period IS vs OOS performance comparison, cumulative OOS equity,
    parameter stability, and statistical test summaries.

    Performance values (train_performance, oos_performance) are LOG RETURNS.
    They are converted to simple returns at the display boundary.
    """

    def __init__(self, template_dir: Optional[str] = None):
        """Initialize walk-forward report generator."""
        super().__init__(template_dir)
        self.phase_number = 3
        self.phase_name = "Walk-Forward Testing"

    def generate_phase_report(
        self,
        phase_results: "WalkForwardResults",
        output_path: Union[str, Path],
        strategy_info: Dict[str, Any],
        title: Optional[str] = None,
        **kwargs,
    ) -> Path:
        """
        Generate Phase 3 walk-forward detailed report.

        Parameters
        ----------
        phase_results : WalkForwardResults
            Results from Phase 3 walk-forward testing
        output_path : str or Path
            Output file path for HTML report
        strategy_info : Dict[str, Any]
            Information about the strategy being validated
        title : str, optional
            Custom report title
        **kwargs
            Additional parameters (ignored)

        Returns
        -------
        Path
            Path to generated HTML report
        """
        if title is None:
            strategy_name = strategy_info.get("name", "Strategy")
            title = f"{strategy_name} - Phase 3: Walk-Forward Testing"

        # Build base template context
        context = self.get_phase_template_context(phase_results, strategy_info, title)

        # Add walk-forward specific data
        context.update(
            {
                "wf_summary": self._build_summary(phase_results),
                "period_rows": self._build_period_rows(phase_results),
                "performance_chart": self._create_performance_comparison_chart(phase_results),
                "cumulative_chart": self._create_cumulative_oos_chart(phase_results),
                "stability_analysis": self._build_stability_analysis(phase_results),
                "statistical_tests": self._build_statistical_tests(phase_results),
                "consistency_panel": self._build_consistency_panel(phase_results),
                "verdict": phase_results.recommendation,
                # Layer 3 has no PASS to report (P4b/`DG7`) and therefore no
                # FAIL either. `verdict_pass` was never True, so the header
                # rendered every Layer 3 report in fail red under a DESCRIPTIVE
                # badge. The flag is gone: `verdict_descriptive` tells the
                # template to lay out a NEUTRAL header with no verdict badge.
                "verdict_descriptive": phase_results.recommendation == L3_PANEL_STATUS,
                "signal_legend": strategy_info.get("signal_legend", {}),
                "allow_long": strategy_info.get("allow_long", True),
                "allow_short": strategy_info.get("allow_short", False),
            }
        )

        return self.generate_report("walk_forward_report.html", output_path, context)

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------

    def _build_summary(self, results: "WalkForwardResults") -> Dict[str, Any]:
        """Build display-ready summary statistics dict.

        Note: mean_oos_performance and related stats are LOG RETURNS.
        Convert to simple returns for display.
        """
        stats = results.summary_stats

        # Convert log returns to simple returns for display
        mean_simple = (
            np.exp(stats.mean_oos_performance) - 1 if np.isfinite(stats.mean_oos_performance) else float("nan")
        )
        min_simple = np.exp(stats.min_oos_performance) - 1 if np.isfinite(stats.min_oos_performance) else float("nan")
        max_simple = np.exp(stats.max_oos_performance) - 1 if np.isfinite(stats.max_oos_performance) else float("nan")

        return {
            "n_periods": results.n_periods,
            "window_type": results.window_type,
            "valid_periods": stats.valid_periods,
            "nan_periods": stats.nan_periods,
            "positive_periods": stats.positive_periods,
            "total_periods": stats.total_periods,
            "success_rate": stats.success_rate,
            "data_completeness": stats.data_completeness,
            # Log-space values kept for statistical reference
            "mean_oos_log": stats.mean_oos_performance,
            "std_oos_log": stats.std_oos_performance,
            # Simple return display values
            "mean_oos_simple": mean_simple,
            "min_oos_simple": min_simple,
            "max_oos_simple": max_simple,
        }

    # ------------------------------------------------------------------
    # Per-period table rows
    # ------------------------------------------------------------------

    def _build_period_rows(self, results: "WalkForwardResults") -> List[Dict[str, Any]]:
        """Build per-period data rows for template rendering.

        IS and OOS performances are LOG RETURNS — convert to simple returns.
        """
        rows = []
        for period in results.oos_results:
            is_log = period.train_performance
            oos_log = period.oos_performance

            is_simple = np.exp(is_log) - 1 if np.isfinite(is_log) else float("nan")
            oos_simple = np.exp(oos_log) - 1 if np.isfinite(oos_log) else float("nan")

            degradation = (
                is_simple - oos_simple if (np.isfinite(is_simple) and np.isfinite(oos_simple)) else float("nan")
            )

            rows.append(
                {
                    "period": period.period,
                    "train_size": period.train_size,
                    "oos_size": period.oos_size,
                    "is_pct": is_simple * 100 if np.isfinite(is_simple) else None,
                    "oos_pct": oos_simple * 100 if np.isfinite(oos_simple) else None,
                    "degradation_pct": degradation * 100 if np.isfinite(degradation) else None,
                    "is_positive": np.isfinite(oos_simple) and oos_simple > 0,
                    "best_params": str(period.best_params),
                }
            )
        return rows

    # ------------------------------------------------------------------
    # Charts
    # ------------------------------------------------------------------

    def _create_performance_comparison_chart(self, results: "WalkForwardResults") -> str:
        """
        Create grouped bar chart: IS vs OOS performance per period.

        Values are LOG RETURNS — converted to percentage simple returns for display.
        """
        if not results.oos_results:
            dummy = pd.Series([0.0], index=["No data"])
            fig = ChartFactory.create_line_chart(dummy, title="IS vs OOS Performance (no data)", y_label="Return (%)")
            return self.serialize_chart(fig)

        periods = [r.period for r in results.oos_results]
        is_pct = [
            (np.exp(r.train_performance) - 1) * 100 if np.isfinite(r.train_performance) else 0.0
            for r in results.oos_results
        ]
        oos_pct = [
            (np.exp(r.oos_performance) - 1) * 100 if np.isfinite(r.oos_performance) else 0.0
            for r in results.oos_results
        ]

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="In-Sample",
                x=[f"Period {p}" for p in periods],
                y=is_pct,
                marker_color="#2196F3",
                opacity=0.8,
            )
        )
        fig.add_trace(
            go.Bar(
                name="Out-of-Sample",
                x=[f"Period {p}" for p in periods],
                y=oos_pct,
                marker_color="#4CAF50",
                opacity=0.8,
            )
        )
        fig.update_layout(
            title="In-Sample vs Out-of-Sample Performance by Period",
            xaxis_title="Walk-Forward Period",
            yaxis_title="Return (%)",
            barmode="group",
            template="plotly_white",
            width=1200,
            height=500,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        # Add zero line
        fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)

        return self.serialize_chart(fig)

    def _create_cumulative_oos_chart(self, results: "WalkForwardResults") -> str:
        """
        Create cumulative OOS performance line chart.

        OOS performances are LOG RETURNS — cumulative equity = exp(cumsum(log_returns)) - 1.
        """
        if not results.oos_results:
            dummy = pd.Series([0.0], index=[0])
            fig = ChartFactory.create_line_chart(dummy, title="Cumulative OOS Equity (no data)", y_label="Equity (%)")
            return self.serialize_chart(fig)

        oos_log_returns = [r.oos_performance if np.isfinite(r.oos_performance) else 0.0 for r in results.oos_results]
        periods = [r.period for r in results.oos_results]

        # Cumulative equity: exp(cumsum(log_returns)) - 1
        cumulative_log = np.cumsum(oos_log_returns)
        cumulative_simple_pct = (np.exp(cumulative_log) - 1) * 100

        equity_series = pd.Series(cumulative_simple_pct, index=periods)
        fig = ChartFactory.create_line_chart(
            equity_series,
            title="Cumulative OOS Equity Curve",
            y_label="Cumulative Return (%)",
        )
        # Add zero line
        fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)

        return self.serialize_chart(fig)

    # ------------------------------------------------------------------
    # Parameter stability
    # ------------------------------------------------------------------

    def _build_stability_analysis(self, results: "WalkForwardResults") -> Dict[str, Any]:
        """Build parameter stability section from WalkForwardResults."""
        stability_metrics = results.get_parameter_stability_analysis()

        # Build per-parameter evolution data for display
        param_evolution: Dict[str, List[Any]] = {}
        for period_params in results.parameter_stability:
            for name, value in period_params.items():
                param_evolution.setdefault(name, []).append(value)

        return {
            "overall_stability": stability_metrics.overall_stability,
            "parameter_drift": stability_metrics.parameter_drift,
            "individual_stabilities": stability_metrics.individual_stabilities,
            "param_evolution": param_evolution,
            "has_stability_data": len(results.parameter_stability) >= 2,
        }

    # ------------------------------------------------------------------
    # Statistical tests
    # ------------------------------------------------------------------

    @staticmethod
    def _build_consistency_panel(results: "WalkForwardResults") -> Optional[Dict[str, Any]]:
        """The four descriptive Layer 3 indicators, flattened for the template.

        `None` on the legacy `tester.py` walk-forward path, which builds a
        `WalkForwardResults` without a panel; the template then skips the
        section rather than rendering four empty cells.
        """
        panel = results.consistency_panel
        if panel is None:
            return None
        return {
            "n_windows": panel.n_windows,
            "metric_name": panel.metric_name,
            "fraction_positive_windows": panel.fraction_positive_windows,
            "worst_window_performance": panel.worst_window_performance,
            "worst_window_period": panel.worst_window_period,
            "dispersion": panel.dispersion,
            "sign_test_n_positive": panel.sign_test_n_positive,
            "sign_test_p_value": panel.sign_test_p_value,
            "indicators": list(panel.INDICATORS),
        }

    def _build_statistical_tests(self, results: "WalkForwardResults") -> Dict[str, Any]:
        """Build statistical test results for template rendering.

        The one-sample consistency t-test is NOT rendered any more: Layer 3 no
        longer runs it (P4b/`DG7`), and the `ConsistencyPanel` answers the
        descriptive question it was standing in for.
        """
        tests = results.statistical_tests
        output: Dict[str, Any] = {}

        if tests.stability_test is not None:
            st = tests.stability_test
            output["stability"] = {
                "statistic": st.statistic,
                "p_value": st.p_value,
                "is_significant": st.is_significant,
                "interpretation": st.interpretation,
            }

        if tests.trend_test is not None:
            tt = tests.trend_test
            output["trend"] = {
                "statistic": tt.statistic,
                "p_value": tt.p_value,
                "is_significant": tt.is_significant,
                "interpretation": tt.interpretation,
            }

        output["any_significant"] = tests.any_significant
        output["all_significant"] = tests.all_significant
        # Significance level (alpha) used for the consistency/stability/trend tests.
        # WalkForwardResults.alpha is populated by the layer from its config; the
        # getattr fallback only matters for legacy pickles created before this
        # field existed.
        output["alpha"] = getattr(results, "alpha", 0.05)
        return output
