"""
Phase 5: Position Sizing Report Generator

Generates detailed HTML reports for Phase 5 position sizing validation results including:
- Unsized vs sized OOS performance comparison
- Optimal-f evolution across walk-forward periods
- Sizing success rate and improvement rate summary
- Final optimal f value and PASS/FAIL verdict
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.visualization.core.chart_factory import ChartFactory
from src.visualization.generators.phase_generators.base_phase_generator import BasePhaseGenerator

if TYPE_CHECKING:
    from src.core.result_types.tester_results import PositionSizingResults


class PositionSizingReportGenerator(BasePhaseGenerator):
    """
    Generate Phase 5 Position Sizing detailed reports.

    Creates comprehensive analysis of position sizing validation including
    optimal-f evolution across periods, unsized vs sized OOS performance
    comparison, and an overall PASS/FAIL verdict.

    Performance/return values in PositionSizingResults come from the
    calculate_performance_metrics helper which returns the selected metric
    (e.g. RoMAD) — NOT raw log returns — so we display them directly without
    exp() conversion.  The sizing_benefit values are metric differences and
    should also be displayed as-is.
    """

    def __init__(self, template_dir: Optional[str] = None):
        """Initialize position sizing report generator."""
        super().__init__(template_dir)
        self.phase_number = 5
        self.phase_name = "Position Sizing Validation"

    def generate_phase_report(
        self,
        phase_results: "PositionSizingResults",
        output_path: Union[str, Path],
        strategy_info: Dict[str, Any],
        title: Optional[str] = None,
        **kwargs,
    ) -> Path:
        """
        Generate Phase 5 position sizing detailed report.

        Parameters
        ----------
        phase_results : PositionSizingResults
            Results from Phase 5 position sizing validation
        output_path : str or Path
            Output file path for the HTML report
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
            title = f"{strategy_name} - Phase 5: Position Sizing Validation"

        # Build template context
        context = self.get_phase_template_context(phase_results, strategy_info, title)

        # Add position sizing-specific data
        context.update(
            {
                "sizing_summary": self._create_sizing_summary(phase_results),
                "performance_comparison": self._create_performance_comparison(phase_results),
                "optimal_f_evolution_chart": self._create_optimal_f_evolution_chart(phase_results),
                "performance_comparison_chart": self._create_performance_comparison_chart(phase_results),
                "period_details": self._create_period_details(phase_results),
                "config_summary": self._create_config_summary(phase_results),
                "path_risk": self._create_path_risk_section(phase_results),
            }
        )

        return self.generate_report("position_sizing_report.html", output_path, context)

    # -------------------------------------------------------------------------
    # Data extraction helpers
    # -------------------------------------------------------------------------

    def _create_sizing_summary(self, result: "PositionSizingResults") -> Dict[str, Any]:
        """Extract top-level sizing summary metrics."""
        summary = result.position_sizing_summary
        opt_f = summary.optimal_f_statistics

        return {
            "recommendation": result.recommendation,
            "recommendation_reason": result.recommendation_reason,
            "sizing_success_rate": summary.sizing_success_rate,
            "improvement_rate": summary.improvement_rate,
            "final_optimal_f": opt_f.final_f,
            "mean_optimal_f": opt_f.mean,
            "min_optimal_f": opt_f.min,
            "max_optimal_f": opt_f.max,
            "total_periods": summary.total_periods,
            "periods_with_sizing": summary.periods_with_sizing,
            "periods_improved": summary.periods_improved_by_sizing,
            "total_accumulated_trades": result.total_accumulated_trades,
            "min_trades_for_sizing": result.min_trades_for_sizing,
        }

    def _create_performance_comparison(self, result: "PositionSizingResults") -> Dict[str, Any]:
        """Build unsized vs sized performance comparison data.

        Note: pandas std() on a single-period sample is NaN (n=1, insufficient
        degrees of freedom) — not a bare "is not none" case. Guard explicitly
        and render an informative "N/A (single period)" instead of leaking NaN.
        """
        summary = result.position_sizing_summary
        unsized = summary.unsized_performance
        sized = summary.sized_performance
        benefits = summary.sizing_benefits

        unsized_std_finite = np.isfinite(unsized.std)
        sized_std_finite = np.isfinite(sized.std)

        return {
            "unsized_mean": unsized.mean,
            "unsized_std": unsized.std,
            "unsized_std_display": f"{unsized.std:.4f}" if unsized_std_finite else "N/A (single period)",
            "unsized_min": unsized.min,
            "unsized_max": unsized.max,
            "sized_mean": sized.mean,
            "sized_std": sized.std,
            "sized_std_display": f"{sized.std:.4f}" if sized_std_finite else "N/A (single period)",
            "sized_min": sized.min,
            "sized_max": sized.max,
            "mean_benefit": benefits.mean,
            "total_benefit": benefits.total_benefit,
            "is_beneficial": benefits.is_beneficial,
        }

    def _create_period_details(self, result: "PositionSizingResults") -> List[Dict[str, Any]]:
        """Extract per-period details for the table.

        oos_results is stored as raw dicts by the PositionSizingLayer.
        """
        rows = []
        for r in result.oos_results:
            if isinstance(r, dict):
                unsized = r.get("unsized_performance", float("nan"))
                sized = r.get("sized_performance", float("nan"))
                benefit = r.get("sizing_benefit", float("nan"))
                rows.append(
                    {
                        "period": r.get("period", "?"),
                        "accumulated_trades": r.get("accumulated_trades_count", 0),
                        "sizing_applied": r.get("position_sizing_applied", False),
                        "optimal_f": r.get("optimal_f", 1.0),
                        "unsized_performance": unsized if np.isfinite(unsized) else None,
                        "sized_performance": sized if np.isfinite(sized) else None,
                        "sizing_benefit": benefit if np.isfinite(benefit) else None,
                        "sizing_error": r.get("sizing_error"),
                    }
                )
            else:
                # OOSPeriodResult dataclass fallback
                unsized = getattr(r, "unsized_performance", float("nan")) or float("nan")
                sized = getattr(r, "sized_performance", float("nan")) or float("nan")
                benefit = getattr(r, "sizing_benefit", float("nan")) or float("nan")
                rows.append(
                    {
                        "period": r.period,
                        "accumulated_trades": r.accumulated_trades_count or 0,
                        "sizing_applied": r.position_sizing_applied or False,
                        "optimal_f": r.optimal_f or 1.0,
                        "unsized_performance": unsized if np.isfinite(unsized) else None,
                        "sized_performance": sized if np.isfinite(sized) else None,
                        "sizing_benefit": benefit if np.isfinite(benefit) else None,
                        "sizing_error": r.sizing_error,
                    }
                )
        return rows

    def _create_config_summary(self, result: "PositionSizingResults") -> Dict[str, Any]:
        """Summarize the position sizing configuration."""
        cfg = result.position_sizing_config
        return {
            "window_type": result.window_type,
            "min_trades_for_sizing": result.min_trades_for_sizing,
            "n_clusters": cfg.get("n_clusters", "N/A"),
            "max_dd_threshold": cfg.get("max_dd_threshold", "N/A"),
            "use_car": cfg.get("use_car", False),
            "car_confidence": cfg.get("car_confidence", "N/A"),
            "ruin_threshold": cfg.get("ruin_threshold", "N/A"),
            "f_bounds": cfg.get("f_bounds", "N/A"),
        }

    # -------------------------------------------------------------------------
    # Chart builders
    # -------------------------------------------------------------------------

    def _create_optimal_f_evolution_chart(self, result: "PositionSizingResults") -> str:
        """
        Create a line chart showing optimal-f evolution across periods.

        Uses PositionSizingEvolution objects stored in position_sizing_evolution.
        """
        evolution = result.position_sizing_evolution

        if not evolution:
            return '<div class="chart-loading">No optimal-f evolution data available</div>'

        periods = []
        f_values = []

        for entry in evolution:
            if isinstance(entry, dict):
                periods.append(entry.get("period", 0))
                f_values.append(entry.get("optimal_f", 1.0))
            else:
                periods.append(entry.period)
                f_values.append(entry.optimal_f)

        f_series = pd.Series(f_values, index=periods, name="Optimal f")

        fig = ChartFactory.create_line_chart(
            f_series,
            title="Optimal f Evolution Across Walk-Forward Periods",
            y_label="Optimal f Value",
        )

        # Add a reference line at f=1.0 (no sizing)

        fig.add_hline(
            y=1.0,
            line_dash="dash",
            line_color="gray",
            annotation_text="f=1.0 (no sizing)",
            annotation_position="bottom right",
        )
        fig.update_yaxes(range=[0, 1.05])

        return self.serialize_chart(fig)

    def _create_path_risk_section(self, result: "PositionSizingResults") -> Optional[Dict[str, Any]]:
        """Extract path-risk diagnostic data for template rendering.

        Returns None when the diagnostic was not computed (e.g. too few accumulated trades).

        Note: PathRiskDiagnostic.__post_init__ only range-validates path_risk_percentile
        (guaranteed finite), but realized_max_dd, car_95, and the TUW percentile fields
        (tuw_p50/p95/max) have no such guard and can be NaN (e.g. degenerate simulation
        with too few paths) — guard them explicitly so the template never leaks NaN.
        """
        diag = result.path_risk_diagnostic
        if diag is None:
            return None

        realized_max_dd_finite = np.isfinite(diag.realized_max_dd)
        car_95_finite = np.isfinite(diag.car_95)
        tuw_p50_finite = np.isfinite(diag.tuw_p50)
        tuw_p95_finite = np.isfinite(diag.tuw_p95)
        tuw_max_finite = np.isfinite(diag.tuw_max)

        def _ci_bound_pct(bound: Optional[float]) -> Optional[float]:
            """11.17: honest absence — None (and NaN) stay None, never 0.0."""
            if bound is None or not np.isfinite(bound):
                return None
            return round(bound * 100, 2)

        return {
            "path_risk_percentile": diag.path_risk_percentile,
            "path_risk_percentile_pct": round(diag.path_risk_percentile * 100, 1),
            "realized_max_dd": diag.realized_max_dd if realized_max_dd_finite else None,
            "realized_max_dd_pct": round(diag.realized_max_dd * 100, 2) if realized_max_dd_finite else None,
            "car_95": diag.car_95 if car_95_finite else None,
            "car_95_pct": round(diag.car_95 * 100, 2) if car_95_finite else None,
            "car_ci_lower_pct": _ci_bound_pct(diag.car_ci_lower),
            "car_ci_upper_pct": _ci_bound_pct(diag.car_ci_upper),
            "max_dd_ci_lower_pct": _ci_bound_pct(diag.max_dd_ci_lower),
            "max_dd_ci_upper_pct": _ci_bound_pct(diag.max_dd_ci_upper),
            "tuw_p50": diag.tuw_p50 if tuw_p50_finite else None,
            "tuw_p95": diag.tuw_p95 if tuw_p95_finite else None,
            "tuw_max": diag.tuw_max if tuw_max_finite else None,
            "n_simulations": diag.n_simulations,
            # Gauge colour: percentile > 0.8 = risky (red), 0.5-0.8 = caution (orange), < 0.5 = ok (green)
            # path_risk_percentile is always finite (range-validated in __post_init__)
            "gauge_class": (
                "negative"
                if diag.path_risk_percentile > 0.8
                else "neutral"
                if diag.path_risk_percentile > 0.5
                else "positive"
            ),
        }

    def _create_performance_comparison_chart(self, result: "PositionSizingResults") -> str:
        """
        Create a bar chart comparing unsized vs sized OOS performance per period.
        """
        import plotly.graph_objects as go

        period_details = self._create_period_details(result)

        if not period_details:
            return '<div class="chart-loading">No period data available</div>'

        periods = [str(d["period"]) for d in period_details]
        unsized_vals = [
            d["unsized_performance"] if d["unsized_performance"] is not None else 0.0 for d in period_details
        ]
        sized_vals = [d["sized_performance"] if d["sized_performance"] is not None else 0.0 for d in period_details]

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Unsized (f=1)",
                x=periods,
                y=unsized_vals,
                marker_color="#5c85d6",
                hovertemplate="Period %{x}<br>Unsized: %{y:.4f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Sized (Optimal f)",
                x=periods,
                y=sized_vals,
                marker_color="#26a69a",
                hovertemplate="Period %{x}<br>Sized: %{y:.4f}<extra></extra>",
            )
        )

        fig.update_layout(
            title="Unsized vs Sized OOS Performance by Period",
            xaxis_title="Walk-Forward Period",
            yaxis_title="Performance (metric value)",
            barmode="group",
            template="plotly_white",
            width=1200,
            height=450,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )

        return self.serialize_chart(fig)
