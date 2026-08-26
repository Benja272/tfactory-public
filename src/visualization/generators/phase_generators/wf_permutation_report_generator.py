"""
Phase 4: Walk-Forward Permutation Report Generator

Generates detailed HTML reports for Phase 4 walk-forward permutation test results
including:
- Per-period raw vs. corrected (FDR/Benjamini-Hochberg) p-values
- Significance rate and aggregate verdict (is_robust)
- P-value distribution chart per period
- Aggregate p-value comparison bar chart
- Interpretation recommendation and robustness score
"""

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import plotly.graph_objects as go

from src.visualization.core.chart_factory import ChartFactory

from .base_phase_generator import BasePhaseGenerator

if TYPE_CHECKING:
    from src.core.result_types.tester_results import WalkForwardPermutationResults


_NOT_CARRIED = object()
"""Sentinel: the period record does not carry the field at all, which is
different from carrying it as None."""


def _get_period_field(period_obj: Any, field: str, default: Any = None) -> Any:
    """Retrieve a field from either a dataclass instance or a dict."""
    if isinstance(period_obj, dict):
        return period_obj.get(field, default)
    return getattr(period_obj, field, default)


REFUSED_LABEL = "Refused (not validatable)"
"""How a window that carries no p-value is named everywhere in the report.

A refused window and a non-significant one are different states — the first
was never tested — so it gets its own category rather than being dropped from
the charts or given a placeholder p-value."""


def _refusal_label(period_obj: Any) -> Optional[str]:
    """Human-readable refusal reason, when the producer recorded one."""
    reason = _get_period_field(period_obj, "refusal_reason", None)
    if reason is None:
        return None
    value = getattr(reason, "value", reason)
    return str(value).replace("_", " ")


def _fmt4(value: Any) -> str:
    """Format a value to 4 decimals, guarding non-finite values (NaN, +/-inf).

    Bare f"{val:.4f}" happily formats -inf as the literal string "-inf" with
    no explanation — guard renders "N/A" instead of leaking that into the report.
    """
    try:
        if not math.isfinite(value):
            return "N/A"
    except TypeError:
        return "N/A"
    return f"{value:.4f}"


class WFPermutationReportGenerator(BasePhaseGenerator):
    """
    Generate Phase 4 Walk-Forward Permutation detailed reports.

    Handles both typed PermutationPeriodResult dataclasses and raw dicts
    (the layer currently stores dicts; the type annotation says dataclasses).
    """

    def __init__(self, template_dir: Optional[str] = None):
        super().__init__(template_dir)
        self.phase_number = 4
        self.phase_name = "Walk-Forward Permutation Test"

    def generate_phase_report(
        self,
        wf_permutation_results: "WalkForwardPermutationResults",
        output_path: Union[str, Path],
        strategy_info: Dict[str, Any],
        title: Optional[str] = None,
        **kwargs,
    ) -> Path:
        """
        Generate Phase 4 walk-forward permutation detailed report.

        Parameters
        ----------
        wf_permutation_results : WalkForwardPermutationResults
            Results from Phase 4 walk-forward permutation testing
        output_path : str or Path
            Output file path for the HTML report
        strategy_info : Dict[str, Any]
            Information about the strategy being validated
        title : str, optional
            Custom report title
        **kwargs
            Additional parameters

        Returns
        -------
        Path
            Path to generated HTML report
        """
        if title is None:
            strategy_name = strategy_info.get("name", "Strategy")
            title = f"{strategy_name} - Phase 4: Walk-Forward Permutation Test"

        context = self.get_phase_template_context(wf_permutation_results, strategy_info, title)

        aggregate = wf_permutation_results.aggregate_analysis
        interpretation = wf_permutation_results.interpretation
        permutation_results = wf_permutation_results.permutation_results

        # Build per-period table with raw + corrected p-values
        period_table = self._build_period_table(permutation_results, aggregate.corrected_p_values)

        # Summary stats dict for template
        aggregate_summary = {
            "total_periods_tested": aggregate.total_periods_tested,
            "significant_periods": aggregate.significant_periods,
            "significance_rate": aggregate.significance_rate,
            "significance_rate_pct": f"{aggregate.significance_rate * 100:.2f}",
            "mean_p_value": aggregate.mean_p_value,
            "alpha_level": aggregate.alpha_level,
            "n_permutations_per_period": aggregate.n_permutations_per_period,
            "recommendation": aggregate.recommendation,
            "is_robust": aggregate.is_robust,
        }

        interpretation_summary = {
            "recommendation": interpretation.recommendation,
            "interpretation": interpretation.interpretation,
            "robustness_score": interpretation.robustness_score,
            "statistical_confidence": interpretation.statistical_confidence,
            "confidence_level": interpretation.confidence_level,
        }

        # Pooled aggregation runs NO multiplicity correction, so no window carries
        # a corrected value. The legend must not promise Benjamini-Hochberg over a
        # column of raw p-values.
        correction_applied = any(row["corrected_p_value"] is not None for row in period_table)

        context.update(
            {
                "aggregate_summary": aggregate_summary,
                "interpretation_summary": interpretation_summary,
                "period_table": period_table,
                "correction_applied": correction_applied,
                "n_refused_periods": sum(1 for row in period_table if row["is_refused"]),
                "p_value_chart": self._create_p_value_bar_chart(
                    period_table, aggregate.alpha_level, correction_applied
                ),
                "robustness_chart": self._create_robustness_gauge(aggregate.significance_rate),
                "distribution_chart": self._create_p_value_distribution_chart(
                    permutation_results, aggregate.corrected_p_values, aggregate.alpha_level
                ),
            }
        )

        return self.generate_report("wf_permutation_report.html", output_path, context)

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------

    def _build_period_table(
        self,
        permutation_results: List[Any],
        corrected_p_values: List[float],
    ) -> List[Dict[str, Any]]:
        """Build a list of per-period dicts for template rendering.

        `corrected_p_values` is the aggregate's list over the windows that
        produced a p-value, so it is SHORTER than `permutation_results` as soon
        as one window is refused, and indexing it positionally shows a window
        its neighbour's corrected value. A record that carries its own
        `corrected_p_value` is therefore authoritative; the positional list is
        only the fallback for a producer that does not yet attach one.
        """
        rows = []
        for i, period in enumerate(permutation_results):
            raw_p = _get_period_field(period, "p_value", 1.0)
            carried = _get_period_field(period, "corrected_p_value", _NOT_CARRIED)
            if carried is _NOT_CARRIED:
                corrected_p = corrected_p_values[i] if i < len(corrected_p_values) else raw_p
            else:
                corrected_p = carried
            # A refused window (autocorrelation pre-flight, replicate attrition,
            # degenerate null) carries NO p-value. That is a different state from
            # "tested and not significant", so it travels as its own flag instead
            # of being coerced into a number the charts would then plot.
            is_refused = raw_p is None
            significant = _get_period_field(period, "is_significant", False)
            effect = _get_period_field(period, "effect_size", 0.0)
            oos_perf = _get_period_field(period, "original_oos_performance", 0.0)
            permuted_mean = _get_period_field(period, "permuted_mean", 0.0)
            n_perms = _get_period_field(period, "n_permutations", 0)
            failed = _get_period_field(period, "failed_permutations", 0)
            period_num = _get_period_field(period, "period", i + 1)

            rows.append(
                {
                    "period": period_num,
                    "raw_p_value": raw_p,
                    "raw_p_value_fmt": _fmt4(raw_p),
                    "corrected_p_value": corrected_p,
                    "corrected_p_value_fmt": _fmt4(corrected_p),
                    "is_refused": is_refused,
                    "refusal_reason": _refusal_label(period),
                    "is_significant": significant,
                    "effect_size": effect,
                    "effect_size_fmt": _fmt4(effect),
                    "original_oos_performance": oos_perf,
                    "oos_perf_fmt": _fmt4(oos_perf),
                    "permuted_mean": permuted_mean,
                    "permuted_mean_fmt": _fmt4(permuted_mean),
                    "n_permutations": n_perms,
                    "failed_permutations": failed,
                }
            )
        return rows

    # ------------------------------------------------------------------
    # Charts
    # ------------------------------------------------------------------

    def _create_p_value_bar_chart(
        self, period_table: List[Dict[str, Any]], alpha: float, correction_applied: bool = True
    ) -> str:
        """Create grouped bar chart: raw p-values vs corrected p-values per period.

        A refused window has no p-value at all. Its bars are left empty (Plotly
        renders `None` as an absent bar, not as zero) and it gets its own
        full-height band instead, so the slot reads as "this window was never
        tested" rather than disappearing from the axis.

        `correction_applied` is False in pooled mode, where no multiplicity
        correction runs. The corrected series is empty there, and naming it
        after Benjamini-Hochberg would promise a procedure nothing was put
        through.
        """
        if not period_table:
            return self._create_empty_chart("No period data available")

        periods = [f"Period {row['period']}" for row in period_table]
        raw_p = [None if row["is_refused"] else row["raw_p_value"] for row in period_table]
        corrected_p = [None if row["is_refused"] else row["corrected_p_value"] for row in period_table]
        refused = [row for row in period_table if row["is_refused"]]

        # `max()` over a list mixing None and float raises. The axis range is a
        # property of the values that EXIST, so only finite entries feed it.
        plotted = [value for value in raw_p + corrected_p if value is not None and math.isfinite(value)]
        y_top = min(1.05, max(plotted) * 1.2) if plotted else 1.05

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Raw p-value",
                x=periods,
                y=raw_p,
                marker_color="#5C8AC6",
                opacity=0.85,
            )
        )
        if correction_applied:
            fig.add_trace(
                go.Bar(
                    name="Corrected p-value (BH-FDR)",
                    x=periods,
                    y=corrected_p,
                    marker_color="#E87040",
                    opacity=0.85,
                )
            )
        if refused:
            fig.add_trace(
                go.Bar(
                    name=REFUSED_LABEL,
                    x=[f"Period {row['period']}" for row in refused],
                    y=[y_top] * len(refused),
                    marker_color="#B0B6BE",
                    opacity=0.35,
                    hovertext=[row["refusal_reason"] or "no p-value reported" for row in refused],
                    hovertemplate="%{x}<br>refused: %{hovertext}<extra></extra>",
                )
            )
        # Alpha threshold line
        fig.add_hline(
            y=alpha,
            line_dash="dash",
            line_color="red",
            annotation_text=f"α = {alpha}",
            annotation_position="right",
        )

        fig.update_layout(
            title=(
                "Per-Period p-Values: Raw vs. FDR-Corrected (Benjamini-Hochberg)"
                if correction_applied
                else "Per-Period Raw p-Values (no multiplicity correction applied)"
            ),
            xaxis_title="Walk-Forward Period",
            yaxis_title="p-value",
            yaxis=dict(range=[0, y_top]),
            barmode="group",
            template="plotly_white",
            width=ChartFactory.DEFAULT_CONFIG["width"],
            height=500,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )

        return self.serialize_chart(fig)

    def _create_robustness_gauge(self, significance_rate: float) -> str:
        """Create a gauge/indicator chart showing significance rate."""
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=significance_rate * 100,
                number={"suffix": "%", "font": {"size": 36}},
                title={"text": "Significance Rate<br><span style='font-size:0.8em'>% of periods passing permutation test</span>"},
                delta={"reference": 50, "increasing": {"color": "#2ca02c"}, "decreasing": {"color": "#d62728"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "#2196F3"},
                    "steps": [
                        {"range": [0, 50], "color": "#FFCDD2"},
                        {"range": [50, 75], "color": "#FFF9C4"},
                        {"range": [75, 100], "color": "#C8E6C9"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": 50,
                    },
                },
            )
        )
        fig.update_layout(
            template="plotly_white",
            width=500,
            height=350,
        )
        return self.serialize_chart(fig)

    def _create_p_value_distribution_chart(
        self,
        permutation_results: List[Any],
        corrected_p_values: List[float],
        alpha: float,
    ) -> str:
        """Create scatter plot: effect size vs raw p-value per period, colored by significance.

        A refused window has no p-value, so it has no y coordinate to plot —
        inventing one would put a number in the reader's eye that the layer
        deliberately refused to report. It is named in an annotation instead.
        """
        if not permutation_results:
            return self._create_empty_chart("No permutation data available")

        periods_sig = []
        periods_nonsig = []
        periods_refused = []
        p_sig = []
        p_nonsig = []
        eff_sig = []
        eff_nonsig = []

        for i, period in enumerate(permutation_results):
            raw_p = _get_period_field(period, "p_value", 1.0)
            effect = _get_period_field(period, "effect_size", 0.0)
            period_num = _get_period_field(period, "period", i + 1)
            if raw_p is None:
                periods_refused.append(f"P{period_num}")
                continue
            # `p <= alpha` is the rejection rule the layer itself ships: the
            # attained level of a `(b+1)/(B+1)` p-value is only exact when the
            # lattice point sitting ON alpha rejects.
            significant = raw_p <= alpha

            if significant:
                periods_sig.append(f"P{period_num}")
                p_sig.append(raw_p)
                eff_sig.append(effect)
            else:
                periods_nonsig.append(f"P{period_num}")
                p_nonsig.append(raw_p)
                eff_nonsig.append(effect)

        fig = go.Figure()

        if eff_sig:
            fig.add_trace(
                go.Scatter(
                    x=eff_sig,
                    y=p_sig,
                    mode="markers+text",
                    name="Significant",
                    text=periods_sig,
                    textposition="top center",
                    marker=dict(color="#2ca02c", size=14, symbol="circle"),
                )
            )
        if eff_nonsig:
            fig.add_trace(
                go.Scatter(
                    x=eff_nonsig,
                    y=p_nonsig,
                    mode="markers+text",
                    name="Not Significant",
                    text=periods_nonsig,
                    textposition="top center",
                    marker=dict(color="#d62728", size=14, symbol="x"),
                )
            )

        fig.add_hline(
            y=alpha,
            line_dash="dash",
            line_color="red",
            annotation_text=f"α = {alpha}",
        )
        if periods_refused:
            fig.add_annotation(
                text=f"{REFUSED_LABEL}, no p-value to plot: {', '.join(periods_refused)}",
                xref="paper",
                yref="paper",
                x=0.5,
                y=-0.22,
                showarrow=False,
                font=dict(size=12, color="#6B7280"),
            )
        fig.update_layout(
            title="Effect Size vs. p-Value per Period",
            xaxis_title="Effect Size (Cohen's d)",
            yaxis_title="Raw p-value",
            template="plotly_white",
            width=ChartFactory.DEFAULT_CONFIG["width"],
            height=450,
        )
        return self.serialize_chart(fig)

    def _create_empty_chart(self, message: str) -> str:
        """Return a minimal serialized figure with a 'no data' annotation."""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=16, color="#999"),
        )
        fig.update_layout(template="plotly_white", width=800, height=300)
        return self.serialize_chart(fig)
