"""
Phase 2: In-Sample Permutation Test Report Generator

Generates detailed HTML reports for Phase 2 permutation test results including:
- Null distribution histogram with observed test statistic marker
- P-value and significance verdict
- Confidence interval of the null distribution
- Effect size analysis (Cohen's d)
- Statistical power analysis
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

import numpy as np
import plotly.graph_objects as go

from src.visualization.generators.phase_generators.base_phase_generator import BasePhaseGenerator

if TYPE_CHECKING:
    from src.core.result_types.tester_results import PermutationResults


def _format_decomposition_term(value: float, decomposition_computed: bool) -> str:
    return f"{value:.4f}" if decomposition_computed else "Not computed"


class PermutationReportGenerator(BasePhaseGenerator):
    """
    Generate Phase 2 In-Sample Permutation Test detailed reports.

    Creates comprehensive analysis of permutation testing results including
    null distribution visualization, p-value interpretation, effect size
    analysis, and significance verdict for overfitting detection.
    """

    def __init__(self, template_dir: Optional[str] = None):
        """Initialize permutation report generator."""
        super().__init__(template_dir)
        self.phase_number = 2
        self.phase_name = "In-Sample Permutation Test"

    def generate_phase_report(
        self,
        phase_results: "PermutationResults",
        output_path: Union[str, Path],
        strategy_info: Dict[str, Any],
        title: Optional[str] = None,
        **kwargs,
    ) -> Path:
        """
        Generate Phase 2 permutation test detailed report.

        Parameters
        ----------
        phase_results : PermutationResults
            Results from Phase 2 permutation testing
        output_path : str or Path
            Output file path for HTML report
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
            title = f"{strategy_name} - Phase 2: In-Sample Permutation Test"

        # Build template context using base helper
        context = self.get_phase_template_context(phase_results, strategy_info, title)

        # Add permutation-specific data
        context.update(
            {
                "permutation_summary": self._create_permutation_summary(phase_results),
                "significance_verdict": self._create_significance_verdict(phase_results),
                "null_distribution_chart": self._create_null_distribution_chart(phase_results),
                "effect_size_analysis": phase_results.get_effect_size_analysis(),
                "power_analysis": phase_results.get_statistical_power_analysis(),
                "confidence_interval_display": self._format_confidence_interval(phase_results),
                "fidelity_panel": self._create_fidelity_panel(phase_results),
            }
        )

        return self.generate_report("permutation_report.html", output_path, context)

    def _create_permutation_summary(self, result: "PermutationResults") -> Dict[str, Any]:
        """Build the top-level summary dict for the template.

        test_statistic can be -inf when every permutation iteration was fully
        filtered by the adaptive min-trades gate (see Phase 1 / min_trades_threshold).
        In that case the raw value must never leak as "-inf" text — render an
        explicit "Not measurable" state pointing back to the Phase 1 filter instead.
        """
        stat_finite = bool(np.isfinite(result.test_statistic))
        # The effect-size card is only computable when BOTH the observed test
        # statistic AND the effect size are finite — consistent with the
        # NOT_COMPUTABLE guard in PermutationResults.get_effect_size_analysis().
        # A finite effect_size next to a non-finite test_statistic must still
        # show "N/A", not a misleading "0.0000".
        effect_finite = stat_finite and bool(np.isfinite(result.effect_size))

        if result.observed_metric_name:
            statistic_label = f"Observed {result.observed_metric_name} (from Phase 1 optimization)"
        else:
            statistic_label = "Observed Test Statistic"

        threshold_caption = None
        if result.min_trades_threshold is not None:
            threshold_caption = (
                f"{result.min_trades_threshold}-trade minimum; {result.n_filtered_param_sets} param "
                f"sets filtered across permutation iterations"
            )
            if result.iterations_fully_filtered > 0:
                plural = "s" if result.iterations_fully_filtered != 1 else ""
                threshold_caption += f" ({result.iterations_fully_filtered} iteration{plural} fully filtered)"

        p_value_finite = bool(np.isfinite(result.p_value))
        ci_lower_finite = bool(np.isfinite(result.confidence_interval[0]))
        ci_upper_finite = bool(np.isfinite(result.confidence_interval[1]))

        return {
            "test_statistic": result.test_statistic,
            "test_statistic_finite": stat_finite,
            "test_statistic_display": (
                f"{result.test_statistic:.4f}" if stat_finite else f"Not measurable ({result.test_statistic})"
            ),
            "statistic_label": statistic_label,
            "observed_metric_name": result.observed_metric_name,
            "p_value": result.p_value,
            "p_value_finite": p_value_finite,
            "p_value_display": f"{result.p_value:.4f}" if p_value_finite else "N/A",
            "is_significant": result.is_significant,
            "n_samples": result.n_samples,
            "method": result.method,
            "method_display": result.method.replace("_", " ").title(),
            "effect_size": result.effect_size,
            "effect_size_finite": effect_finite,
            "effect_size_display": f"{result.effect_size:.4f}" if effect_finite else "N/A",
            "ci_lower": result.confidence_interval[0],
            "ci_upper": result.confidence_interval[1],
            "ci_lower_display": f"{result.confidence_interval[0]:.4f}" if ci_lower_finite else "N/A",
            "ci_upper_display": f"{result.confidence_interval[1]:.4f}" if ci_upper_finite else "N/A",
            "min_trades_threshold": result.min_trades_threshold,
            "n_filtered_param_sets": result.n_filtered_param_sets,
            "iterations_fully_filtered": result.iterations_fully_filtered,
            "threshold_caption": threshold_caption,
        }

    def _create_fidelity_panel(self, result: "PermutationResults") -> Dict[str, Any]:
        """P9 replicate-fidelity evidence (VT1/VT2/VT3/VT6/RS5/VT8), consumed verbatim.

        `result` may be a legacy (pre-P9) `PermutationResults` with none of these
        fields — `getattr` with an explicit default degrades gracefully instead of
        raising, matching the convention already used for `alpha`/`recommendation`
        elsewhere in this generator. Every value here comes straight off the typed
        result; nothing is recomputed.
        """
        series_kind = getattr(result, "series_kind", None)
        search_budget = getattr(result, "search_budget", None)
        n_valid = result.n_samples
        n_attempted = getattr(result, "n_permutations_attempted", None)

        trend = getattr(result, "trend", float("nan"))
        training_bias = getattr(result, "training_bias", float("nan"))
        skill = getattr(result, "skill", float("nan"))
        decomposition_computed = all(np.isfinite(v) for v in (trend, training_bias, skill))

        return {
            "series_kind": series_kind.value if series_kind is not None else None,
            "series_label": getattr(result, "series_label", None),
            "search_procedure": getattr(result, "search_procedure", ""),
            "search_budget": search_budget,
            "search_budget_display": str(search_budget) if search_budget is not None else "Unknown",
            "compound_null_declaration": getattr(result, "compound_null_declaration", ""),
            "min_trades_filter_applied": getattr(result, "min_trades_filter_applied", False),
            "n_valid": n_valid,
            "n_attempted": n_attempted if n_attempted is not None else n_valid,
            "n_failed": (n_attempted - n_valid) if n_attempted is not None else 0,
            "decomposition_computed": decomposition_computed,
            "trend_fmt": _format_decomposition_term(trend, decomposition_computed),
            "training_bias_fmt": _format_decomposition_term(training_bias, decomposition_computed),
            "skill_fmt": _format_decomposition_term(skill, decomposition_computed),
            "decomposition_definition": getattr(result, "decomposition_definition", ""),
            "decomposition_metric_is_return_scale": getattr(result, "decomposition_metric_is_return_scale", False),
        }

    def _create_significance_verdict(self, result: "PermutationResults") -> Dict[str, Any]:
        """Create human-readable significance verdict section.

        Branches on `result.recommendation == "NOT_VALIDATABLE"` first (guarded via
        getattr for legacy pickles predating that field). A degenerate permutation
        null distribution (most/all iterations filtered by the min-trades gate)
        means the p-value is not interpretable — this must render as a neutral
        "not validatable" state, never a red FAIL or green PASS.
        """
        alpha = getattr(result, "alpha", 0.05)
        recommendation = getattr(result, "recommendation", None)

        stat_finite = np.isfinite(result.test_statistic)
        stat_display = f"{result.test_statistic:.4f}" if stat_finite else f"not measurable ({result.test_statistic})"

        if recommendation == "NOT_VALIDATABLE":
            verdict = "NOT_VALIDATABLE"
            verdict_label = "Not Validatable"
            verdict_class = "neutral"
            interpretation = (
                "Not validatable — the permutation null distribution is degenerate "
                "(most iterations were filtered or failed). The p-value is not interpretable."
            )
        elif result.is_significant:
            verdict = "PASS"
            verdict_label = "Likely Genuine Strategy"
            verdict_class = "positive"
            p_value_display = f"{result.p_value:.4f}" if np.isfinite(result.p_value) else "N/A"
            interpretation = (
                f"The strategy's in-sample performance (test statistic = "
                f"{stat_display}) is statistically significant "
                f"(p = {p_value_display} < {alpha:.2f}). "
                f"This is NOT consistent with random overfitting — the strategy "
                f"appears to have found genuine patterns in the data."
            )
        else:
            verdict = "FAIL"
            verdict_label = "Possible Overfitting"
            verdict_class = "negative"
            p_value_display = f"{result.p_value:.4f}" if np.isfinite(result.p_value) else "N/A"
            interpretation = (
                f"The strategy's in-sample performance (test statistic = "
                f"{stat_display}) is NOT statistically significant "
                f"(p = {p_value_display} >= {alpha:.2f}). "
                f"This is consistent with random overfitting — the performance "
                f"could be explained by curve-fitting on permuted data."
            )

        return {
            "verdict": verdict,
            "verdict_label": verdict_label,
            "verdict_class": verdict_class,
            "interpretation": interpretation,
            "alpha": alpha,
        }

    def _create_null_distribution_chart(self, result: "PermutationResults") -> str:
        """
        Create null distribution histogram with observed statistic marker.

        Uses PermutationResults.get_pvalue_distribution() — if the actual
        permuted statistics are stored they are used; otherwise the method
        returns a synthetic distribution for visualization.
        """
        null_distribution = result.get_pvalue_distribution()
        observed = result.test_statistic

        fig = go.Figure()

        # Null distribution histogram
        fig.add_trace(
            go.Histogram(
                x=null_distribution,
                nbinsx=40,
                name="Null Distribution",
                marker_color="rgba(100, 149, 237, 0.7)",
                opacity=0.8,
            )
        )

        # Vertical line for null mean
        null_mean = float(np.mean(null_distribution))
        fig.add_vline(
            x=null_mean,
            line_dash="dash",
            line_color="steelblue",
            annotation_text=f"Null Mean: {null_mean:.3f}",
            annotation_position="top left",
        )

        # Vertical line for the observed test statistic.
        # When the observed statistic is non-finite (-inf from a fully-filtered
        # permutation baseline, see Phase 1 min-trades gate), it cannot be placed
        # on the chart — annotate that fact instead of leaking "-inf" into the
        # serialized chart JSON/text.
        if np.isfinite(observed):
            recommendation = getattr(result, "recommendation", None)
            if recommendation == "NOT_VALIDATABLE":
                # A degenerate permutation null can still have a finite observed
                # statistic — is_significant is forced False in that case, which
                # would otherwise paint this red (FAIL) instead of the neutral
                # "not validatable" banner color used elsewhere in this report.
                line_color = "#ffc107"  # amber — matches the NOT_VALIDATABLE banner
            elif result.is_significant:
                line_color = "#28a745"
            else:
                line_color = "#dc3545"
            fig.add_vline(
                x=observed,
                line_dash="solid",
                line_color=line_color,
                line_width=2,
                annotation_text=f"Observed: {observed:.3f}",
                annotation_position="top right",
            )
        else:
            fig.add_annotation(
                text="Observed statistic not measurable — see Phase 1 min-trades filter",
                xref="paper",
                yref="paper",
                x=0.98,
                y=0.98,
                showarrow=False,
                font=dict(size=12, color="#dc3545"),
                align="right",
            )

        # 95% CI boundaries of the null distribution
        ci_lower = float(np.percentile(null_distribution, 2.5))
        ci_upper = float(np.percentile(null_distribution, 97.5))
        fig.add_vrect(
            x0=ci_lower,
            x1=ci_upper,
            fillcolor="rgba(100, 149, 237, 0.1)",
            line_width=0,
            annotation_text="95% CI",
            annotation_position="top left",
        )

        fig.update_layout(
            title="Permutation Null Distribution vs Observed Test Statistic",
            xaxis_title="Optimization Metric Value (Permuted Data)",
            yaxis_title="Frequency",
            width=1200,
            height=450,
            template="plotly_white",
            showlegend=True,
        )

        return self.serialize_chart(fig)

    def _format_confidence_interval(self, result: "PermutationResults") -> Dict[str, str]:
        """Format confidence interval for template display.

        Guards against a non-finite null-distribution CI (e.g. a degenerate
        permutation run, NOT_VALIDATABLE) — renders "N/A" instead of leaking "nan".
        """
        ci_lower, ci_upper = result.confidence_interval
        both_finite = np.isfinite(ci_lower) and np.isfinite(ci_upper)

        if not both_finite:
            return {
                "lower": "N/A",
                "upper": "N/A",
                "range": "N/A",
                "width": "N/A",
            }

        return {
            "lower": f"{ci_lower:.4f}",
            "upper": f"{ci_upper:.4f}",
            "range": f"[{ci_lower:.4f}, {ci_upper:.4f}]",
            "width": f"{ci_upper - ci_lower:.4f}",
        }
