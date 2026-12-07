"""
Phase 4: Walk-Forward Permutation Report Generator

Renders the SINGLE pooled out-of-sample verdict Layer 4 produces (P4b):

- the pooled statistic, its p-value, the attainable floor `p_min`, and the
  verdict derived from them;
- the pooled null distribution with the observed statistic placed in it;
- what the null actually says (the compound-null declaration) and what a
  rejection licenses (the narrow-null scope);
- a per-window DESCRIPTIVE panel — each window's observed value, its null's
  mean and spread, and its contribution to the pooled statistic.

There are no per-window p-values, no significance rate, and no
Benjamini-Hochberg column: Layer 4 runs ONE test, so the report shows one
verdict rather than a table of them.
"""

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import plotly.graph_objects as go

from src.visualization.core.chart_factory import ChartFactory
from src.visualization.generators.phase_generators.base_phase_generator import BasePhaseGenerator

if TYPE_CHECKING:
    from src.core.result_types.tester_results import WalkForwardPermutationResults


def _get_period_field(period_obj: Any, field: str, default: Any = None) -> Any:
    """Retrieve a field from either a dataclass instance or a dict."""
    if isinstance(period_obj, dict):
        return period_obj.get(field, default)
    return getattr(period_obj, field, default)


REFUSED_LABEL = "Refused (kept out of the pooled stream)"
"""How a window the pre-flight ladder refused is named everywhere in the report.

A refused window is not a window that failed a test — it is a window no legal
null exists for, so it was never in the pooled stream at all. It gets its own
category rather than being dropped from the charts."""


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
        if value is None or not math.isfinite(value):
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

        verdict = wf_permutation_results.pooled_verdict
        interpretation = wf_permutation_results.interpretation
        permutation_results = wf_permutation_results.permutation_results
        pooled = wf_permutation_results.pooled_analysis

        period_table = self._build_period_table(permutation_results)

        interpretation_summary = {
            "recommendation": interpretation.recommendation,
            "interpretation": interpretation.interpretation,
            "robustness_score": interpretation.robustness_score,
            "statistical_confidence": interpretation.statistical_confidence,
            "confidence_level": interpretation.confidence_level,
        }

        context.update(
            {
                "verdict_summary": self._build_verdict_summary(verdict),
                "interpretation_summary": interpretation_summary,
                "period_table": period_table,
                "n_refused_periods": sum(1 for row in period_table if row["is_refused"]),
                "pooled_null_chart": self._create_pooled_null_chart(verdict, pooled),
                "window_contribution_chart": self._create_window_contribution_chart(period_table),
            }
        )

        return self.generate_report("wf_permutation_report.html", output_path, context)

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_verdict_summary(verdict) -> Dict[str, Any]:
        """Flatten the pooled verdict for the template.

        A NOT_VALIDATABLE verdict has no p-value, and the template must be able
        to say so rather than print a placeholder number: `p_value_fmt` renders
        "N/A" and `refusal_reason` carries why. A run where nothing reached the
        pool has no observed statistic either, and `is_refused` is what the
        template branches on to say so instead of laying out an empty test.

        `available` is False only on the legacy `tester.py` path, which produces
        no pooled verdict at all. The template renders an explicit page for it;
        every key below is absent there, so it must not read any of them.
        """
        if verdict is None:
            return {"available": False}
        granularity = verdict.granularity
        return {
            "available": True,
            "verdict": verdict.verdict.value,
            "is_refused": verdict.refusal_reason is not None,
            "statistic_name": verdict.statistic_name,
            "observed_statistic": verdict.observed_statistic,
            "observed_statistic_fmt": _fmt4(verdict.observed_statistic),
            "p_value": verdict.p_value,
            "p_value_fmt": _fmt4(verdict.p_value),
            "p_min": verdict.p_min,
            "p_min_fmt": _fmt4(verdict.p_min),
            "alpha": verdict.alpha,
            "n_valid_replicates": verdict.n_valid_replicates,
            "n_attempted_replicates": verdict.n_attempted_replicates,
            "n_windows_pooled": verdict.n_windows_pooled,
            "n_windows_refused": verdict.n_windows_refused,
            "n_windows_unscorable": verdict.n_windows_unscorable,
            "pooled_bars": verdict.pooled_bars,
            "series_kind": verdict.series_kind.value,
            "refusal_reason": (verdict.refusal_reason.value.replace("_", " ") if verdict.refusal_reason else None),
            "composite_null_declaration": verdict.composite_null_declaration,
            "null_scope": verdict.null_scope,
            # DESCRIPTIVE companions (4b.2). Reported for scale; the verdict is
            # a function of the p-value and alpha alone.
            "descriptive_sharpe_fmt": _fmt4(verdict.descriptive_sharpe),
            "descriptive_profit_factor_fmt": _fmt4(verdict.descriptive_profit_factor),
            "granularity_distinct": granularity.distinct_count,
            "granularity_resolves_alpha": granularity.resolves_alpha,
            "autocorr_tiers": [d.tier.value for d in verdict.autocorr_decisions],
        }

    @staticmethod
    def _autocorr_tier_class(tier_value: str) -> str:
        """VT5: an escalation must be visually distinguishable from the clean
        case, not just a different word inside an otherwise identical table
        cell — a reader scanning the table must be able to SEE it, not read
        every row to find it."""
        return {
            "proceed": "tier-proceed",
            "escalate_block": "tier-escalate",
            "not_validatable": "tier-refused",
        }.get(tier_value, "tier-unknown")

    def _build_period_table(self, permutation_results: List[Any]) -> List[Dict[str, Any]]:
        """Per-window DESCRIPTIVE rows.

        No p-value column and no significance column: the windows are not
        tested individually any more, and a column of numbers that look like
        test output would invite exactly the per-window reading P4b removed.
        The contribution column is what a window actually does to the verdict.
        """
        rows = []
        for i, period in enumerate(permutation_results):
            refusal = _get_period_field(period, "refusal_reason", None)
            effect = _get_period_field(period, "effect_size", 0.0)
            oos_perf = _get_period_field(period, "original_oos_performance", 0.0)
            permuted_mean = _get_period_field(period, "permuted_mean", 0.0)
            permuted_std = _get_period_field(period, "permuted_std", 0.0)
            contribution = _get_period_field(period, "observed_total_return", 0.0)
            n_perms = _get_period_field(period, "n_permutations", 0)
            n_valid = _get_period_field(period, "n_valid_permutations", 0)
            failed = _get_period_field(period, "failed_permutations", 0)
            period_num = _get_period_field(period, "period", i + 1)
            autocorr_tier = _get_period_field(period, "autocorr_tier", "unknown")

            rows.append(
                {
                    "period": period_num,
                    "is_refused": refusal is not None,
                    "refusal_reason": _refusal_label(period),
                    "autocorr_tier": autocorr_tier,
                    "autocorr_tier_class": self._autocorr_tier_class(autocorr_tier),
                    "effect_size": effect,
                    "effect_size_fmt": _fmt4(effect),
                    "original_oos_performance": oos_perf,
                    "oos_perf_fmt": _fmt4(oos_perf),
                    "permuted_mean": permuted_mean,
                    "permuted_mean_fmt": _fmt4(permuted_mean),
                    "permuted_std_fmt": _fmt4(permuted_std),
                    "contribution": contribution,
                    "contribution_fmt": _fmt4(contribution),
                    "n_permutations": n_perms,
                    "n_valid_permutations": n_valid,
                    "failed_permutations": failed,
                }
            )
        return rows

    # ------------------------------------------------------------------
    # Charts
    # ------------------------------------------------------------------

    def _create_pooled_null_chart(self, verdict, pooled) -> str:
        """The pooled null distribution with the observed statistic in it.

        This is the whole test in one picture: where `T_pool_obs` falls among
        the `T_pool*_b`. Failed replicates are non-finite and are dropped from
        the histogram rather than binned at zero, which would pull the null
        toward the middle and flatter the observation.
        """
        null_values = [
            float(v)
            for v in (getattr(pooled, "null_statistics", None) or [])
            if v is not None and math.isfinite(float(v))
        ]
        if verdict is None or not null_values:
            return self._create_empty_chart("No pooled null distribution available")
        if verdict.observed_statistic is None:
            # No window reached the pool, so there is no observed statistic to
            # place in the null — and a line drawn at an invented 0.0 would be
            # read as the measurement the run never made.
            return self._create_empty_chart("No pooled stream: the observed statistic was never computed")

        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=null_values,
                name=f"Pooled null ({len(null_values)} valid replicates)",
                marker_color="#5C8AC6",
                opacity=0.75,
                nbinsx=min(50, max(10, len(null_values) // 10)),
            )
        )
        fig.add_vline(
            x=verdict.observed_statistic,
            line_dash="dash",
            line_color="#E87040",
            annotation_text=f"observed = {_fmt4(verdict.observed_statistic)}",
            annotation_position="top",
        )
        p_label = _fmt4(verdict.p_value) if verdict.p_value is not None else "not reported"
        fig.update_layout(
            title=(
                f"Pooled OOS null distribution ({verdict.statistic_name}, "
                f"{verdict.n_windows_pooled} window(s), {verdict.pooled_bars} bars) — "
                f"p_pool = {p_label}"
            ),
            xaxis_title=f"Pooled {verdict.statistic_name} (log return, additive across windows)",
            yaxis_title="Replicates",
            template="plotly_white",
            width=ChartFactory.DEFAULT_CONFIG["width"],
            height=450,
            showlegend=True,
        )
        return self.serialize_chart(fig)

    def _create_window_contribution_chart(self, period_table: List[Dict[str, Any]]) -> str:
        """Each window's observed contribution to the pooled statistic.

        Descriptive: it shows where the pooled total came from, and which
        windows were kept out of it. It is NOT a per-window verdict — there are
        no p-values on this axis.
        """
        if not period_table:
            return self._create_empty_chart("No window data available")

        pooled_rows = [row for row in period_table if not row["is_refused"]]
        refused_rows = [row for row in period_table if row["is_refused"]]

        fig = go.Figure()
        if pooled_rows:
            fig.add_trace(
                go.Bar(
                    name="Contribution to the pooled total",
                    x=[f"Period {row['period']}" for row in pooled_rows],
                    y=[row["contribution"] for row in pooled_rows],
                    marker_color=["#2ca02c" if row["contribution"] >= 0 else "#d62728" for row in pooled_rows],
                    opacity=0.85,
                )
            )
        if refused_rows:
            # Height 0 with a hover reason: the window contributed nothing, and
            # a bar of some invented height would say otherwise.
            fig.add_trace(
                go.Bar(
                    name=REFUSED_LABEL,
                    x=[f"Period {row['period']}" for row in refused_rows],
                    y=[0.0] * len(refused_rows),
                    marker_color="#B0B6BE",
                    opacity=0.35,
                    hovertext=[row["refusal_reason"] or "no legal null" for row in refused_rows],
                    hovertemplate="%{x}<br>refused: %{hovertext}<extra></extra>",
                )
            )
        fig.add_hline(y=0.0, line_color="#6B7280", line_width=1)
        fig.update_layout(
            title="Per-window contribution to the pooled OOS total (descriptive — no per-window verdict)",
            xaxis_title="Walk-Forward Period",
            yaxis_title="Observed total log return",
            template="plotly_white",
            width=ChartFactory.DEFAULT_CONFIG["width"],
            height=450,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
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
