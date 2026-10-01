"""
Portfolio panel validation report generator (VT11-VT13).

Renders ONE report from the three typed panel results the pipeline already
produces: Layer 3's descriptive consistency panel (`PortfolioConsistencyPanelResult`),
Layer 4's single pooled verdict (`PortfolioPooledResult`), and Layer 5's cohort
risk diagnostic (`PortfolioPositionSizingResult`, optional -- a run may stop
after Layer 4).

P11 (binding): this generator consumes typed fields only and derives no
statistic. `PortfolioConsistencyPanelResult.effective_asset_count`/`top3_share`
are computed in `walk_forward_layer.py`, not here.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.core.position_sizing import MAX_DD_QUANTILE_LEVEL
from src.core.validation.layers.position_sizing_layer import PANEL_CI_LEVEL, PortfolioPositionSizingResult
from src.core.validation.layers.walk_forward_layer import PortfolioConsistencyPanelResult
from src.core.validation.layers.wf_permutation_layer import PortfolioPooledResult, PortfolioPooledVerdict
from src.core.validation.results.wf_permutation_results import PooledVerdict
from src.visualization.generators.base_generator import BaseGenerator

SURVIVORSHIP_CAVEAT = (
    "Survivorship caveat (R2, mandatory on every portfolio report regardless of verdict): this "
    "universe reflects TODAY's tickers, not necessarily the tickers that existed as of the declared "
    "as-of date. Any asset delisted, merged, or otherwise dropped between the as-of date and today is "
    "silently absent from this universe. The resulting bias is upward and is NOT fixable from this "
    "report -- it is a data-layer limitation, recorded here rather than corrected."
)

COMPOSITE_NULL_CAVEAT = (
    "Composite-null caveat, generalized to the panel: a rejection here means there is edge OR the "
    "bars are not exchangeable within the window, across the declared universe -- it is not proof of "
    "one explanation over the other."
)

COST_SENSITIVITY_NOTE = (
    "Transaction-cost sensitivity: Bajgrowicz & Scaillet (2012) found that realistic trading costs "
    "erased the in-sample outperformance of 7,846 technical rules once applied. The verdict below is "
    "computed gross of transaction costs; it is not by itself evidence that the edge survives them, "
    "and a separate cost-sensitivity check is required before any deployment decision."
)

SCHEME_EXPLANATIONS = {
    "TIME_ALIGNED_JOINT": (
        "TIME_ALIGNED_JOINT (default for every aggregate statistic): one shared time-permutation "
        "index is drawn per replicate and applied identically to every asset in the universe. This "
        "preserves the real cross-asset covariance structure of the null exactly -- assets that moved "
        "together in the observed data keep moving together in every null replicate -- which is the "
        "statistically correct group for a portfolio aggregate."
    ),
    "INDEPENDENT_PER_ASSET": (
        "INDEPENDENT_PER_ASSET (opt-in only): each asset draws its OWN independent time-permutation. "
        "This is valid ONLY under cross-asset independence; for correlated equities it destroys real "
        "covariance and produces an anti-conservative null (docs/STATISTICAL_FRAMEWORK.md, an earlier note "
        "supersession). The opt-in justification below must be read alongside any verdict produced "
        "under this scheme."
    ),
    "CROSS_SECTIONAL_LABELS": (
        "CROSS_SECTIONAL_LABELS: reserved for a future cross-sectional ranking strategy with a "
        "different null; not implemented in this build."
    ),
}


class PortfolioValidationReportGenerator(BaseGenerator):
    """Renders the panel L3/L4/L5 typed results into one HTML report."""

    def generate_portfolio_report(
        self,
        l3_result: PortfolioConsistencyPanelResult,
        l4_result: PortfolioPooledResult,
        l5_result: Optional[PortfolioPositionSizingResult],
        output_path: Union[str, Path],
        title: Optional[str] = None,
    ) -> Path:
        verdict = l4_result.verdict
        title = title or "Portfolio Panel Validation Report"
        subtitle = f"{len(verdict.symbols)} assets, {verdict.n_windows} panel windows, as of {verdict.as_of_date}"
        context = self.get_default_context(title, subtitle=subtitle)

        context.update(
            {
                "scheme_name": verdict.scheme_name,
                "scheme_explanation": SCHEME_EXPLANATIONS.get(
                    verdict.scheme_name, f"Unrecognized scheme '{verdict.scheme_name}'."
                ),
                "independent_per_asset_justification": verdict.independent_per_asset_justification,
                "symbols": verdict.symbols,
                "as_of_date": verdict.as_of_date,
                "survivorship_caveat": SURVIVORSHIP_CAVEAT,
                "composite_null_caveat": COMPOSITE_NULL_CAVEAT,
                "cost_sensitivity_note": COST_SENSITIVITY_NOTE,
                "attribution": self._build_attribution(l3_result),
                "verdict_panel": self._build_verdict_panel(verdict),
                "descriptive_panel": self._build_descriptive_panel(l3_result),
                "diagnostic_panel": self._build_diagnostic_panel(l5_result),
            }
        )
        return self.generate_report("portfolio_validation_report.html", output_path, context)

    @staticmethod
    def _build_attribution(l3: PortfolioConsistencyPanelResult) -> Dict[str, Any]:
        ranked: List[Any] = sorted(l3.per_asset_attribution.items(), key=lambda kv: abs(kv[1]), reverse=True)
        return {
            "effective_asset_count": l3.effective_asset_count,
            "n_symbols": len(l3.symbols),
            "top3_share": l3.top3_share,
            "top3": ranked[:3],
            "per_asset": ranked,
        }

    @staticmethod
    def _build_verdict_panel(verdict: PortfolioPooledVerdict) -> Dict[str, Any]:
        return {
            "verdict": verdict.verdict.value,
            "is_refused": verdict.verdict is PooledVerdict.NOT_VALIDATABLE,
            "refusal_reason": (verdict.refusal_reason.value.replace("_", " ") if verdict.refusal_reason else None),
            "observed_statistic": verdict.observed_statistic,
            "p_value": verdict.p_value,
            "p_min": verdict.p_min,
            "alpha": verdict.alpha,
            "n_valid_replicates": verdict.n_valid_replicates,
            "n_attempted_replicates": verdict.n_attempted_replicates,
            "series_label": "Portfolio ALL_BARS total log return (pooled OOS strategy returns, concatenated windows)",
            "transition_bar_excluded": verdict.transition_bar_excluded,
            "transition_bar_exclusion_reason": verdict.transition_bar_exclusion_reason,
        }

    @staticmethod
    def _build_descriptive_panel(l3: PortfolioConsistencyPanelResult) -> Dict[str, Any]:
        return {
            "windows_positive": l3.windows_positive,
            "windows_total": l3.windows_total,
            "worst_window_total_return": l3.worst_window_total_return,
            "dispersion": l3.dispersion,
            "bootstrap_ci_lower": l3.bootstrap_ci_lower,
            "bootstrap_ci_upper": l3.bootstrap_ci_upper,
            "bootstrap_status": l3.bootstrap_status.value,
            "recommendation": l3.recommendation,
            "transition_bar_excluded": l3.transition_bar_excluded,
            "transition_bar_exclusion_reason": l3.transition_bar_exclusion_reason,
        }

    @staticmethod
    def _build_diagnostic_panel(l5: Optional[PortfolioPositionSizingResult]) -> Dict[str, Any]:
        if l5 is None:
            return {"available": False}
        diag = l5.diagnostic
        return {
            "available": True,
            "politis_white_length": l5.politis_white_length,
            "p90_holding_period_days": l5.p90_holding_period_days,
            "cohort_width": l5.cohort_width,
            "transition_bar_excluded": l5.transition_bar_excluded,
            "transition_bar_exclusion_reason": l5.transition_bar_exclusion_reason,
            "has_diagnostic": diag is not None,
            "diagnostic_refusal_reason": l5.diagnostic_refusal_reason,
            "car_ci_level": PANEL_CI_LEVEL,
            "max_dd_quantile_level": MAX_DD_QUANTILE_LEVEL,
            "car_95": diag.car_95 if diag else None,
            "car_ci_lower": diag.car_ci_lower if diag else None,
            "car_ci_upper": diag.car_ci_upper if diag else None,
            "max_dd_ci_lower": diag.max_dd_ci_lower if diag else None,
            "max_dd_ci_upper": diag.max_dd_ci_upper if diag else None,
            "realized_max_dd": diag.realized_max_dd if diag else None,
        }
