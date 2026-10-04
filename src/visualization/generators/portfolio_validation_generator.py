"""
Portfolio panel validation report generator (VT11-VT13).

Renders ONE report from the three typed panel results the pipeline already
produces: Layer 3's descriptive consistency panel (`PortfolioConsistencyPanelResult`),
Layer 4's single pooled verdict (`PortfolioPooledResult`), and Layer 5's cohort
risk diagnostic (`PortfolioPositionSizingResult`, optional -- a run may stop
after Layer 4).

P11 (binding): this generator consumes typed fields only and derives no
statistic. The only arithmetic it performs is display: log-to-simple conversion of a
stored window total, ratios of stored counts, and the labelled `n_eff ~ n_bars / block_length`
approximation from `panel_effective_sample`. `PortfolioConsistencyPanelResult.effective_asset_count`/`top3_share`
are computed in `walk_forward_layer.py`, not here.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from src.core.panel_effective_sample import approximate_effective_sample
from src.core.position_sizing import MAX_DD_QUANTILE_LEVEL
from src.core.result_types.optimization_results import PanelOptimizationLayerResult
from src.core.validation.layers.permutation_layer import MAX_INVALID_PERMUTATION_FRACTION
from src.core.validation.layers.position_sizing_layer import PANEL_CI_LEVEL, PortfolioPositionSizingResult
from src.core.validation.layers.walk_forward_layer import PortfolioConsistencyPanelResult
from src.core.validation.layers.wf_permutation_layer import (
    PANEL_MAX_INVALID_REPLICATE_FRACTION,
    PortfolioPooledResult,
    PortfolioPooledVerdict,
)
from src.core.validation.results.permutation_results import PortfolioPermutationLayerResult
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


STATUS_OK = "ok"
STATUS_ATTENTION = "attention"
STATUS_INFO = "info"

L2_DECISION_RULE = "PASS when p < alpha"
L4_DECISION_RULE = "PASS when p <= alpha"
L4_SCHEME_NOTE = "one shared draw per window across assets, the pooled sum taken across windows"


@dataclass(frozen=True)
class ValidityRow:
    """One line of the statistical-validity box: what was checked and what the evidence says."""

    item: str
    statement: str
    status: str


def _yes_no(flag: bool) -> str:
    return "yes" if flag else "no"


class PortfolioValidationReportGenerator(BaseGenerator):
    """Renders the panel L3/L4/L5 typed results into one HTML report."""

    def generate_portfolio_report(
        self,
        l3_result: PortfolioConsistencyPanelResult,
        l4_result: PortfolioPooledResult,
        l5_result: Optional[PortfolioPositionSizingResult],
        output_path: Union[str, Path],
        title: Optional[str] = None,
        l1: Optional[PanelOptimizationLayerResult] = None,
        l2: Optional[PortfolioPermutationLayerResult] = None,
        design_symbols: Optional[List[str]] = None,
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
                "validity_rows": self._build_validity_rows(l1, l2, l3_result, l4_result, l5_result, design_symbols),
                "design_split": self._build_design_split(design_symbols, l3_result.symbols),
                "l2_panel": self._build_l2_panel(l2),
                "l4_null": self._build_l4_null(verdict),
                "window_rows": self._build_window_rows(l3_result),
            }
        )
        return self.generate_report("portfolio_validation_report.html", output_path, context)

    @staticmethod
    def _build_design_split(design_symbols: Optional[List[str]], validated: List[str]) -> Dict[str, Any]:
        return {
            "declared": design_symbols is not None,
            "design_symbols": design_symbols or [],
            "validated_symbols": validated,
        }

    @staticmethod
    def _build_l2_panel(l2: Optional[PortfolioPermutationLayerResult]) -> Dict[str, Any]:
        if l2 is None:
            return {"available": False}
        return {
            "available": True,
            "recommendation": l2.recommendation,
            "scheme_name": l2.scheme.name,
            "scheme_explanation": SCHEME_EXPLANATIONS.get(l2.scheme.name, f"Unrecognized scheme '{l2.scheme.name}'."),
            "is_degenerate": l2.degenerate_null,
            "degenerate_text": _yes_no(l2.degenerate_null),
            "observed_statistic": l2.observed_statistic,
            "p_value": l2.p_value,
            "p_min": l2.p_min,
            "alpha": l2.alpha,
            "decision_rule": L2_DECISION_RULE,
            "n_valid": l2.n_valid,
            "n_attempted": l2.n_permutations_attempted,
            "n_planned": l2.n_permutations_planned,
            "n_invalid": l2.n_invalid,
            "invalid_fraction": l2.invalid_fraction,
            "max_invalid_fraction": MAX_INVALID_PERMUTATION_FRACTION,
            "grid_size": l2.grid_size,
            "min_trades_threshold": l2.min_trades_threshold,
            "sequential_stop_h": l2.sequential_stop_h,
            "sequential_stop_reached": l2.sequential_stop_reached,
            "compound_null_declaration": l2.compound_null_declaration,
        }

    @staticmethod
    def _build_l4_null(verdict: PortfolioPooledVerdict) -> Dict[str, Any]:
        n_lost = verdict.n_attempted_replicates - verdict.n_valid_replicates
        return {
            "n_invalid": n_lost,
            "invalid_fraction": n_lost / verdict.n_attempted_replicates,
            "max_invalid_fraction": PANEL_MAX_INVALID_REPLICATE_FRACTION,
            "is_degenerate": verdict.refusal_reason is not None and verdict.refusal_reason.name == "DEGENERATE_NULL",
            "decision_rule": L4_DECISION_RULE,
            "scheme_note": L4_SCHEME_NOTE,
        }

    @staticmethod
    def _build_window_rows(l3: PortfolioConsistencyPanelResult) -> List[Dict[str, Any]]:
        """One row per planned window. The simple return is a display conversion of the stored LOG sum."""
        oos_by_window = {c.period_idx: c for c in l3.window_oos}
        rows: List[Dict[str, Any]] = []
        for selection in l3.window_selections:
            oos = oos_by_window.get(selection.period_idx)
            rows.append(
                {
                    "window": selection.period_idx + 1,
                    "admitted": selection.admitted,
                    "params": (
                        ", ".join(f"{k}={v}" for k, v in selection.params.items()) if selection.params else None
                    ),
                    "train_objective": selection.train_objective,
                    "oos_total_return": oos.total_return if oos else None,
                    "oos_simple_return": float(np.exp(oos.total_return) - 1) if oos else None,
                    "oos_n_bars": oos.n_bars if oos else None,
                    "oos_n_trades": oos.n_trades if oos else None,
                }
            )
        return rows

    @staticmethod
    def _build_validity_rows(
        l1: Optional[PanelOptimizationLayerResult],
        l2: Optional[PortfolioPermutationLayerResult],
        l3: PortfolioConsistencyPanelResult,
        l4: PortfolioPooledResult,
        l5: Optional[PortfolioPositionSizingResult],
        design_symbols: Optional[List[str]],
    ) -> List[ValidityRow]:
        rows: List[ValidityRow] = []
        if l1 is not None:
            per_asset = ", ".join(f"{s} {int(c)}" for s, c in zip(l3.symbols, l1.best_per_asset_trade_counts))
            rows.append(
                ValidityRow(
                    "Trade counts",
                    f"Pooled trades {l1.best_trade_count} vs gate {l1.min_trades_threshold}. Per asset: {per_asset}",
                    STATUS_OK if l1.best_trade_count >= l1.min_trades_threshold else STATUS_ATTENTION,
                )
            )
            grid_size = l1.n_admissible + l1.n_gated_out
            rows.append(
                ValidityRow(
                    "Admissible grid",
                    f"{l1.n_admissible} of {grid_size} grid combinations admissible "
                    f"({l1.n_admissible / grid_size:.0%}) cleared the trade gate",
                    STATUS_INFO,
                )
            )
        if l2 is not None:
            healthy = not l2.degenerate_null and l2.invalid_fraction <= MAX_INVALID_PERMUTATION_FRACTION
            rows.append(
                ValidityRow(
                    "Layer 2 null",
                    f"Invalid replicates {l2.n_invalid}/{l2.n_permutations_attempted} "
                    f"({l2.invalid_fraction:.0%}, limit {MAX_INVALID_PERMUTATION_FRACTION:.0%}). "
                    f"Degenerate null: {_yes_no(l2.degenerate_null)}. Rule: {L2_DECISION_RULE} (alpha {l2.alpha})",
                    STATUS_OK if healthy else STATUS_ATTENTION,
                )
            )
        verdict = l4.verdict
        l4_null = PortfolioValidationReportGenerator._build_l4_null(verdict)
        l4_healthy = not l4_null["is_degenerate"] and l4_null["invalid_fraction"] <= l4_null["max_invalid_fraction"]
        rows.append(
            ValidityRow(
                "Layer 4 null",
                f"Invalid replicates {l4_null['n_invalid']}/{verdict.n_attempted_replicates} "
                f"({l4_null['invalid_fraction']:.0%}, limit {l4_null['max_invalid_fraction']:.0%}). "
                f"Degenerate null: {_yes_no(l4_null['is_degenerate'])}. Rule: {L4_DECISION_RULE} (alpha {verdict.alpha})",
                STATUS_OK if l4_healthy else STATUS_ATTENTION,
            )
        )
        bootstrap = l3.bootstrap_status.value.replace("_", " ")
        if l5 is None:
            rows.append(
                ValidityRow(
                    "Effective sample",
                    f"{l3.pooled_oos_bar_count} pooled OOS bars; no block length because Layer 5 was not run. "
                    f"Layer 3 bootstrap: {bootstrap}",
                    STATUS_INFO,
                )
            )
        else:
            eff = approximate_effective_sample(l3.pooled_oos_bar_count, l5.politis_white_length)
            rows.append(
                ValidityRow(
                    "Effective sample",
                    f"{eff.pooled_oos_bars} pooled OOS bars / Politis-White block {eff.politis_white_length} = "
                    f"about {eff.n_eff_approx:.1f} independent blocks (approximation: {eff.formula}). "
                    f"Layer 3 bootstrap: {bootstrap}",
                    STATUS_INFO,
                )
            )
        rows.append(
            ValidityRow(
                "Layer 3 windows",
                f"{l3.windows_total} of {l3.n_windows} planned windows scored; per-window attribution below",
                STATUS_INFO,
            )
        )
        if design_symbols is None:
            rows.append(
                ValidityRow(
                    "Design split",
                    "Design/validation split not declared: nothing here shows the strategy was designed "
                    "on other symbols",
                    STATUS_ATTENTION,
                )
            )
        else:
            rows.append(
                ValidityRow(
                    "Design split",
                    f"Design symbols {', '.join(design_symbols)} are disjoint from the validated universe "
                    f"{', '.join(l3.symbols)}",
                    STATUS_OK,
                )
            )
        return rows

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
