"""
Validation report generator using Jinja2 templates.

Generates comprehensive HTML reports for 5-layer validation system including
validation dashboards, walk-forward analysis, statistical significance testing,
and detailed failure analysis with recommendations.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.core.result_types.tester_results import (
    LAYERS_PASSED_NOTE,
    ComprehensiveResults,
    PermutationResults,
    WalkForwardResults,
)
from src.visualization.charts.validation_charts import ValidationCharts
from src.visualization.generators.base_generator import BaseGenerator


class ValidationReportGenerator(BaseGenerator):
    """
    Generate comprehensive validation analysis reports.

    Creates detailed HTML reports from 5-layer validation results including:
    - Overall validation dashboard with layer status
    - Layer-by-layer detailed analysis with failure reasons
    - Walk-forward validation with parameter stability analysis
    - Statistical significance testing with effect sizes and power analysis
    - Detailed failure analysis with actionable recommendations
    - Deployment readiness assessment
    """

    def __init__(self, template_dir: Optional[str] = None):
        """Initialize validation report generator."""
        super().__init__(template_dir)

    def generate_validation_report(
        self,
        comprehensive_results: ComprehensiveResults,
        output_path: Union[str, Path],
        walk_forward_results: Optional[WalkForwardResults] = None,
        permutation_results: Optional[PermutationResults] = None,
        title: Optional[str] = None,
    ) -> Path:
        """
        Generate complete validation analysis report.

        Parameters
        ----------
        comprehensive_results : ComprehensiveResults
            Complete validation results from all 5 layers
        output_path : str or Path
            Output file path for HTML report
        walk_forward_results : WalkForwardResults, optional
            Walk-forward validation results for detailed analysis
        permutation_results : PermutationResults, optional
            Permutation test results for statistical significance analysis
        title : str, optional
            Report title (defaults to "5-Layer Validation Report")

        Returns
        -------
        Path
            Path to generated HTML report
        """
        if title is None:
            title = "5-Layer Validation Report"

        # Build template context
        context = self.get_default_context(title)

        # Add validation-specific data
        context.update(
            {
                "validation_summary": self._extract_validation_summary(comprehensive_results),
                "layer_details": self._extract_layer_details(comprehensive_results),
                "main_dashboard_chart": self._create_main_dashboard_chart(comprehensive_results),
                "failure_analysis": self._extract_failure_analysis(comprehensive_results),
                "failure_analysis_chart": self._create_failure_analysis_chart(comprehensive_results),
                "gate_panel_summary": self._gate_panel_summary(),
                "standing_limitations": self._extract_standing_limitations(),
            }
        )

        # Add walk-forward analysis if available
        if walk_forward_results is not None:
            context.update(
                {
                    "walkforward_results": self._extract_walkforward_summary(walk_forward_results),
                    "walkforward_table_chart": self._create_walkforward_table_chart(walk_forward_results),
                    "walkforward_performance_chart": self._create_walkforward_performance_chart(walk_forward_results),
                    "regime_breakdown": self._extract_regime_breakdown(walk_forward_results),
                }
            )

        # Add statistical analysis if available
        if permutation_results is not None:
            context.update(
                {
                    "statistical_results": self._extract_statistical_summary(permutation_results),
                    "statistical_significance_chart": self._create_statistical_significance_chart(permutation_results),
                }
            )

        # Generate and save report
        return self.generate_report("validation_report.html", output_path, context)

    @staticmethod
    def _gate_panel_summary() -> str:
        """VT7: the exact framing of what the pipeline reports.

        A fixed narrative label, not a computed statistic — the layer count
        (4 formal gates: L1/L2/L4/L5; 1 descriptive panel: L3) is architectural
        and does not vary per run, so it is safe to state literally here
        alongside the run-specific `layers_passed_note` (`LAYERS_PASSED_NOTE`).
        """
        return "4 formal gates + 1 descriptive consistency panel"

    @staticmethod
    def _extract_standing_limitations() -> Dict[str, str]:
        """VT9/EC7: the three caveats that apply to every report, regardless of
        which strategy or run produced it — declared once here, in plain
        language, rather than left for a reader to reconstruct.

        Each string restates a fact already declared elsewhere in the
        codebase/docs (this generator computes nothing): calibration coverage
        is `src/simulation/calibration/null_generators.py` (N1-N6); the
        reproducibility break is P1's Contract A fix, recorded in
        `docs/FACTORY_RISKS.md` (R4) and `docs/STATISTICAL_FRAMEWORK.md` Section 1.1;
        the non-exchangeable-dynamics caveat is the `distortion_ratio`/
        `GranularityResult` characterization in `src/simulation/calibration/`.
        """
        return {
            "calibration_coverage_caveat": (
                "Every measured level in this report was verified only under the six calibration null "
                "generators N1-N6 (src/simulation/calibration/null_generators.py). A strategy whose "
                "actual data-generating process falls outside that envelope is not covered by these "
                "guarantees — the measured levels describe the null generators tested, not every "
                "possible market process."
            ),
            "reproducibility_break": (
                "P1's execution-contract fix (Contract A) shifts signal-to-position timing by one bar "
                "relative to the pre-fix engine. Metrics computed before this fix are NOT reproducible "
                "under the corrected engine and must be re-evaluated; momentum strategies in particular "
                "are expected to show LOWER metrics post-fix. See docs/FACTORY_RISKS.md (R4) and "
                'docs/STATISTICAL_FRAMEWORK.md Section 1.1 ("Contrato de ejecucion (Contract A)").'
            ),
            "non_exchangeable_distortion": (
                "Resampling and permutation tests assume exchangeability under their stated null. Where "
                "a series carries autocorrelation or regime structure the pre-flight ladder (DG8) escalates "
                "or refuses rather than silently proceeding; where it cannot fully neutralize the structure, "
                "the calibration reports record a CHARACTERIZED distortion under non-exchangeable dynamics "
                "(see the granularity/distortion_ratio fields in src/simulation/calibration/report_types.py), "
                "never an assumed-exact level."
            ),
        }

    def _extract_validation_summary(self, comprehensive_results: ComprehensiveResults) -> Dict[str, Any]:
        """Extract overall validation summary for template display.

        A DESCRIPTIVE layer is neither failed nor passed: it is reported on its
        own list so the template can render it as what it is, instead of it
        arriving in `failed_layers` because it did not pass a gate it never ran.
        """
        layer_details = comprehensive_results.get_validation_layer_details()
        failed_layers = [
            name
            for name, detail in layer_details.items()
            if not detail.passed and detail.status not in ("SKIPPED", "NOT_VALIDATABLE") and not detail.is_descriptive
        ]

        return {
            "deployment_ready": comprehensive_results.deployment_ready,
            "validation_strength": comprehensive_results.validation_strength,
            "robustness_rating": comprehensive_results.robustness_rating,
            "overall_score": comprehensive_results.overall_score,
            "failed_layers": failed_layers,
            "descriptive_layers": [name for name, detail in layer_details.items() if detail.is_descriptive],
            "total_layers": len(
                [d for name, d in layer_details.items() if d.status != "SKIPPED" and name != "optional_monkey_test"]
            ),
            "passed_layers": len(
                [d for name, d in layer_details.items() if d.passed and name != "optional_monkey_test"]
            ),
            "layers_passed_note": LAYERS_PASSED_NOTE,
        }

    def _extract_layer_details(self, comprehensive_results: ComprehensiveResults) -> Dict[str, Any]:
        """Extract detailed layer information for template display."""
        layer_details = comprehensive_results.get_validation_layer_details()
        failure_analysis = comprehensive_results.get_failure_analysis()

        # Enhance layer details with failure reasons
        enhanced_details = {}
        for layer_name, detail in layer_details.items():
            enhanced_detail = {
                "status": detail.status,
                "description": detail.description,
                "passed": detail.passed,
                # Third state: the template must not render `passed=False` as a
                # failure for a layer that ran no gate.
                "descriptive": detail.is_descriptive,
                "p_value": detail.p_value,
                "is_significant": detail.is_significant,
                "mean_oos_performance": detail.mean_oos_performance,
                "percentile_rank": detail.percentile_rank,
                "sizing_success_rate": detail.sizing_success_rate,
                "parameters_stable": None,  # Not stored in ValidationLayerDetail
                "failure_reasons": failure_analysis.get(layer_name, []),
            }
            enhanced_details[layer_name] = enhanced_detail

        return enhanced_details

    def _extract_failure_analysis(self, comprehensive_results: ComprehensiveResults) -> Optional[Dict[str, Any]]:
        """Extract failure analysis if any layers failed."""
        failure_analysis = comprehensive_results.get_failure_analysis()

        if not failure_analysis:
            return None

        return {
            "failed_layer_count": len(failure_analysis),
            "failure_details": failure_analysis,
            "critical_issues": self._identify_critical_issues(failure_analysis),
        }

    def _identify_critical_issues(self, failure_analysis: Dict[str, Any]) -> List[str]:
        """Identify critical issues from failure analysis."""
        critical_issues = []

        for layer_name, reasons in failure_analysis.items():
            for reason in reasons:
                if any(keyword in reason.lower() for keyword in ["negative", "significant", "unstable", "overfitting"]):
                    critical_issues.append(f"{layer_name}: {reason}")

        return critical_issues[:5]  # Limit to top 5 critical issues

    def _extract_walkforward_summary(self, walk_forward_results: WalkForwardResults) -> Dict[str, Any]:
        """Extract walk-forward validation summary."""
        parameter_stability = walk_forward_results.get_parameter_stability_analysis()
        overfitting_indicators = walk_forward_results.get_overfitting_indicators()

        return {
            "parameter_stability": {
                "overall_stability": parameter_stability.overall_stability,
                "parameter_drift": parameter_stability.parameter_drift,
                "individual_stabilities": parameter_stability.individual_stabilities,
            }
            if parameter_stability
            else None,
            "overfitting_indicators": {
                "mean_performance_degradation": overfitting_indicators.mean_performance_degradation,
                "degradation_consistency": overfitting_indicators.degradation_consistency,
                "is_oos_correlation": overfitting_indicators.is_oos_correlation,
                "oos_performance_consistency": overfitting_indicators.oos_performance_consistency,
                "positive_periods_ratio": overfitting_indicators.positive_periods_ratio,
                "overfitting_risk_score": overfitting_indicators.overfitting_risk_score,
            }
            if overfitting_indicators
            else None,
        }

    def _extract_statistical_summary(self, permutation_results: PermutationResults) -> Dict[str, Any]:
        """Extract statistical significance analysis summary."""
        effect_analysis = permutation_results.get_effect_size_analysis()
        power_analysis = permutation_results.get_statistical_power_analysis()

        return {
            "effect_analysis": {
                "cohens_d": effect_analysis.cohens_d,
                "effect_size_magnitude": effect_analysis.effect_size_magnitude,
                "practical_significance": effect_analysis.practical_significance,
                "effect_size_ci_lower": effect_analysis.effect_size_ci_lower,
                "effect_size_ci_upper": effect_analysis.effect_size_ci_upper,
            }
            if effect_analysis
            else None,
            "power_analysis": {
                "estimated_power": power_analysis.estimated_power,
                "power_assessment": power_analysis.power_assessment,
                "n_for_power_80": power_analysis.n_for_power_80,
                "n_for_power_90": power_analysis.n_for_power_90,
                "n_for_power_95": power_analysis.n_for_power_95,
                # StatisticalPowerAnalysis has no `power_adequate` field (real fields:
                # estimated_power, power_assessment, n_for_power_80/90/95) — derive it
                # from power_assessment. False (not None/AttributeError) in the
                # NOT_COMPUTABLE case, consistent with power_assessment == "NOT_COMPUTABLE".
                "power_adequate": power_analysis.power_assessment == "ADEQUATE",
            }
            if power_analysis
            else None,
        }

    def _extract_regime_breakdown(self, walk_forward_results: WalkForwardResults) -> Optional[List[Dict[str, Any]]]:
        """Extract regime breakdown data for template rendering.

        Returns None when regime_breakdown is absent (enable_regime_breakdown=False).
        Returns a list of dicts (one per regime) when present — no pass/fail logic.
        """

        breakdown = walk_forward_results.regime_breakdown
        if breakdown is None:
            return None

        rows = []
        for rp in breakdown.regime_performances:
            rows.append(
                {
                    "regime_label": rp.regime_label,
                    "n_periods": rp.n_periods,
                    "mean_oos_performance": rp.mean_oos_performance,
                    "std_oos_performance": rp.std_oos_performance,
                    "positive_periods": rp.positive_periods,
                    "coverage_pct": rp.coverage_pct,
                }
            )
        return rows

    def _create_main_dashboard_chart(self, comprehensive_results: ComprehensiveResults) -> str:
        """Create main 5-layer validation dashboard chart."""
        figure = ValidationCharts.create_5_layer_dashboard(comprehensive_results)
        return self.serialize_chart(figure)

    def _create_failure_analysis_chart(self, comprehensive_results: ComprehensiveResults) -> Optional[str]:
        """Create failure analysis chart if there are failures."""
        failure_analysis = comprehensive_results.get_failure_analysis()

        if not failure_analysis:
            return None

        figure = ValidationCharts.create_failure_analysis_dashboard(comprehensive_results)
        return self.serialize_chart(figure)

    def _create_walkforward_table_chart(self, walk_forward_results: WalkForwardResults) -> str:
        """Create walk-forward comparison table chart."""
        figure = ValidationCharts.create_walkforward_comparison_table(walk_forward_results)
        return self.serialize_chart(figure)

    def _create_walkforward_performance_chart(self, walk_forward_results: WalkForwardResults) -> str:
        """Create walk-forward performance evolution chart."""
        figure = ValidationCharts.create_walkforward_performance_charts(walk_forward_results)
        return self.serialize_chart(figure)

    def _create_statistical_significance_chart(self, permutation_results: PermutationResults) -> str:
        """Create statistical significance analysis suite."""
        figure = ValidationCharts.create_statistical_significance_suite(permutation_results)
        return self.serialize_chart(figure)
