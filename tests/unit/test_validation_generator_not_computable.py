"""
Tests for ValidationReportGenerator NOT_COMPUTABLE / NOT_VALIDATABLE handling.

Covers:
- Pre-existing AttributeError: `power_analysis.power_adequate` does not exist on
  StatisticalPowerAnalysis (real fields: estimated_power, power_assessment,
  n_for_power_80/90/95). `_extract_statistical_summary` must use a real field.
- NOT_COMPUTABLE StatisticalPowerAnalysis (estimated_power=None) must not crash
  template rendering (`estimated_power * 100` on None).
- A NaN p_value on a ValidationLayerDetail must render "N/A", not "nan".
- A NOT_VALIDATABLE layer status must not render with the red "status-failed" class.

Strict TDD: written before the generator/template fix.
"""

from src.core.result_types.tester_results import ComprehensiveResults, PermutationResults
from src.visualization.generators.validation_generator import ValidationReportGenerator


def _make_not_computable_permutation_results() -> PermutationResults:
    """Degenerate permutation baseline: test_statistic and effect_size non-finite,
    which makes get_effect_size_analysis()/get_statistical_power_analysis() both
    return NOT_COMPUTABLE (all numeric fields None)."""
    return PermutationResults(
        test_statistic=float("-inf"),
        p_value=float("nan"),
        confidence_interval=(float("nan"), float("nan")),
        effect_size=float("-inf"),
        is_significant=False,
        n_samples=500,
        method="in_sample_overfitting_test_full_shuffle",
        recommendation="NOT_VALIDATABLE",
    )


def _make_normal_permutation_results() -> PermutationResults:
    return PermutationResults(
        test_statistic=1.45,
        p_value=0.02,
        confidence_interval=(-0.5, 1.2),
        effect_size=0.72,
        is_significant=True,
        n_samples=500,
        method="in_sample_overfitting_test_full_shuffle",
        recommendation="PASS",
    )


class TestExtractStatisticalSummaryPowerAdequate:
    def setup_method(self):
        self.generator = ValidationReportGenerator()

    def test_normal_case_does_not_raise_attribute_error(self):
        """Regression: power_analysis.power_adequate did not exist and raised
        AttributeError unconditionally, even for a perfectly normal result."""
        results = _make_normal_permutation_results()
        summary = self.generator._extract_statistical_summary(results)
        assert "power_adequate" in summary["power_analysis"]

    def test_power_adequate_true_when_assessment_adequate(self):
        results = _make_normal_permutation_results()
        summary = self.generator._extract_statistical_summary(results)
        # estimated_power for this fixture should classify as ADEQUATE/MODERATE/LOW;
        # power_adequate must be a bool consistent with power_assessment.
        expected = summary["power_analysis"]["power_assessment"] == "ADEQUATE"
        assert summary["power_analysis"]["power_adequate"] == expected

    def test_not_computable_power_analysis_does_not_raise(self):
        results = _make_not_computable_permutation_results()
        summary = self.generator._extract_statistical_summary(results)
        assert summary["power_analysis"]["estimated_power"] is None
        assert summary["power_analysis"]["power_adequate"] is False


class TestGenerateValidationReportNotComputable:
    def setup_method(self):
        self.generator = ValidationReportGenerator()

    def test_full_report_with_not_computable_permutation_does_not_raise(self, tmp_path):
        comprehensive_results = ComprehensiveResults(
            in_sample_permutation_test=_make_not_computable_permutation_results(),
            layer_2_in_sample_permutation="NOT_VALIDATABLE",
        )
        output_path = tmp_path / "validation_report.html"

        path = self.generator.generate_validation_report(
            comprehensive_results,
            output_path,
            permutation_results=_make_not_computable_permutation_results(),
        )
        assert path.exists()

    def test_full_report_does_not_leak_bare_nan_or_none_percent(self, tmp_path):
        comprehensive_results = ComprehensiveResults(
            in_sample_permutation_test=_make_not_computable_permutation_results(),
            layer_2_in_sample_permutation="NOT_VALIDATABLE",
        )
        output_path = tmp_path / "validation_report.html"

        path = self.generator.generate_validation_report(
            comprehensive_results,
            output_path,
            permutation_results=_make_not_computable_permutation_results(),
        )
        html = path.read_text(encoding="utf-8")
        assert "nan" not in html.lower()
        assert "none%" not in html.lower()

    def test_not_validatable_layer_status_not_rendered_as_failed(self, tmp_path):
        comprehensive_results = ComprehensiveResults(
            in_sample_permutation_test=_make_not_computable_permutation_results(),
            layer_2_in_sample_permutation="NOT_VALIDATABLE",
        )
        output_path = tmp_path / "validation_report.html"

        path = self.generator.generate_validation_report(
            comprehensive_results,
            output_path,
            permutation_results=_make_not_computable_permutation_results(),
        )
        html = path.read_text(encoding="utf-8")

        # The NOT_VALIDATABLE layer's status badge must not use the red
        # "status-failed" class.
        idx = html.find("NOT_VALIDATABLE")
        assert idx != -1
        surrounding = html[max(0, idx - 300) : idx]
        assert "status-failed" not in surrounding

    def test_normal_report_still_works(self, tmp_path):
        comprehensive_results = ComprehensiveResults(
            in_sample_permutation_test=_make_normal_permutation_results(),
            layer_2_in_sample_permutation="PASS",
        )
        output_path = tmp_path / "validation_report.html"

        path = self.generator.generate_validation_report(
            comprehensive_results,
            output_path,
            permutation_results=_make_normal_permutation_results(),
        )
        html = path.read_text(encoding="utf-8")
        assert path.exists()
        assert "nan" not in html.lower()
