"""
Tests for Phase 2 Permutation Report NOT_VALIDATABLE handling.

Covers:
- PermutationResults.recommendation == "NOT_VALIDATABLE" (degenerate null distribution)
  renders a neutral verdict banner, never a red FAIL or green PASS.
- p_value == nan renders "N/A" everywhere it is formatted (never leaks "nan").
- PermutationResults.alpha is threaded through instead of a hardcoded 0.05.

Strict TDD: written before the generator/template fix.
"""

import re

from src.core.result_types.tester_results import PermutationResults
from src.visualization.generators.phase_generators.permutation_report_generator import (
    PermutationReportGenerator,
)

# Plotly >=6 serializes large numeric trace arrays (e.g. the null-distribution
# histogram's 1000-point x array) as {"dtype": "f8", "bdata": "<base64>"} instead
# of a plain JSON list. Base64 is opaque, near-random text over [A-Za-z0-9+/=] —
# for any large enough array it will, by pure chance, sometimes contain the
# 3-character substring "nan" with no relation to an actual NaN value. Strip
# those binary payloads before scanning for a leaked "nan"/"NaN" so the
# assertion checks human-visible report text/JSON, not opaque base64 bytes.
_BDATA_FIELD = re.compile(r'"bdata":"[^"]*"')


def _strip_chart_binary_payloads(html: str) -> str:
    return _BDATA_FIELD.sub('"bdata":""', html)


def _make_not_validatable_results(*, alpha: float = 0.01) -> PermutationResults:
    """Degenerate permutation null: p_value is nan, recommendation NOT_VALIDATABLE."""
    return PermutationResults(
        test_statistic=1.2,
        p_value=float("nan"),
        confidence_interval=(float("nan"), float("nan")),
        effect_size=0.0,
        is_significant=False,
        n_samples=500,
        method="in_sample_overfitting_test_full_shuffle",
        recommendation="NOT_VALIDATABLE",
        alpha=alpha,
        n_filtered_param_sets=480,
        iterations_fully_filtered=490,
    )


def _make_strategy_info() -> dict:
    return {"name": "TestStrategy", "description": "Synthetic strategy for unit tests"}


class TestSignificanceVerdictNotValidatable:
    def setup_method(self):
        self.generator = PermutationReportGenerator()

    def test_verdict_is_neutral_not_validatable(self):
        results = _make_not_validatable_results()
        verdict = self.generator._create_significance_verdict(results)

        assert verdict["verdict"] == "NOT_VALIDATABLE"
        assert verdict["verdict_class"] == "neutral"
        assert verdict["verdict_class"] not in ("positive", "negative")

    def test_verdict_interpretation_mentions_degenerate_null(self):
        results = _make_not_validatable_results()
        verdict = self.generator._create_significance_verdict(results)

        interpretation = verdict["interpretation"].lower()
        assert "not validatable" in interpretation
        assert "not interpretable" in interpretation

    def test_verdict_uses_real_alpha_not_hardcoded(self):
        results = _make_not_validatable_results(alpha=0.01)
        verdict = self.generator._create_significance_verdict(results)
        assert verdict["alpha"] == 0.01

    def test_pass_case_still_uses_real_alpha(self):
        results = PermutationResults(
            test_statistic=1.45,
            p_value=0.02,
            confidence_interval=(-0.5, 1.2),
            effect_size=0.72,
            is_significant=True,
            n_samples=500,
            method="in_sample_overfitting_test_full_shuffle",
            recommendation="PASS",
            alpha=0.10,
        )
        verdict = self.generator._create_significance_verdict(results)
        assert verdict["alpha"] == 0.10
        assert "0.10" in verdict["interpretation"]

    def test_legacy_pickle_without_recommendation_falls_back_to_pass_fail(self):
        """Legacy PermutationResults predating the `recommendation` field default
        to None; the verdict must still branch on is_significant (PASS/FAIL),
        never crash on a missing attribute."""
        results = PermutationResults(
            test_statistic=1.45,
            p_value=0.02,
            confidence_interval=(-0.5, 1.2),
            effect_size=0.72,
            is_significant=True,
            n_samples=500,
            method="in_sample_overfitting_test_full_shuffle",
        )
        results.recommendation = None
        verdict = self.generator._create_significance_verdict(results)
        assert verdict["verdict"] == "PASS"


class TestPermutationSummaryNanPValue:
    def setup_method(self):
        self.generator = PermutationReportGenerator()

    def test_p_value_display_is_na_when_nan(self):
        results = _make_not_validatable_results()
        summary = self.generator._create_permutation_summary(results)
        assert summary["p_value_display"] == "N/A"
        assert "nan" not in summary["p_value_display"].lower()

    def test_p_value_finite_flag_false_when_nan(self):
        results = _make_not_validatable_results()
        summary = self.generator._create_permutation_summary(results)
        assert summary["p_value_finite"] is False

    def test_p_value_finite_flag_true_for_normal_result(self):
        results = PermutationResults(
            test_statistic=1.45,
            p_value=0.02,
            confidence_interval=(-0.5, 1.2),
            effect_size=0.72,
            is_significant=True,
            n_samples=500,
            method="in_sample_overfitting_test_full_shuffle",
        )
        summary = self.generator._create_permutation_summary(results)
        assert summary["p_value_finite"] is True
        assert summary["p_value_display"] == "0.0200"


class TestNullDistributionChartVlineColorNotValidatable:
    """FIX 7: the observed-statistic marker on the null distribution chart must
    use a neutral color for NOT_VALIDATABLE, not red/green FAIL/PASS colors —
    even when test_statistic is finite (the real NOT_VALIDATABLE shape)."""

    def setup_method(self):
        self.generator = PermutationReportGenerator()

    def test_not_validatable_uses_neutral_amber_not_red_or_green(self):
        results = _make_not_validatable_results()
        # NOT_VALIDATABLE test_statistic is finite in the real degenerate-null
        # shape (only p_value/CI are non-finite) — the old code picked red/green
        # via is_significant for ANY finite test_statistic, ignoring recommendation.
        results.test_statistic = 1.2
        chart_json = self.generator._create_null_distribution_chart(results)

        assert "#dc3545" not in chart_json  # red (FAIL color)
        assert "#28a745" not in chart_json  # green (PASS color)
        assert "amber" in chart_json.lower() or "#ffc107" in chart_json.lower()

    def test_pass_case_still_uses_green(self):
        results = PermutationResults(
            test_statistic=1.45,
            p_value=0.02,
            confidence_interval=(-0.5, 1.2),
            effect_size=0.72,
            is_significant=True,
            n_samples=500,
            method="in_sample_overfitting_test_full_shuffle",
            recommendation="PASS",
        )
        chart_json = self.generator._create_null_distribution_chart(results)
        assert "#28a745" in chart_json

    def test_fail_case_still_uses_red(self):
        results = PermutationResults(
            test_statistic=0.1,
            p_value=0.8,
            confidence_interval=(-0.5, 1.2),
            effect_size=0.05,
            is_significant=False,
            n_samples=500,
            method="in_sample_overfitting_test_full_shuffle",
            recommendation="FAIL",
        )
        chart_json = self.generator._create_null_distribution_chart(results)
        assert "#dc3545" in chart_json


class TestPermutationReportHtmlNotValidatable:
    def setup_method(self):
        self.generator = PermutationReportGenerator()

    def test_html_does_not_leak_bare_nan(self, tmp_path):
        results = _make_not_validatable_results()
        output_path = tmp_path / "phase2_report.html"
        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")

        # Strip Plotly's base64 binary array payloads first — see
        # _strip_chart_binary_payloads for why they can coincidentally contain
        # "nan" with no relation to an actual leaked NaN value.
        assert "nan" not in _strip_chart_binary_payloads(html).lower()

    def test_html_shows_not_validatable_copy(self, tmp_path):
        results = _make_not_validatable_results()
        output_path = tmp_path / "phase2_report.html"
        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert "Not Validatable" in html or "NOT_VALIDATABLE" in html
        assert "not interpretable" in html.lower()

    def test_html_does_not_show_fail_verdict_for_not_validatable(self, tmp_path):
        """The banner must not read as a red FAIL for a degenerate null."""
        results = _make_not_validatable_results()
        output_path = tmp_path / "phase2_report.html"
        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert "Phase 2 FAIL" not in html
        assert "Phase 2 PASS" not in html

    def test_html_renders_real_alpha_in_significance_card(self, tmp_path):
        results = _make_not_validatable_results(alpha=0.01)
        output_path = tmp_path / "phase2_report.html"
        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert "0.01" in html
