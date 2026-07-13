"""
Tests for Phase 2 Permutation Report clarity fixes.

Covers:
- Observed test statistic labeled with the real metric name + Phase 1 caption
- min_trades_threshold / n_filtered_param_sets / iterations_fully_filtered surfaced
- effect-size / power sections guarded when NOT_COMPUTABLE (non-finite statistic)
- non-finite test_statistic renders "Not measurable (-inf)" instead of leaking "-inf"

Strict TDD: written before the generator/template fix.
"""

from src.core.result_types.tester_results import PermutationResults
from src.visualization.generators.phase_generators.permutation_report_generator import (
    PermutationReportGenerator,
)


def _make_permutation_results(
    *,
    test_statistic: float = 1.45,
    p_value: float = 0.023,
    ci_lower: float = -0.50,
    ci_upper: float = 1.20,
    effect_size: float = 0.72,
    is_significant: bool = True,
    n_samples: int = 500,
    method: str = "in_sample_overfitting_test_full_shuffle",
    observed_metric_name: str = "sharpe_ratio",
    min_trades_threshold: int = 10,
    n_filtered_param_sets: int = 3,
    iterations_fully_filtered: int = 0,
    recommendation: str = "PASS",
) -> PermutationResults:
    return PermutationResults(
        test_statistic=test_statistic,
        p_value=p_value,
        confidence_interval=(ci_lower, ci_upper),
        effect_size=effect_size,
        is_significant=is_significant,
        n_samples=n_samples,
        method=method,
        observed_metric_name=observed_metric_name,
        min_trades_threshold=min_trades_threshold,
        n_filtered_param_sets=n_filtered_param_sets,
        iterations_fully_filtered=iterations_fully_filtered,
        recommendation=recommendation,
    )


def _make_strategy_info() -> dict:
    return {"name": "TestStrategy", "description": "Synthetic strategy for unit tests"}


class TestPermutationSummaryLabeling:
    def setup_method(self):
        self.generator = PermutationReportGenerator()

    def test_statistic_label_includes_metric_name(self):
        results = _make_permutation_results(observed_metric_name="sharpe_ratio")
        summary = self.generator._create_permutation_summary(results)
        assert "sharpe_ratio" in summary["statistic_label"]
        assert "Phase 1" in summary["statistic_label"]

    def test_statistic_label_falls_back_without_metric_name(self):
        results = _make_permutation_results(observed_metric_name=None)
        summary = self.generator._create_permutation_summary(results)
        assert summary["statistic_label"] == "Observed Test Statistic"

    def test_threshold_caption_mentions_min_trades_and_filtered_counts(self):
        results = _make_permutation_results(
            min_trades_threshold=15, n_filtered_param_sets=7, iterations_fully_filtered=2
        )
        summary = self.generator._create_permutation_summary(results)
        caption = summary["threshold_caption"]
        assert "15" in caption
        assert "7" in caption
        assert "2" in caption

    def test_threshold_caption_none_when_legacy_instance(self):
        results = _make_permutation_results(min_trades_threshold=None)
        summary = self.generator._create_permutation_summary(results)
        assert summary["threshold_caption"] is None


class TestPermutationSummaryNonFiniteStatistic:
    def setup_method(self):
        self.generator = PermutationReportGenerator()

    def test_non_finite_statistic_display(self):
        results = _make_permutation_results(test_statistic=float("-inf"))
        summary = self.generator._create_permutation_summary(results)
        assert summary["test_statistic_finite"] is False
        assert summary["test_statistic_display"] == "Not measurable (-inf)"
        assert summary["test_statistic_display"] != "-inf"

    def test_finite_statistic_display_unaffected(self):
        results = _make_permutation_results(test_statistic=1.4567)
        summary = self.generator._create_permutation_summary(results)
        assert summary["test_statistic_finite"] is True
        assert summary["test_statistic_display"] == "1.4567"

    def test_verdict_interpretation_does_not_leak_raw_inf(self):
        results = _make_permutation_results(test_statistic=float("-inf"), is_significant=False)
        verdict = self.generator._create_significance_verdict(results)
        assert "-inf" not in verdict["interpretation"] or "not measurable" in verdict["interpretation"].lower()

    def test_effect_size_display_na_when_non_finite(self):
        results = _make_permutation_results(test_statistic=float("-inf"), effect_size=float("-inf"))
        summary = self.generator._create_permutation_summary(results)
        assert summary["effect_size_finite"] is False
        assert summary["effect_size_display"] == "N/A"

    def test_effect_size_display_na_when_statistic_non_finite_but_effect_size_finite(self):
        """F2 regression: a finite effect_size next to a non-finite test_statistic
        must still show "N/A" — never a misleading "0.0000" next to
        "Observed Test Statistic: Not measurable (-inf)"."""
        results = _make_permutation_results(test_statistic=float("-inf"), effect_size=0.0)
        summary = self.generator._create_permutation_summary(results)
        assert summary["test_statistic_finite"] is False
        assert summary["effect_size_finite"] is False
        assert summary["effect_size_display"] == "N/A"
        assert summary["effect_size_display"] != "0.0000"


class TestPermutationReportHtmlOutput:
    def setup_method(self):
        self.generator = PermutationReportGenerator()

    def test_finite_case_html_has_no_leftover_raw_inf(self, tmp_path):
        results = _make_permutation_results()
        output_path = tmp_path / "phase2_report.html"
        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")
        assert "-inf" not in html

    def test_non_finite_case_shows_not_measurable_with_context_not_bare_inf(self, tmp_path):
        """The -inf value is shown, but only inside the "Not measurable (-inf)"
        context — never as a bare, unexplained "-inf" token (the original bug)."""
        results = _make_permutation_results(test_statistic=float("-inf"), effect_size=float("-inf"))
        output_path = tmp_path / "phase2_report.html"
        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert "Not measurable (-inf)" in html
        # Effect size (also non-finite) must render as N/A, not "-inf"
        assert "Not computable" in html

    def test_not_computable_effect_size_section_has_single_line(self, tmp_path):
        results = _make_permutation_results(test_statistic=float("-inf"), effect_size=float("-inf"))
        output_path = tmp_path / "phase2_report.html"
        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert "Not computable" in html
        # The raw sentinel string must never leak verbatim into the rendered page
        assert "NOT_COMPUTABLE" not in html

    def test_threshold_fields_appear_in_report(self, tmp_path):
        results = _make_permutation_results(
            min_trades_threshold=12, n_filtered_param_sets=4, iterations_fully_filtered=1
        )
        output_path = tmp_path / "phase2_report.html"
        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert "12" in html
        assert "4" in html

    def test_metric_name_label_appears_in_report(self, tmp_path):
        results = _make_permutation_results(observed_metric_name="romad")
        output_path = tmp_path / "phase2_report.html"
        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert "romad" in html
        assert "Phase 1" in html
