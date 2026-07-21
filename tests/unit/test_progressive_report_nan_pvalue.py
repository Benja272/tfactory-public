"""
Tests for the progressive validation report's P-value line with a NaN p_value.

PermutationResults.p_value is NaN when the permutation null distribution is
degenerate (recommendation == "NOT_VALIDATABLE"). The progressive report's
raw `"%.6f"|format(...)` call must not leak "nan" — it must render "N/A".

Strict TDD: written before the template fix.
"""

from src.core.result_types.tester_results import PermutationResults
from src.visualization.generators.progressive_generator import ProgressiveValidationGenerator


def _make_not_validatable_results() -> PermutationResults:
    return PermutationResults(
        test_statistic=1.2,
        p_value=float("nan"),
        confidence_interval=(float("nan"), float("nan")),
        effect_size=0.0,
        is_significant=False,
        n_samples=200,
        method="in_sample_overfitting_test_full_shuffle",
        recommendation="NOT_VALIDATABLE",
    )


def _make_normal_results() -> PermutationResults:
    return PermutationResults(
        test_statistic=1.2,
        p_value=0.023,
        confidence_interval=(-0.2, 0.9),
        effect_size=0.5,
        is_significant=True,
        n_samples=200,
        method="in_sample_overfitting_test_full_shuffle",
        recommendation="PASS",
    )


class TestProgressiveReportNanPValue:
    def _make_generator(self, tmp_path):
        gen = ProgressiveValidationGenerator()
        strategy_info = {"name": "TestStrategy", "symbol": "TEST"}
        out = tmp_path / "progressive_validation.html"
        gen.initialize_progressive_report(out, strategy_info, layer_numbers=[2])
        return gen, out

    def test_nan_p_value_renders_as_na_not_nan(self, tmp_path):
        gen, out = self._make_generator(tmp_path)
        gen.update_layer_result(2, _make_not_validatable_results())

        html = out.read_text(encoding="utf-8")
        assert "nan" not in html.lower()
        assert "<strong>P-value:</strong> N/A" in html

    def test_finite_p_value_still_renders_normally(self, tmp_path):
        gen, out = self._make_generator(tmp_path)
        gen.update_layer_result(2, _make_normal_results())

        html = out.read_text(encoding="utf-8")
        assert "<strong>P-value:</strong> 0.023000" in html
