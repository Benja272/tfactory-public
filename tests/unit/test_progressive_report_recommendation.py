"""
Tests for the progressive validation report's Recommendation line.

Verifies that Phase 2's PermutationResults.recommendation (PASS/FAIL) renders
the same way Phases 3/5 already do, and that legacy instances with
recommendation=None do not render a broken/empty recommendation line.
"""

from src.core.result_types.tester_results import PermutationResults
from src.visualization.generators.progressive_generator import ProgressiveValidationGenerator


def _make_permutation_results(recommendation) -> PermutationResults:
    return PermutationResults(
        test_statistic=1.2,
        p_value=0.03,
        confidence_interval=(-0.2, 0.9),
        effect_size=0.5,
        is_significant=True,
        n_samples=200,
        method="in_sample_overfitting_test_full_shuffle",
        recommendation=recommendation,
    )


class TestProgressiveReportPhase2Recommendation:
    def _make_generator(self, tmp_path):
        gen = ProgressiveValidationGenerator()
        strategy_info = {"name": "TestStrategy", "symbol": "TEST"}
        out = tmp_path / "progressive_validation.html"
        gen.initialize_progressive_report(out, strategy_info, layer_numbers=[2])
        return gen, out

    def test_phase2_pass_recommendation_renders(self, tmp_path):
        gen, out = self._make_generator(tmp_path)
        gen.update_layer_result(2, _make_permutation_results("PASS"))

        html = out.read_text(encoding="utf-8")
        assert "<strong>Recommendation:</strong> PASS" in html

    def test_phase2_fail_recommendation_renders(self, tmp_path):
        gen, out = self._make_generator(tmp_path)
        gen.update_layer_result(2, _make_permutation_results("FAIL"))

        html = out.read_text(encoding="utf-8")
        assert "<strong>Recommendation:</strong> FAIL" in html

    def test_legacy_none_recommendation_does_not_crash_or_render(self, tmp_path):
        """A legacy PermutationResults instance with recommendation=None must
        not render a broken "Recommendation: None" line, and must not raise."""
        gen, out = self._make_generator(tmp_path)
        gen.update_layer_result(2, _make_permutation_results(None))

        html = out.read_text(encoding="utf-8")
        assert "Recommendation:</strong> None" not in html
