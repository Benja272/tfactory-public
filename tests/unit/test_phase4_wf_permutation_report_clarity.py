"""
Tests for Phase 4 WF Permutation Report clarity fixes.

Covers: _build_period_table's bare f"{val:.4f}" formatting (5 fields) leaked
"-inf"/"nan" with no guard. Must render "N/A" for non-finite values instead.

Strict TDD: written before the generator fix.
"""

from src.visualization.generators.phase_generators.wf_permutation_report_generator import (
    WFPermutationReportGenerator,
)


class TestBuildPeriodTableFiniteGuards:
    def setup_method(self):
        self.generator = WFPermutationReportGenerator()

    def test_non_finite_effect_size_renders_na(self):
        periods = [
            {
                "period": 1,
                "p_value": 1.0,
                "is_significant": False,
                "effect_size": float("-inf"),
                "original_oos_performance": 0.02,
                "permuted_mean": 0.01,
                "n_permutations": 100,
                "failed_permutations": 0,
            }
        ]
        rows = self.generator._build_period_table(periods, corrected_p_values=[1.0])
        assert rows[0]["effect_size_fmt"] == "N/A"

    def test_non_finite_oos_performance_renders_na(self):
        periods = [
            {
                "period": 1,
                "p_value": 0.5,
                "is_significant": False,
                "effect_size": 0.1,
                "original_oos_performance": float("nan"),
                "permuted_mean": 0.01,
                "n_permutations": 100,
                "failed_permutations": 0,
            }
        ]
        rows = self.generator._build_period_table(periods, corrected_p_values=[0.5])
        assert rows[0]["oos_perf_fmt"] == "N/A"

    def test_non_finite_permuted_mean_renders_na(self):
        periods = [
            {
                "period": 1,
                "p_value": 0.5,
                "is_significant": False,
                "effect_size": 0.1,
                "original_oos_performance": 0.02,
                "permuted_mean": float("inf"),
                "n_permutations": 100,
                "failed_permutations": 0,
            }
        ]
        rows = self.generator._build_period_table(periods, corrected_p_values=[0.5])
        assert rows[0]["permuted_mean_fmt"] == "N/A"

    def test_non_finite_raw_and_corrected_p_value_render_na(self):
        periods = [
            {
                "period": 1,
                "p_value": float("nan"),
                "is_significant": False,
                "effect_size": 0.1,
                "original_oos_performance": 0.02,
                "permuted_mean": 0.01,
                "n_permutations": 100,
                "failed_permutations": 0,
            }
        ]
        rows = self.generator._build_period_table(periods, corrected_p_values=[float("nan")])
        assert rows[0]["raw_p_value_fmt"] == "N/A"
        assert rows[0]["corrected_p_value_fmt"] == "N/A"

    def test_finite_values_still_format_normally(self):
        periods = [
            {
                "period": 1,
                "p_value": 0.031,
                "is_significant": True,
                "effect_size": 0.72,
                "original_oos_performance": 0.05,
                "permuted_mean": 0.01,
                "n_permutations": 100,
                "failed_permutations": 0,
            }
        ]
        rows = self.generator._build_period_table(periods, corrected_p_values=[0.04])
        assert rows[0]["raw_p_value_fmt"] == "0.0310"
        assert rows[0]["corrected_p_value_fmt"] == "0.0400"
        assert rows[0]["effect_size_fmt"] == "0.7200"
        assert rows[0]["oos_perf_fmt"] == "0.0500"
        assert rows[0]["permuted_mean_fmt"] == "0.0100"

    def test_period_table_with_non_finite_values_never_leaks_raw_inf_string(self):
        periods = [
            {
                "period": 1,
                "p_value": 1.0,
                "is_significant": False,
                "effect_size": float("-inf"),
                "original_oos_performance": float("-inf"),
                "permuted_mean": 0.01,
                "n_permutations": 100,
                "failed_permutations": 0,
            }
        ]
        rows = self.generator._build_period_table(periods, corrected_p_values=[1.0])
        for key in ("raw_p_value_fmt", "corrected_p_value_fmt", "effect_size_fmt", "oos_perf_fmt", "permuted_mean_fmt"):
            assert "-inf" not in rows[0][key]
            assert "inf" not in rows[0][key].lower() or rows[0][key] == "N/A"
