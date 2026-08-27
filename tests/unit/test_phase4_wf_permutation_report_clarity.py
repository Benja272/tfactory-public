"""
Tests for Phase 4 WF Permutation Report clarity fixes.

Covers: `_build_period_table`'s bare f"{val:.4f}" formatting leaked "-inf"/"nan"
into the rendered HTML with no guard. It must render "N/A" for non-finite
values instead — a report that prints "-inf" as a number is telling the reader
something false about a measurement it does not have.

Re-posed by P4b: the raw and corrected p-value columns are deleted with the
per-window gate, so the guarded fields are the descriptive ones (observed
performance, the null's mean and spread, the effect size, and the window's
contribution to the pooled total). The formatting claim itself is unchanged.
"""

from conftest import make_pooled_verdict

from src.core.validation.results.wf_permutation_results import WindowRefusalReason
from src.visualization.generators.phase_generators.wf_permutation_report_generator import (
    WFPermutationReportGenerator,
)

_FORMATTED_FIELDS = (
    "effect_size_fmt",
    "oos_perf_fmt",
    "permuted_mean_fmt",
    "permuted_std_fmt",
    "contribution_fmt",
)


def _record(**overrides) -> dict:
    """One window record in the shape Layer 4's `_period_report` produces."""
    record = {
        "period": 1,
        "original_oos_performance": 0.05,
        "permuted_mean": 0.01,
        "permuted_std": 0.02,
        "effect_size": 0.72,
        "contribution": 0.0617,
        "observed_total_return": 0.0617,
        "refusal_reason": None,
        "autocorr_tier": "proceed",
        "n_permutations": 100,
        "n_valid_permutations": 100,
        "failed_permutations": 0,
    }
    record.update(overrides)
    return record


class TestBuildPeriodTableFiniteGuards:
    def setup_method(self):
        self.generator = WFPermutationReportGenerator()

    def test_non_finite_effect_size_renders_na(self):
        rows = self.generator._build_period_table([_record(effect_size=float("-inf"))])
        assert rows[0]["effect_size_fmt"] == "N/A"

    def test_non_finite_oos_performance_renders_na(self):
        rows = self.generator._build_period_table([_record(original_oos_performance=float("nan"))])
        assert rows[0]["oos_perf_fmt"] == "N/A"

    def test_non_finite_permuted_mean_renders_na(self):
        rows = self.generator._build_period_table([_record(permuted_mean=float("inf"))])
        assert rows[0]["permuted_mean_fmt"] == "N/A"

    def test_a_refused_window_renders_na_across_the_row(self):
        """A refused window has no null at all, so every derived number on its
        row is non-finite. None of them may print as "nan".
        """
        rows = self.generator._build_period_table(
            [
                _record(
                    refusal_reason=WindowRefusalReason.AUTOCORRELATION_PREFLIGHT,
                    permuted_mean=float("nan"),
                    permuted_std=float("nan"),
                    effect_size=float("nan"),
                    observed_total_return=float("nan"),
                    n_valid_permutations=0,
                )
            ]
        )
        assert rows[0]["is_refused"] is True
        assert rows[0]["permuted_mean_fmt"] == "N/A"
        assert rows[0]["permuted_std_fmt"] == "N/A"
        assert rows[0]["effect_size_fmt"] == "N/A"

    def test_finite_values_still_format_normally(self):
        rows = self.generator._build_period_table([_record()])
        assert rows[0]["effect_size_fmt"] == "0.7200"
        assert rows[0]["oos_perf_fmt"] == "0.0500"
        assert rows[0]["permuted_mean_fmt"] == "0.0100"
        assert rows[0]["permuted_std_fmt"] == "0.0200"
        assert rows[0]["contribution_fmt"] == "0.0617"

    def test_period_table_with_non_finite_values_never_leaks_raw_inf_string(self):
        rows = self.generator._build_period_table(
            [
                _record(
                    effect_size=float("-inf"),
                    original_oos_performance=float("-inf"),
                    observed_total_return=float("nan"),
                )
            ]
        )
        for key in _FORMATTED_FIELDS:
            assert "-inf" not in rows[0][key]
            assert "inf" not in rows[0][key].lower() or rows[0][key] == "N/A"
            assert "nan" not in rows[0][key].lower()


class TestVerdictSummaryFiniteGuards:
    """The pooled verdict's own numbers get the same treatment.

    `p_value` is legitimately `None` on a NOT_VALIDATABLE verdict, and
    `descriptive_profit_factor` is legitimately `inf` on a stream that never
    lost. Both must reach the template as "N/A" rather than as a literal.
    """

    def setup_method(self):
        self.generator = WFPermutationReportGenerator()

    def test_a_missing_pooled_verdict_is_reported_as_unavailable(self):
        summary = self.generator._build_verdict_summary(None)
        assert summary == {"available": False}

    def test_a_none_p_value_renders_na(self):
        from src.core.validation.results.wf_permutation_results import PooledRefusalReason, PooledVerdict

        verdict = make_pooled_verdict(
            verdict=PooledVerdict.NOT_VALIDATABLE,
            p_value=None,
            refusal_reason=PooledRefusalReason.INSUFFICIENT_GRANULARITY,
        )
        summary = self.generator._build_verdict_summary(verdict)
        assert summary["p_value_fmt"] == "N/A"
        assert summary["refusal_reason"] == "insufficient granularity"

    def test_an_infinite_profit_factor_renders_na(self):
        import dataclasses

        verdict = dataclasses.replace(make_pooled_verdict(), descriptive_profit_factor=float("inf"))
        summary = self.generator._build_verdict_summary(verdict)
        assert summary["descriptive_profit_factor_fmt"] == "N/A"
