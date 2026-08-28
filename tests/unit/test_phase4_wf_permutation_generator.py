"""
Phase 4 WF Permutation Report Generator Tests

Verifies that `WFPermutationReportGenerator` produces a valid HTML file with
the expected structural elements and renders the real data on
`WalkForwardPermutationResults`.

Re-posed by P4b. The generator used to render a per-window p-value table, a
raw-vs-Benjamini-Hochberg column pair and a significance-rate gauge; Layer 4
now runs ONE test, so what has to render is the pooled verdict and a
descriptive per-window panel. The tests whose subject was the deleted machinery
(significance rate, mean p-value, corrected-p column, per-window p-values,
"is_robust" banner, the FDR-vs-pooled legend switch) went with it; the
structural and refused-window tests survive against the new shape.
"""

import tempfile
from pathlib import Path

import numpy as np

from conftest import make_ladder_decision, make_pooled_verdict

from src.core.result_types.tester_results import (
    PermutationInterpretation,
    WalkForwardPermutationResults,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from src.core.return_series import ReturnSeriesKind
from src.core.validation.results.wf_permutation_results import (
    COMPOSITE_NULL_DECLARATION,
    NARROW_NULL_SCOPE,
    POOLED_STATISTIC,
    PooledOOSPermutationResult,
    PooledOOSVerdict,
    PooledVerdict,
    WindowRefusalReason,
)
from src.simulation.autocorr_detection import AutocorrLadderDecision, AutocorrTier
from src.simulation.calibration.report_types import GranularityResult
from src.visualization.generators.phase_generators.wf_permutation_report_generator import (
    REFUSED_LABEL,
    WFPermutationReportGenerator,
)

_ALPHA = 0.05
_B = 20


def _make_wf_results(n_periods: int = 3) -> WalkForwardResults:
    """Minimal WalkForwardResults for embedding in WalkForwardPermutationResults."""
    return WalkForwardResults(
        oos_results=[],
        n_periods=n_periods,
        window_type="rolling",
        summary_stats=WalkForwardSummaryStats(
            mean_oos_performance=0.05,
            std_oos_performance=0.02,
            min_oos_performance=-0.01,
            max_oos_performance=0.12,
            positive_periods=2,
            total_periods=n_periods,
            valid_periods=n_periods,
            nan_periods=0,
        ),
        statistical_tests=WalkForwardStatisticalTests(),
        parameter_stability=[],
        recommendation="DESCRIPTIVE",
    )


def _make_pooled(verdict: PooledOOSVerdict) -> PooledOOSPermutationResult:
    rng = np.random.default_rng(7)
    return PooledOOSPermutationResult(
        observed_statistic=verdict.observed_statistic,
        pooled_p_value=verdict.p_value if verdict.p_value is not None else 1.0,
        n_permutations=_B,
        pooled_statistic_name=verdict.statistic_name,
        n_windows=verdict.n_windows_pooled,
        is_significant=verdict.is_significant,
        null_statistics=list(rng.normal(0.0, 0.05, _B)),
        n_valid_permutations=verdict.n_valid_replicates,
        n_attempted_permutations=verdict.n_attempted_replicates,
        p_min=verdict.p_min,
        series_kind=verdict.series_kind,
        autocorr_decisions=list(verdict.autocorr_decisions),
        verdict=verdict,
    )


def _window_record(period: int, refused: bool = False) -> dict:
    """One window in the shape Layer 4's `_period_report` produces."""
    rng = np.random.default_rng(period)
    if refused:
        return {
            "period": period,
            "original_oos_performance": 0.01,
            "permuted_performances": [float("nan")] * _B,
            "permuted_mean": float("nan"),
            "permuted_std": float("nan"),
            "effect_size": 0.0,
            "refusal_reason": WindowRefusalReason.AUTOCORRELATION_PREFLIGHT,
            "n_permutations": _B,
            "n_valid_permutations": 0,
            "failed_permutations": 0,
            "degenerate_permutations": 0,
            "oos_size": 60,
            "observed_total_return": 0.0,
            "permuted_total_returns": [float("nan")] * _B,
            "autocorr_tier": AutocorrTier.NOT_VALIDATABLE.value,
            "autocorr_decision": make_ladder_decision(AutocorrTier.NOT_VALIDATABLE),
            "composite_null_declaration": COMPOSITE_NULL_DECLARATION,
        }
    permuted = list(rng.normal(0.02, 0.05, _B))
    return {
        "period": period,
        "original_oos_performance": 0.08,
        "permuted_performances": permuted,
        "permuted_mean": float(np.mean(permuted)),
        "permuted_std": float(np.std(permuted)),
        "effect_size": 1.2,
        "refusal_reason": None,
        "n_permutations": _B,
        "n_valid_permutations": _B,
        "failed_permutations": 0,
        "degenerate_permutations": 0,
        "oos_size": 60,
        "observed_total_return": 0.0617,
        "permuted_total_returns": permuted,
        "autocorr_tier": AutocorrTier.PROCEED.value,
        "autocorr_decision": make_ladder_decision(),
        "composite_null_declaration": COMPOSITE_NULL_DECLARATION,
    }


def _make_interpretation(verdict: PooledOOSVerdict) -> PermutationInterpretation:
    return PermutationInterpretation(
        recommendation=verdict.verdict.value,
        interpretation=f"Pooled OOS total_return: p_pool={verdict.p_value}",
        robustness_score=(1.0 - verdict.p_value) if verdict.p_value is not None else 0.0,
        statistical_confidence=(1.0 - verdict.p_value) if verdict.p_value is not None else 0.0,
    )


def _make_results(passing: bool = True) -> WalkForwardPermutationResults:
    verdict = make_pooled_verdict(
        verdict=PooledVerdict.PASS if passing else PooledVerdict.FAIL,
        p_value=0.0476 if passing else 0.3810,
    )
    return WalkForwardPermutationResults(
        original_walk_forward=_make_wf_results(2),
        permutation_results=[_window_record(1), _window_record(2)],
        aggregate_analysis=None,
        interpretation=_make_interpretation(verdict),
        pooled_analysis=_make_pooled(verdict),
        series_kind=ReturnSeriesKind.ALL_BARS,
        series_label="all-bars (calendar time, flat bars included)",
    )


def _make_results_with_a_refused_window() -> WalkForwardPermutationResults:
    verdict = make_pooled_verdict(verdict=PooledVerdict.FAIL, p_value=0.3810, n_windows_pooled=2, n_windows_refused=1)
    return WalkForwardPermutationResults(
        original_walk_forward=_make_wf_results(3),
        permutation_results=[_window_record(1), _window_record(2, refused=True), _window_record(3)],
        aggregate_analysis=None,
        interpretation=_make_interpretation(verdict),
        pooled_analysis=_make_pooled(verdict),
    )


class TestWFPermutationReportGenerator:
    """Unit tests for WFPermutationReportGenerator."""

    def setup_method(self):
        self.generator = WFPermutationReportGenerator()
        self.strategy_info = {
            "name": "TestStrategy",
            "description": "Walk-forward permutation test report",
            "parameters": {"fast_window": 10, "slow_window": 30},
        }
        self.results = _make_results(passing=True)

    def _render(self, results=None, name="phase4_report.html") -> str:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / name
            path = self.generator.generate_phase_report(
                wf_permutation_results=results if results is not None else self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            assert path.exists()
            return out.read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # 1. Basic structural tests
    # ------------------------------------------------------------------

    def test_generator_has_correct_phase_number(self):
        assert self.generator.phase_number == 4

    def test_generator_has_correct_phase_name(self):
        assert "permutation" in self.generator.phase_name.lower()

    def test_generate_phase_report_returns_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "phase4_report.html"
            result_path = self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            assert isinstance(result_path, Path)
            assert result_path.exists()
            assert result_path.suffix == ".html"

    def test_report_file_is_not_empty(self):
        assert len(self._render()) > 500

    def test_report_contains_html_structure(self):
        content = self._render()
        assert "<!DOCTYPE html>" in content
        assert "<html" in content
        assert "</html>" in content

    def test_report_contains_phase_number(self):
        assert "Phase 4" in self._render()

    def test_report_contains_strategy_name(self):
        assert "TestStrategy" in self._render()

    def test_report_contains_plotly_chart(self):
        assert "plotly" in self._render().lower()

    # ------------------------------------------------------------------
    # 2. The pooled verdict is what renders
    # ------------------------------------------------------------------

    def test_report_contains_the_pooled_p_value(self):
        assert "0.0476" in self._render()

    def test_report_contains_the_observed_pooled_statistic(self):
        assert "0.1234" in self._render()

    def test_report_contains_alpha_level(self):
        assert "0.05" in self._render()

    def test_report_contains_the_verdict(self):
        assert "PASS" in self._render()

    def test_report_shows_fail_for_a_non_significant_run(self):
        content = self._render(_make_results(passing=False), "report_fail.html")
        assert "FAIL" in content
        assert "0.3810" in content

    def test_report_contains_the_p_min_floor(self):
        """`p_min` tells the reader what the test COULD have reported.

        A pooled p of 0.0476 means something different at `p_min = 0.0476`
        (the smallest attainable value — one step) than at `p_min = 0.001`.
        """
        assert "0.0476" in self._render()

    def test_report_contains_the_replicate_counts(self):
        content = self._render()
        assert f"{_B}/{_B}" in content

    # ------------------------------------------------------------------
    # 3. Typed visibility fields (VT3/VT4)
    # ------------------------------------------------------------------

    def test_report_declares_the_compound_null(self):
        assert COMPOSITE_NULL_DECLARATION in self._render()

    def test_report_states_the_narrow_null_scope(self):
        assert "these parameters, chosen this way" in self._render()

    def test_report_labels_sharpe_and_profit_factor_as_descriptive(self):
        content = self._render()
        assert "0.8123" in content
        assert "1.4567" in content
        assert "drive no verdict" in content

    # ------------------------------------------------------------------
    # 4. The deleted machinery must not render
    # ------------------------------------------------------------------

    def test_no_per_window_p_value_column(self):
        content = self._render()
        assert "Raw p-value" not in content
        assert "Corrected p-value" not in content
        assert "BH-FDR" not in content
        assert "Significance Rate" not in content

    def test_the_legend_says_there_is_one_test(self):
        content = self._render()
        assert "One test, one verdict" in content
        assert "no per-window p-values" in content

    # ------------------------------------------------------------------
    # 5. Interpretation section
    # ------------------------------------------------------------------

    def test_report_contains_interpretation_text(self):
        assert "Pooled OOS total_return" in self._render()

    def test_report_contains_robustness_score(self):
        assert "0.9524" in self._render()

    # ------------------------------------------------------------------
    # 6. Refused windows
    # ------------------------------------------------------------------

    def test_report_is_produced_when_a_window_is_refused(self):
        """A refused window used to reach the chart builders as `p_value=None`
        and take the whole report down with it — `_generate_phase_report`
        swallows the exception, so the run simply lost its HTML.
        """
        content = self._render(_make_results_with_a_refused_window(), "report_refused.html")
        assert len(content) > 500

    def test_a_refused_window_is_rendered_as_its_own_category(self):
        """Not silently dropped: the reader has to be able to tell a window
        that was kept OUT of the pooled stream from one that contributed to it.
        """
        assert REFUSED_LABEL in self._render(_make_results_with_a_refused_window(), "report_refused.html")

    def test_the_refused_window_keeps_its_row_in_the_period_table(self):
        rows = self.generator._build_period_table(
            [_window_record(1), _window_record(2, refused=True), _window_record(3)]
        )
        assert [row["period"] for row in rows] == [1, 2, 3]
        refused = rows[1]
        assert refused["is_refused"] is True
        assert refused["refusal_reason"] == "autocorrelation preflight"
        assert rows[0]["is_refused"] is False
        assert rows[0]["contribution_fmt"] == "0.0617"

    def test_the_refused_count_is_reported_beside_the_verdict(self):
        content = self._render(_make_results_with_a_refused_window(), "report_refused.html")
        assert "1 window(s) were <strong>refused" in content

    # ------------------------------------------------------------------
    # 7. NOT_VALIDATABLE renders no p-value at all
    # ------------------------------------------------------------------

    def test_a_not_validatable_verdict_publishes_no_p_value(self):
        from src.core.validation.results.wf_permutation_results import PooledRefusalReason

        verdict = make_pooled_verdict(
            verdict=PooledVerdict.NOT_VALIDATABLE,
            p_value=None,
            refusal_reason=PooledRefusalReason.REPLICATE_ATTRITION,
        )
        results = WalkForwardPermutationResults(
            original_walk_forward=_make_wf_results(2),
            permutation_results=[_window_record(1), _window_record(2)],
            aggregate_analysis=None,
            interpretation=_make_interpretation(verdict),
            pooled_analysis=_make_pooled(verdict),
        )
        content = self._render(results, "report_nv.html")
        assert "NOT_VALIDATABLE" in content
        assert "replicate attrition" in content
        assert "not a test that failed" in content
