"""
Phase 4 WF Permutation Report Generator Tests

TDD tests for WFPermutationReportGenerator: verifies that the generator
produces a valid HTML file with the expected structural elements and
renders real data from WalkForwardPermutationResults.
"""

import tempfile
from pathlib import Path

import numpy as np

from src.core.result_types.tester_results import (
    AggregateAnalysis,
    PermutationInterpretation,
    PermutationPeriodResult,
    WalkForwardPermutationResults,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from src.visualization.generators.phase_generators.wf_permutation_report_generator import WFPermutationReportGenerator


def _make_wf_results(n_periods: int = 3) -> WalkForwardResults:
    """Build a minimal WalkForwardResults for embedding in WalkForwardPermutationResults."""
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
        recommendation="PASS",
    )


def _make_permutation_period(period: int, p_value: float, significant: bool) -> PermutationPeriodResult:
    np.random.seed(period)
    permuted = list(np.random.normal(0.02, 0.05, 100))
    return PermutationPeriodResult(
        period=period,
        original_oos_performance=0.08 if significant else -0.01,
        permuted_performances=permuted,
        permuted_mean=float(np.mean(permuted)),
        permuted_std=float(np.std(permuted)),
        p_value=p_value,
        effect_size=(0.08 - float(np.mean(permuted))) / float(np.std(permuted)) if significant else -0.1,
        is_significant=significant,
        n_permutations=100,
        failed_permutations=0,
    )


def _make_aggregate(n_periods: int = 3, sig_periods: int = 2) -> AggregateAnalysis:
    return AggregateAnalysis(
        total_periods_tested=n_periods,
        significant_periods=sig_periods,
        significance_rate=sig_periods / n_periods,
        mean_p_value=0.035,
        corrected_p_values=[0.035, 0.04, 0.08],
        recommendation="PASS",
        alpha_level=0.05,
        n_permutations_per_period=100,
    )


def _make_interpretation(robust: bool = True) -> PermutationInterpretation:
    return PermutationInterpretation(
        recommendation="PASS" if robust else "FAIL",
        interpretation="Robust performance across walk-forward periods" if robust else "Insufficient robustness",
        robustness_score=0.75 if robust else 0.25,
        statistical_confidence=0.97 if robust else 0.40,
    )


def _make_results(robust: bool = True) -> WalkForwardPermutationResults:
    n_periods = 3
    sig_periods = 2 if robust else 1
    perm_periods = [
        _make_permutation_period(1, 0.03, True),
        _make_permutation_period(2, 0.04, True),
        _make_permutation_period(3, 0.12, False),
    ]
    return WalkForwardPermutationResults(
        original_walk_forward=_make_wf_results(n_periods),
        permutation_results=perm_periods,
        aggregate_analysis=_make_aggregate(n_periods, sig_periods),
        interpretation=_make_interpretation(robust),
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
        self.results = _make_results(robust=True)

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
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "phase4_report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            assert len(content) > 500

    # ------------------------------------------------------------------
    # 2. Template inheritance / HTML structure
    # ------------------------------------------------------------------

    def test_report_contains_html_structure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "phase4_report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            assert "<!DOCTYPE html>" in content
            assert "<html" in content
            assert "</html>" in content

    def test_report_contains_phase_number(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            assert "4" in content  # Phase number 4 appears

    def test_report_contains_strategy_name(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            assert "TestStrategy" in content

    # ------------------------------------------------------------------
    # 3. Real data rendering — aggregate analysis
    # ------------------------------------------------------------------

    def test_report_contains_significance_rate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            # significance_rate=2/3≈0.667 → should appear as "66.67" or similar
            assert "66.67" in content or "66.7" in content or "67%" in content or "0.67" in content

    def test_report_contains_mean_p_value(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            # mean_p_value=0.035 should appear somewhere
            assert "0.035" in content

    def test_report_contains_alpha_level(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            assert "0.05" in content

    def test_report_contains_recommendation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            assert "PASS" in content

    def test_report_contains_is_robust_verdict(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            # aggregate_analysis.is_robust should be rendered as ROBUST or similar
            assert "ROBUST" in content or "robust" in content.lower()

    # ------------------------------------------------------------------
    # 4. Per-period p-values (corrected vs raw)
    # ------------------------------------------------------------------

    def test_report_contains_per_period_p_values(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            # Period 1 p-value=0.03, period 2 p-value=0.04
            assert "0.03" in content
            assert "0.04" in content

    def test_report_contains_corrected_p_values(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            # Corrected p-values: [0.035, 0.04, 0.08]
            # At least one corrected p-value not equal to raw must appear
            # 0.035 or 0.08 are corrected values distinct from raw
            assert "corrected" in content.lower() or "0.08" in content

    # ------------------------------------------------------------------
    # 5. Charts embedded
    # ------------------------------------------------------------------

    def test_report_contains_plotly_chart(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            # Plotly charts are embedded as div + script
            assert "plotly" in content.lower() or "Plotly" in content

    # ------------------------------------------------------------------
    # 6. Interpretation section
    # ------------------------------------------------------------------

    def test_report_contains_interpretation_text(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            # interpretation.recommendation = "PASS" and interpretation text
            assert "PASS" in content

    def test_report_contains_robustness_score(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            # robustness_score=0.75 → "0.75" or "75%"
            assert "0.75" in content or "75" in content

    # ------------------------------------------------------------------
    # 7. FAIL path — non-robust strategy
    # ------------------------------------------------------------------

    def test_report_shows_fail_for_non_robust_strategy(self):
        failing_results = _make_results(robust=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report_fail.html"
            self.generator.generate_phase_report(
                wf_permutation_results=failing_results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            assert "FAIL" in content

    # ------------------------------------------------------------------
    # 8. Dict-based permutation_results (layer produces dicts, not dataclasses)
    # ------------------------------------------------------------------

    def test_report_handles_dict_permutation_results(self):
        """Layer 4 stores permutation_results as List[Dict] not List[PermutationPeriodResult].
        The generator must handle both without crashing."""
        dict_results = WalkForwardPermutationResults(
            original_walk_forward=_make_wf_results(),
            permutation_results=[
                {
                    "period": 1,
                    "original_oos_performance": 0.08,
                    "permuted_performances": list(np.random.normal(0.02, 0.05, 100)),
                    "permuted_mean": 0.02,
                    "permuted_std": 0.05,
                    "p_value": 0.03,
                    "effect_size": 1.2,
                    "is_significant": True,
                    "n_permutations": 100,
                    "failed_permutations": 0,
                }
            ],
            aggregate_analysis=_make_aggregate(1, 1),
            interpretation=_make_interpretation(True),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report_dict.html"
            result_path = self.generator.generate_phase_report(
                wf_permutation_results=dict_results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            assert result_path.exists()
            content = out.read_text(encoding="utf-8")
            assert len(content) > 500

    # ------------------------------------------------------------------
    # 9. Significant-period count rendered
    # ------------------------------------------------------------------

    def test_report_contains_significant_period_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report.html"
            self.generator.generate_phase_report(
                wf_permutation_results=self.results,
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            # significant_periods=2, total=3 → "2" and "3" appear
            assert "2" in content
            assert "3" in content

    # ------------------------------------------------------------------
    # 10. Refused windows (Judgment Day round 2) — a window with NO p-value
    # ------------------------------------------------------------------

    def test_report_is_produced_when_a_window_carries_no_p_value(self):
        """Layer 4 refuses a window (autocorrelation pre-flight, replicate
        attrition, degenerate null) by reporting `p_value=None`. Both chart
        builders met that None unguarded — the bar chart's axis range compared
        None against a float inside `max()`, and the scatter compared
        `None < alpha` — so the whole report was lost for that run.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report_refused.html"
            result_path = self.generator.generate_phase_report(
                wf_permutation_results=_make_results_with_a_refused_window(),
                output_path=out,
                strategy_info=self.strategy_info,
            )
            assert result_path.exists(), "no HTML was produced for a run containing a refused window"
            content = out.read_text(encoding="utf-8")
            assert len(content) > 500

    def test_a_refused_window_is_rendered_as_its_own_category(self):
        """Not silently dropped: the reader has to be able to tell a window that
        was never tested from one that was tested and came out non-significant.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report_refused.html"
            self.generator.generate_phase_report(
                wf_permutation_results=_make_results_with_a_refused_window(),
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            assert "Refused (not validatable)" in content

    # ------------------------------------------------------------------
    # 11. The correction legend tells the truth (Judgment Day round 2)
    # ------------------------------------------------------------------

    def test_pooled_mode_does_not_promise_benjamini_hochberg(self):
        """In pooled aggregation the layer runs NO multiplicity correction, so
        every window carries `corrected_p_value=None`. The report claimed
        Benjamini-Hochberg unconditionally — in the legend, in the column tag
        and in the footer.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report_pooled.html"
            self.generator.generate_phase_report(
                wf_permutation_results=_make_pooled_mode_results(),
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            assert "No Multiple Testing Correction" in content
            assert "Benjamini-Hochberg" not in content, (
                "the report still promises a correction procedure that was never run"
            )

    def test_fdr_mode_still_names_the_procedure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report_fdr.html"
            self.generator.generate_phase_report(
                wf_permutation_results=_make_results_with_a_refused_window(),
                output_path=out,
                strategy_info=self.strategy_info,
            )
            content = out.read_text(encoding="utf-8")
            assert "Benjamini-Hochberg" in content

    def test_the_refused_window_keeps_its_row_in_the_period_table(self):
        rows = self.generator._build_period_table(_refused_and_scored_records(), [0.03, 0.06])
        assert [row["period"] for row in rows] == [1, 2, 3]
        refused = rows[1]
        assert refused["is_refused"] is True
        assert refused["raw_p_value_fmt"] == "N/A"
        assert refused["corrected_p_value_fmt"] == "N/A"
        assert rows[0]["is_refused"] is False


def _refused_and_scored_records() -> list:
    """Three windows in the shape Layer 4 actually produces, the middle one
    refused (it carries `p_value=None` and no corrected value at all)."""
    np.random.seed(11)
    permuted = list(np.random.normal(0.02, 0.05, 20))
    scored = {
        "original_oos_performance": 0.08,
        "permuted_performances": permuted,
        "permuted_mean": float(np.mean(permuted)),
        "permuted_std": float(np.std(permuted)),
        "effect_size": 1.2,
        "n_permutations": 20,
        "failed_permutations": 0,
    }
    return [
        {"period": 1, "p_value": 0.03, "corrected_p_value": 0.03, "is_significant": True, **scored},
        {
            "period": 2,
            "p_value": None,
            "corrected_p_value": None,
            "is_significant": False,
            "original_oos_performance": 0.01,
            "permuted_performances": [float("nan")] * 20,
            "permuted_mean": float("nan"),
            "permuted_std": float("nan"),
            "effect_size": 0.0,
            "n_permutations": 20,
            "failed_permutations": 0,
        },
        {"period": 3, "p_value": 0.06, "corrected_p_value": 0.06, "is_significant": False, **scored},
    ]


def _make_pooled_mode_results() -> WalkForwardPermutationResults:
    """What pooled aggregation produces: raw p-values, and `corrected_p_value`
    left None on every window because no correction was ever computed."""
    records = [record for record in _refused_and_scored_records() if record["p_value"] is not None]
    for record in records:
        record["corrected_p_value"] = None
    aggregate = AggregateAnalysis(
        total_periods_tested=len(records),
        significant_periods=1,
        significance_rate=0.5,
        mean_p_value=0.045,
        corrected_p_values=[record["p_value"] for record in records],
        recommendation="PASS",
        alpha_level=0.05,
        n_permutations_per_period=20,
    )
    return WalkForwardPermutationResults(
        original_walk_forward=_make_wf_results(len(records)),
        permutation_results=records,
        aggregate_analysis=aggregate,
        interpretation=_make_interpretation(True),
    )


def _make_results_with_a_refused_window() -> WalkForwardPermutationResults:
    records = _refused_and_scored_records()
    aggregate = AggregateAnalysis(
        total_periods_tested=2,
        significant_periods=1,
        significance_rate=0.5,
        mean_p_value=0.045,
        corrected_p_values=[0.03, 0.06],
        recommendation="FAIL",
        alpha_level=0.05,
        n_permutations_per_period=20,
    )
    return WalkForwardPermutationResults(
        original_walk_forward=_make_wf_results(3),
        permutation_results=records,
        aggregate_analysis=aggregate,
        interpretation=_make_interpretation(False),
    )
