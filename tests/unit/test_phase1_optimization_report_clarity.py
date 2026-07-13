"""
Tests for Phase 1 Optimization Report clarity fixes.

Covers:
- adaptive_min_trades / best_n_trades kwargs threaded into template context
- non-finite best_metric_value (-inf) renders "Not measurable" instead of "-inf",
  with no contradictory green checkmark
- finite best_metric_value still shows the min-trades threshold caption
- optimizer method label derived from strategy_info['description'], not hardcoded

Strict TDD: written before the generator fix.
"""

from src.core.result_types.optimization_results import OptimizationResult
from src.visualization.generators.phase_generators.optimization_report_generator import (
    OptimizationReportGenerator,
)


def _make_optimization_result(
    best_metric_value: float = 1.25,
    n_evaluations: int = 40,
    n_filtered_by_min_trades: int = 0,
    objective_metric: str = "sharpe_ratio",
    optimization_success: bool = True,
) -> OptimizationResult:
    return OptimizationResult(
        best_params={"fast_window": 10, "slow_window": 30},
        best_metric_value=best_metric_value,
        best_signals=None,
        best_backtest_result=None,
        best_strategy_returns=None,
        optimization_success=optimization_success,
        n_evaluations=n_evaluations,
        objective_metric=objective_metric,
        error=None,
        n_filtered_by_min_trades=n_filtered_by_min_trades,
    )


def _make_strategy_info(description: str = "Phase 1 optimization using HybridBayesianOptimizer") -> dict:
    return {
        "name": "TestStrategy",
        "description": description,
        "parameters": {"fast_window": 10, "slow_window": 30},
        "signal_legend": {"1": "Buy", "-1": "Sell", "0": "Flat"},
        "allow_long": True,
        "allow_short": False,
    }


class TestOptimizationMethodLabel:
    """The optimizer method label must be derived, not hardcoded."""

    def setup_method(self):
        self.generator = OptimizationReportGenerator()

    def test_method_label_parses_optimizer_class_name(self):
        strategy_info = _make_strategy_info("Phase 1 optimization using HybridBayesianOptimizer")
        label = self.generator._resolve_optimization_method_label(strategy_info)
        assert label == "Hybrid Bayesian Optimizer"

    def test_method_label_parses_different_optimizer_class(self):
        strategy_info = _make_strategy_info("Phase 1 optimization using GridSearchOptimizer")
        label = self.generator._resolve_optimization_method_label(strategy_info)
        assert label == "Grid Search Optimizer"

    def test_method_label_falls_back_when_no_using_pattern(self):
        strategy_info = _make_strategy_info("Some custom description without the pattern")
        label = self.generator._resolve_optimization_method_label(strategy_info)
        assert label == "Some custom description without the pattern"

    def test_method_label_falls_back_when_no_description(self):
        strategy_info = {"name": "TestStrategy"}
        label = self.generator._resolve_optimization_method_label(strategy_info)
        assert label != ""
        assert "Hybrid Bayesian Optimization" not in label  # never a hardcoded guess


class TestOptimizationSummaryNonFinite:
    """best_metric_value == -inf must never leak as raw text and must not show success."""

    def setup_method(self):
        self.generator = OptimizationReportGenerator()

    def test_summary_marks_best_metric_not_finite(self):
        result = _make_optimization_result(best_metric_value=float("-inf"), n_evaluations=40)
        summary = self.generator._create_optimization_summary(
            result, _make_strategy_info(), adaptive_min_trades=10, best_n_trades=None
        )
        assert summary["best_metric_finite"] is False
        assert summary["best_metric_display"] == "Not measurable"

    def test_summary_not_measurable_caption_mentions_n_and_m(self):
        """The 'K of N' branch: some (but not all) combinations were filtered by
        the min-trades gate, and adaptive_min_trades is known."""
        result = _make_optimization_result(
            best_metric_value=float("-inf"),
            n_evaluations=40,
            n_filtered_by_min_trades=15,
            objective_metric="sharpe_ratio",
        )
        summary = self.generator._create_optimization_summary(
            result, _make_strategy_info(), adaptive_min_trades=10, best_n_trades=None
        )
        caption = summary["not_measurable_caption"]
        assert "40" in caption
        assert "15" in caption
        assert "10" in caption
        assert "-inf" not in caption
        assert "Sharpe" in caption or "sharpe" in caption.lower()

    def test_summary_not_measurable_caption_all_n_when_fully_filtered(self):
        """F5a: when every combination was filtered by the min-trades gate
        (n_filtered_by_min_trades == n_evaluations), the caption must start
        with "All {N}" rather than the misleading "0 of N" / "K of N" phrasing."""
        result = _make_optimization_result(
            best_metric_value=float("-inf"),
            n_evaluations=40,
            n_filtered_by_min_trades=40,
            objective_metric="sharpe_ratio",
        )
        summary = self.generator._create_optimization_summary(
            result, _make_strategy_info(), adaptive_min_trades=10, best_n_trades=None
        )
        caption = summary["not_measurable_caption"]
        assert caption.startswith("All 40")
        assert "-inf" not in caption

    def test_summary_not_measurable_caption_generic_fallback_when_nothing_filtered(self):
        """F5a: when n_filtered_by_min_trades == 0, the min-trades gate is NOT the
        explanation for the non-finite result — the caption must not blame it
        (no "0 of 40 ... produced fewer than 10 trades" wording) and must fall
        back to a generic, accurate statement instead."""
        result = _make_optimization_result(
            best_metric_value=float("-inf"),
            n_evaluations=40,
            n_filtered_by_min_trades=0,
            objective_metric="sharpe_ratio",
        )
        summary = self.generator._create_optimization_summary(
            result, _make_strategy_info(), adaptive_min_trades=10, best_n_trades=None
        )
        caption = summary["not_measurable_caption"]
        assert "40" in caption
        assert "-inf" not in caption
        assert "Sharpe" in caption or "sharpe" in caption.lower()
        assert "0 of 40" not in caption

    def test_summary_status_is_not_positive_when_non_finite(self):
        """Contradictory green checkmark next to a non-measurable score must not happen."""
        result = _make_optimization_result(best_metric_value=float("-inf"), optimization_success=True)
        summary = self.generator._create_optimization_summary(
            result, _make_strategy_info(), adaptive_min_trades=10, best_n_trades=None
        )
        assert summary["overall_status_class"] != "positive"
        assert summary["overall_status_icon"] != "✅"

    def test_summary_threshold_caption_absent_when_non_finite(self):
        result = _make_optimization_result(best_metric_value=float("-inf"))
        summary = self.generator._create_optimization_summary(
            result, _make_strategy_info(), adaptive_min_trades=10, best_n_trades=None
        )
        assert summary["threshold_caption"] is None


class TestOptimizationSummaryFinite:
    """When best_metric_value is finite, show the min-trades threshold context inline."""

    def setup_method(self):
        self.generator = OptimizationReportGenerator()

    def test_summary_status_positive_when_finite_and_success(self):
        result = _make_optimization_result(best_metric_value=1.5, optimization_success=True)
        summary = self.generator._create_optimization_summary(result, _make_strategy_info())
        assert summary["best_metric_finite"] is True
        assert summary["overall_status_class"] == "positive"
        assert summary["overall_status_icon"] == "✅"

    def test_summary_threshold_caption_shows_k_of_n(self):
        result = _make_optimization_result(best_metric_value=1.5, n_evaluations=40, n_filtered_by_min_trades=12)
        summary = self.generator._create_optimization_summary(
            result, _make_strategy_info(), adaptive_min_trades=10, best_n_trades=25
        )
        caption = summary["threshold_caption"]
        assert "10" in caption
        assert "12" in caption
        assert "40" in caption

    def test_threshold_caption_extended_with_best_n_trades(self):
        """F4: best_n_trades is threaded through but was never rendered — the
        threshold caption must extend to mention the best combination's trade count."""
        result = _make_optimization_result(best_metric_value=1.5, n_evaluations=40, n_filtered_by_min_trades=12)
        summary = self.generator._create_optimization_summary(
            result, _make_strategy_info(), adaptive_min_trades=10, best_n_trades=27
        )
        caption = summary["threshold_caption"]
        assert "best combination: 27 trades" in caption

    def test_threshold_caption_unchanged_when_best_n_trades_none(self):
        """F4: when best_n_trades is None, the caption must not mention it at all."""
        result = _make_optimization_result(best_metric_value=1.5, n_evaluations=40, n_filtered_by_min_trades=12)
        summary = self.generator._create_optimization_summary(
            result, _make_strategy_info(), adaptive_min_trades=10, best_n_trades=None
        )
        caption = summary["threshold_caption"]
        assert "best combination" not in caption


class TestOptimizationReportHtmlOutput:
    """End-to-end HTML rendering must never leak raw -inf and must be internally consistent."""

    def setup_method(self):
        self.generator = OptimizationReportGenerator()

    def test_non_finite_metric_html_has_no_raw_inf_leak(self, tmp_path):
        result = _make_optimization_result(best_metric_value=float("-inf"), n_evaluations=30)
        output_path = tmp_path / "phase1_report.html"

        path = self.generator.generate_phase_report(
            optimization_result=result,
            output_path=output_path,
            strategy_info=_make_strategy_info(),
            adaptive_min_trades=10,
            best_n_trades=None,
        )

        html = path.read_text(encoding="utf-8")
        assert "-inf" not in html
        assert "Not measurable" in html

    def test_non_finite_metric_html_does_not_pair_success_icon_with_score_card(self, tmp_path):
        """The specific reported bug: green checkmark next to an unmeasurable score."""
        result = _make_optimization_result(best_metric_value=float("-inf"), n_evaluations=30)
        output_path = tmp_path / "phase1_report.html"

        path = self.generator.generate_phase_report(
            optimization_result=result,
            output_path=output_path,
            strategy_info=_make_strategy_info(),
            adaptive_min_trades=10,
            best_n_trades=None,
        )

        html = path.read_text(encoding="utf-8")
        # The overall status icon must be the warning icon, not the success check
        assert "⚠️" in html

    def test_finite_metric_html_shows_threshold_line(self, tmp_path):
        result = _make_optimization_result(best_metric_value=1.75, n_evaluations=40, n_filtered_by_min_trades=5)
        output_path = tmp_path / "phase1_report.html"

        path = self.generator.generate_phase_report(
            optimization_result=result,
            output_path=output_path,
            strategy_info=_make_strategy_info(),
            adaptive_min_trades=10,
            best_n_trades=22,
        )

        html = path.read_text(encoding="utf-8")
        assert "1.7500" in html
        assert "5 of 40 combinations filtered" in html

    def test_method_label_appears_not_hardcoded(self, tmp_path):
        result = _make_optimization_result(best_metric_value=1.0)
        output_path = tmp_path / "phase1_report.html"

        path = self.generator.generate_phase_report(
            optimization_result=result,
            output_path=output_path,
            strategy_info=_make_strategy_info("Phase 1 optimization using GridSearchOptimizer"),
        )

        html = path.read_text(encoding="utf-8")
        assert "Grid Search Optimizer" in html
        assert "Hybrid Bayesian Optimization" not in html

    def test_kwargs_backward_compatible_without_thresholds(self, tmp_path):
        """generate_phase_report must still work without adaptive_min_trades/best_n_trades."""
        result = _make_optimization_result(best_metric_value=1.0)
        output_path = tmp_path / "phase1_report.html"

        path = self.generator.generate_phase_report(
            optimization_result=result,
            output_path=output_path,
            strategy_info=_make_strategy_info(),
        )

        assert path.exists()
        html = path.read_text(encoding="utf-8")
        assert "Phase 1" in html
