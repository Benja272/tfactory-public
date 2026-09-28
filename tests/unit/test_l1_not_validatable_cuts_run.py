"""
Layer 1 with no measurable parameter set is NOT_VALIDATABLE and cuts the run.

Regression for: BreakoutStrategy produced 0 trades on all 36 grid points, the
optimizer returned best_metric_value=-inf, yet Layer 1 was built with
`optimization_success=True` unconditionally — so it counted as PASS in
`layers_passed`, and layers 2-5 ran on nothing (0 valid walk-forward windows,
NOT_VALIDATABLE pooled OOS, f=1.0 fallback sizing).

Decision (2026-09-03): a non-measurable Layer 1 reports NOT_VALIDATABLE and the
orchestrator skips every dependent layer instead of running it on nothing.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.core.result_types.optimization_results import OptimizationLayerResult, OptimizationResult
from src.core.validation.base.config_classes import OptimizationLayerConfig
from src.core.validation.layers.optimization_layer import OptimizationLayer
from src.core.validation.orchestrator import ValidationOrchestrator
from src.preprocessing import MetricType


def _make_context():
    ctx = MagicMock()
    ctx.strategy_class.__name__ = "TestStrategy"
    ctx.enable_phase_reports = False
    ctx.output_dir = None
    ctx.universe = None  # panel dispatch lock (design §1): single-asset path
    insample_data = MagicMock()
    insample_data.data = pd.DataFrame(
        {"Close": np.arange(100.0)}, index=pd.date_range("2020-01-01", periods=100, freq="D")
    )
    ctx.get_insample_data.return_value = insample_data
    ctx.data.data = pd.DataFrame(
        {"Close": np.arange(1000.0)}, index=pd.date_range("2020-01-01", periods=1000, freq="D")
    )
    return ctx


def _make_optimization_result(best_metric_value: float) -> OptimizationResult:
    return OptimizationResult(
        best_params={"lookback_window": 10, "breakout_threshold": 0.5},
        best_metric_value=best_metric_value,
        best_signals=None,
        best_backtest_result=None,
        best_strategy_returns=None,
        optimization_success=True,
        n_evaluations=36,
        objective_metric="sharpe_ratio",
        error=None,
    )


def _run_layer_1(best_metric_value: float) -> OptimizationLayerResult:
    ctx = _make_context()
    ctx.optimizer.optimize.return_value = _make_optimization_result(best_metric_value)
    with patch("src.core.validation.layers.optimization_layer.validation_logger"):
        return OptimizationLayer()._execute_layer(ctx, config=OptimizationLayerConfig(metric=MetricType.SHARPE_RATIO))


def _layer_result(recommendation: str) -> OptimizationLayerResult:
    return OptimizationLayerResult(
        best_params={},
        best_performance=-np.inf if recommendation == "NOT_VALIDATABLE" else 1.0,
        optimization_success=True,
        n_parameter_combinations=36,
        metric_used="sharpe_ratio",
        optimization_result=_make_optimization_result(-np.inf),
        recommendation=recommendation,
    )


def _make_orchestrator() -> ValidationOrchestrator:
    orchestrator = object.__new__(ValidationOrchestrator)
    orchestrator.layers = {}
    return orchestrator


class TestLayerOneRecommendation:
    def test_non_finite_best_metric_is_not_validatable(self):
        result = _run_layer_1(-np.inf)
        assert result.recommendation == "NOT_VALIDATABLE"
        assert ValidationOrchestrator._resolve_layer_status(result) == "NOT_VALIDATABLE"

    def test_nan_best_metric_is_not_validatable(self):
        assert _run_layer_1(np.nan).recommendation == "NOT_VALIDATABLE"

    def test_finite_best_metric_passes(self):
        result = _run_layer_1(1.25)
        assert result.recommendation == "PASS"
        assert ValidationOrchestrator._resolve_layer_status(result) == "PASS"

    def test_legacy_result_without_recommendation_still_resolves_from_success_flag(self):
        """tester.py builds OptimizationLayerResult without a recommendation; that path must not change."""
        legacy = OptimizationLayerResult(
            best_params={},
            best_performance=0.0,
            optimization_success=False,
            n_parameter_combinations=1,
            metric_used="sharpe_ratio",
            optimization_result=_make_optimization_result(0.0),
        )
        assert legacy.recommendation is None
        assert ValidationOrchestrator._resolve_layer_status(legacy) == "FAIL"


class TestNotValidatableLayerOneCutsTheRun:
    @pytest.mark.parametrize("loop", ["_run_layers_non_interactive", "_run_layers_interactive"])
    def test_dependent_layers_are_never_executed(self, loop):
        orchestrator = _make_orchestrator()
        orchestrator.run_layer = MagicMock(return_value=_layer_result("NOT_VALIDATABLE"))

        with patch("builtins.input", side_effect=AssertionError("must not prompt after the cut")):
            results = getattr(ValidationOrchestrator, loop)(orchestrator, [1, 2, 3, 4, 5])

        assert list(results) == [1]
        orchestrator.run_layer.assert_called_once()

    @pytest.mark.parametrize("loop", ["_run_layers_non_interactive", "_run_layers_interactive"])
    def test_cut_is_announced(self, loop, capsys):
        orchestrator = _make_orchestrator()
        orchestrator.run_layer = MagicMock(return_value=_layer_result("NOT_VALIDATABLE"))

        with patch("builtins.input", side_effect=AssertionError("must not prompt after the cut")):
            getattr(ValidationOrchestrator, loop)(orchestrator, [1, 2, 3, 4, 5])

        out = capsys.readouterr().out
        assert "Layer 1 Result: NOT VALIDATABLE" in out
        assert "skipping layers [2, 3, 4, 5]" in out

    @pytest.mark.parametrize("loop", ["_run_layers_non_interactive", "_run_layers_interactive"])
    def test_skipped_layers_are_marked_in_the_progressive_report(self, loop):
        from src.visualization.generators.progressive_generator import LayerState

        orchestrator = _make_orchestrator()
        orchestrator.strategy_class = MagicMock(__name__="MockStrategy")
        orchestrator.data = MagicMock(symbol="TEST", data=pd.DataFrame({"Close": [1.0, 2.0]}))
        orchestrator.run_layer = MagicMock(return_value=_layer_result("NOT_VALIDATABLE"))
        mock_gen = MagicMock()
        mock_gen.layers = {}

        with patch(
            "src.visualization.generators.progressive_generator.ProgressiveValidationGenerator",
            return_value=mock_gen,
        ):
            getattr(ValidationOrchestrator, loop)(
                orchestrator, [1, 2, 3, 4, 5], progressive_reporting=True, progressive_report_path="/tmp/p.html"
            )

        skipped = [c.args[0] for c in mock_gen.update_layer_state.call_args_list if c.args[1] == LayerState.SKIPPED]
        assert skipped == [2, 3, 4, 5]
        mock_gen.finalize_progressive_report.assert_called_once()

    def test_a_passing_layer_one_does_not_cut(self):
        orchestrator = _make_orchestrator()
        orchestrator.run_layer = MagicMock(return_value=_layer_result("PASS"))

        results = ValidationOrchestrator._run_layers_non_interactive(orchestrator, [1, 2, 3])

        assert list(results) == [1, 2, 3]

    def test_run_comprehensive_reports_skipped_dependents(self):
        orchestrator = _make_orchestrator()
        orchestrator._run_layers_non_interactive = MagicMock(return_value={1: _layer_result("NOT_VALIDATABLE")})

        result = ValidationOrchestrator.run_comprehensive(orchestrator, include_monkey_test=False, interactive=False)

        assert result.layer_1_in_sample_optimization == "NOT_VALIDATABLE"
        assert result.layer_2_in_sample_permutation == "SKIPPED"
        assert result.layer_5_walk_forward_position_sizing == "SKIPPED"
        assert result.layers_passed == 0
        assert result.deployment_ready is False
