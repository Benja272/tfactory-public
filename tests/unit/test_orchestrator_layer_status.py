"""
Unit tests for ValidationOrchestrator.run_comprehensive layer status propagation.

Bug: run_comprehensive() built ComprehensiveResults without ever assigning
layer_1_in_sample_optimization .. layer_5_walk_forward_position_sizing, so they
stayed at the dataclass default "FAIL" regardless of the actual layer outcome.
A degenerate Layer 2 permutation null (recommendation="NOT_VALIDATABLE") must
propagate to ComprehensiveResults.layer_2_in_sample_permutation instead of
silently reading "FAIL".
"""

from unittest.mock import MagicMock

from src.core.result_types.optimization_results import OptimizationLayerResult, OptimizationResult
from src.core.result_types.tester_results import PermutationResults
from src.core.validation.orchestrator import ValidationOrchestrator


def _make_optimization_layer_result(optimization_success: bool = True) -> OptimizationLayerResult:
    return OptimizationLayerResult(
        best_params={"fast_window": 10},
        best_performance=1.1,
        optimization_success=optimization_success,
        n_parameter_combinations=5,
        metric_used="sharpe_ratio",
        optimization_result=OptimizationResult(
            best_params={"fast_window": 10},
            best_metric_value=1.1,
            best_signals=None,
            best_backtest_result=None,
            best_strategy_returns=None,
            optimization_success=optimization_success,
            n_evaluations=5,
            objective_metric="sharpe_ratio",
        ),
    )


def _make_not_validatable_permutation_result() -> PermutationResults:
    return PermutationResults(
        test_statistic=1.2,
        p_value=float("nan"),
        confidence_interval=(float("nan"), float("nan")),
        effect_size=0.0,
        is_significant=False,
        n_samples=500,
        method="in_sample_overfitting_test_full_shuffle",
        recommendation="NOT_VALIDATABLE",
    )


def _make_orchestrator() -> ValidationOrchestrator:
    """Bypass __init__ (which requires real OHLC data / optimizer wiring)."""
    return object.__new__(ValidationOrchestrator)


class TestRunComprehensiveLayerStatus:
    def test_not_validatable_layer_2_propagates_to_comprehensive_results(self):
        orchestrator = _make_orchestrator()
        all_results = {
            1: _make_optimization_layer_result(optimization_success=True),
            2: _make_not_validatable_permutation_result(),
        }
        orchestrator._run_layers_non_interactive = MagicMock(return_value=all_results)
        orchestrator._determine_overall_recommendation = MagicMock(return_value="FAIR")

        result = ValidationOrchestrator.run_comprehensive(
            orchestrator, include_monkey_test=False, interactive=False, start_from_layer=1
        )

        assert result.layer_2_in_sample_permutation == "NOT_VALIDATABLE"

    def test_layer_1_pass_propagates_to_comprehensive_results(self):
        orchestrator = _make_orchestrator()
        all_results = {1: _make_optimization_layer_result(optimization_success=True)}
        orchestrator._run_layers_non_interactive = MagicMock(return_value=all_results)
        orchestrator._determine_overall_recommendation = MagicMock(return_value="FAIR")

        result = ValidationOrchestrator.run_comprehensive(
            orchestrator, include_monkey_test=False, interactive=False, start_from_layer=1
        )

        assert result.layer_1_in_sample_optimization == "PASS"

    def test_layer_1_fail_propagates_to_comprehensive_results(self):
        orchestrator = _make_orchestrator()
        all_results = {1: _make_optimization_layer_result(optimization_success=False)}
        orchestrator._run_layers_non_interactive = MagicMock(return_value=all_results)
        orchestrator._determine_overall_recommendation = MagicMock(return_value="FAILED")

        result = ValidationOrchestrator.run_comprehensive(
            orchestrator, include_monkey_test=False, interactive=False, start_from_layer=1
        )

        assert result.layer_1_in_sample_optimization == "FAIL"

    def test_missing_layer_result_is_skipped_not_fail(self):
        orchestrator = _make_orchestrator()
        all_results = {1: _make_optimization_layer_result(optimization_success=True)}
        orchestrator._run_layers_non_interactive = MagicMock(return_value=all_results)
        orchestrator._determine_overall_recommendation = MagicMock(return_value="FAIR")

        result = ValidationOrchestrator.run_comprehensive(
            orchestrator, include_monkey_test=False, interactive=False, start_from_layer=1
        )

        assert result.layer_3_walk_forward == "SKIPPED"


class TestNotValidatableConsoleStatus:
    """FIX 4: NOT_VALIDATABLE must print as neutral, not as red FAILED."""

    def test_not_validatable_recommendation_prints_neutral_status(self, capsys):
        orchestrator = _make_orchestrator()
        orchestrator.run_layer = MagicMock(return_value=_make_not_validatable_permutation_result())
        orchestrator.layers = {}

        results = ValidationOrchestrator._run_layers_interactive(orchestrator, [2])

        captured = capsys.readouterr()
        assert "Layer 2 Result: NOT VALIDATABLE" in captured.out
        assert "Layer 2 Result: FAILED" not in captured.out
        assert results[2].recommendation == "NOT_VALIDATABLE"

    def test_pass_recommendation_still_prints_passed(self, capsys):
        orchestrator = _make_orchestrator()
        pass_result = MagicMock()
        pass_result.recommendation = "PASS"
        orchestrator.run_layer = MagicMock(return_value=pass_result)
        orchestrator.layers = {}

        ValidationOrchestrator._run_layers_interactive(orchestrator, [2])

        captured = capsys.readouterr()
        assert "Layer 2 Result: PASSED" in captured.out

    def test_fail_recommendation_still_prints_failed(self, capsys):
        orchestrator = _make_orchestrator()
        fail_result = MagicMock()
        fail_result.recommendation = "FAIL"
        orchestrator.run_layer = MagicMock(return_value=fail_result)
        orchestrator.layers = {}

        ValidationOrchestrator._run_layers_interactive(orchestrator, [2])

        captured = capsys.readouterr()
        assert "Layer 2 Result: FAILED" in captured.out


class TestValidationSummaryNotValidatableCounting:
    """FIX 4: NOT_VALIDATABLE layers must not be silently dropped from the
    gate accounting.

    P4b renamed the counters from `layers_*` to `gates_*` because the tally is
    now over the FORMAL GATES only — Layer 3 is a descriptive panel and has no
    verdict to count (`DG7`)."""

    def test_not_validatable_gate_counted_separately(self):
        orchestrator = _make_orchestrator()
        orchestrator.layers = {}
        results = {2: _make_not_validatable_permutation_result()}

        summary = orchestrator._create_validation_summary(results)

        assert summary["gates_passed"] == 0
        assert summary["gates_failed"] == 0
        assert summary["gates_not_validatable"] == 1

    def test_pass_and_fail_still_counted_normally(self):
        orchestrator = _make_orchestrator()
        orchestrator.layers = {}
        pass_result = MagicMock()
        pass_result.recommendation = "PASS"
        fail_result = MagicMock()
        fail_result.recommendation = "FAIL"
        results = {1: pass_result, 2: fail_result}

        summary = orchestrator._create_validation_summary(results)

        assert summary["gates_passed"] == 1
        assert summary["gates_failed"] == 1
        assert summary["gates_not_validatable"] == 0

    def test_the_descriptive_panel_is_excluded_from_every_tally(self):
        """Layer 3's status must not land in any of the three counters.

        Counting it as a failed gate would reintroduce the DG7 gate through the
        summary; counting it as a passing one would be worse.
        """
        from src.core.validation.results.walk_forward_results import L3_PANEL_STATUS

        orchestrator = _make_orchestrator()
        orchestrator.layers = {}
        panel = MagicMock()
        panel.recommendation = L3_PANEL_STATUS
        gate = MagicMock()
        gate.recommendation = "PASS"

        summary = orchestrator._create_validation_summary({3: panel, 4: gate})

        assert summary["formal_gates_executed"] == 1
        assert summary["descriptive_panels_executed"] == 1
        assert summary["gates_passed"] == 1
        assert summary["gates_failed"] == 0
        assert summary["gates_not_validatable"] == 0
        assert summary["success_rate"] == 1.0
