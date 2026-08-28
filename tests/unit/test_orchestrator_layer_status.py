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

import pytest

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
    """Bypass __init__ (which requires real OHLC data / optimizer wiring).

    `layers` is the one attribute the accounting path reads, and only for the
    execution-time estimate.
    """
    orchestrator = object.__new__(ValidationOrchestrator)
    orchestrator.layers = {}
    return orchestrator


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


# ---------------------------------------------------------------------------
# Judge round 2, A.NEW-2 / B.W1 — `layers_passed` counts the FORMAL GATES
# ---------------------------------------------------------------------------


def _layer_4_result(recommendation: str) -> MagicMock:
    """Layer 4's shape: no `recommendation` of its own, one nested in the
    interpretation. The `hasattr(r, "recommendation")` tally could never see it,
    so the pooled OOS gate counted for nothing."""
    result = MagicMock(spec=["interpretation"])
    result.interpretation = MagicMock(spec=["recommendation"])
    result.interpretation.recommendation = recommendation
    return result


def _descriptive_layer_3() -> MagicMock:
    from src.core.validation.results.walk_forward_results import L3_PANEL_STATUS

    result = MagicMock(spec=["recommendation"])
    result.recommendation = L3_PANEL_STATUS
    return result


def _gate_result(recommendation: str) -> MagicMock:
    result = MagicMock(spec=["recommendation"])
    result.recommendation = recommendation
    return result


def _all_gates_pass(layer_4_recommendation: str = "PASS") -> dict:
    return {
        1: _make_optimization_layer_result(optimization_success=True),
        2: _gate_result("PASS"),
        3: _descriptive_layer_3(),
        4: _layer_4_result(layer_4_recommendation),
        5: _gate_result("PASS"),
    }


def _run(all_results: dict):
    orchestrator = _make_orchestrator()
    orchestrator.layers = {}
    orchestrator._run_layers_non_interactive = MagicMock(return_value=all_results)
    return ValidationOrchestrator.run_comprehensive(
        orchestrator, include_monkey_test=False, interactive=False, start_from_layer=1
    )


class TestLayersPassedCountsTheFormalGates:
    def test_a_run_whose_every_gate_passed_reads_four_of_five(self):
        """Layer 1 has no `recommendation` and Layer 4 hides its own one level
        down, so the old tally could reach 2 at most while the note promised 4."""
        result = _run(_all_gates_pass())

        assert result.layers_passed == 4
        assert result.total_layers == 5, "the executed-layer denominator is pinned by the integration suite"
        assert result.overall_score == pytest.approx(0.8)

    def test_the_descriptive_panel_never_counts_as_a_pass(self):
        results = _all_gates_pass()
        results[2] = _gate_result("FAIL")
        assert _run(results).layers_passed == 3

    def test_a_refused_layer_4_does_not_count_as_a_pass(self):
        assert _run(_all_gates_pass(layer_4_recommendation="NOT_VALIDATABLE")).layers_passed == 3


class TestLayer4DecidesDeploymentReadiness:
    """`_determine_overall_recommendation` collected only the results carrying a
    bare `recommendation` attribute — Layer 2 and Layer 5. A strategy whose
    pooled out-of-sample test FAILED could still come out deployment-ready."""

    def test_all_four_gates_passing_is_deployment_ready(self):
        result = _run(_all_gates_pass())
        assert result.robustness_rating == "PASS"
        assert result.deployment_ready is True

    def test_a_failed_layer_4_blocks_deployment(self):
        result = _run(_all_gates_pass(layer_4_recommendation="FAIL"))
        assert result.deployment_ready is False
        assert result.robustness_rating != "PASS"

    def test_a_not_validatable_layer_4_blocks_deployment(self):
        result = _run(_all_gates_pass(layer_4_recommendation="NOT_VALIDATABLE"))
        assert result.deployment_ready is False
        assert result.robustness_rating != "PASS"

    def test_a_failed_layer_1_blocks_deployment(self):
        """Layer 1 exposes `optimization_success`, not `recommendation`, and was
        invisible to the tally for the same reason Layer 4 was."""
        results = _all_gates_pass()
        results[1] = _make_optimization_layer_result(optimization_success=False)
        result = _run(results)
        assert result.deployment_ready is False

    def test_the_descriptive_panel_does_not_drag_the_run_to_mixed(self):
        assert _run(_all_gates_pass()).robustness_rating == "PASS"
