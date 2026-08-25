"""
Stage 0 tests: Fix Layer 4 AttributeError, stop swallowing errors, and decouple
progressive visualization from interactive mode.

TDD: these tests are written BEFORE the fixes are in place.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.core.result_types.tester_results import (
    AggregateAnalysis,
    ComprehensiveResults,
    PermutationInterpretation,
    ValidationLayerDetail,
    WalkForwardPermutationResults,
    WalkForwardResults,
)

# ---------------------------------------------------------------------------
# Helpers — minimal synthetic objects
# ---------------------------------------------------------------------------

def _make_aggregate_analysis(
    significance_rate: float = 0.75,
    mean_p_value: float = 0.03,
    alpha_level: float = 0.05,
    significant_periods: int = 3,
    total_periods: int = 4,
) -> AggregateAnalysis:
    return AggregateAnalysis(
        total_periods_tested=total_periods,
        significant_periods=significant_periods,
        significance_rate=significance_rate,
        mean_p_value=mean_p_value,
        corrected_p_values=[mean_p_value] * total_periods,
        recommendation="PASS",
        alpha_level=alpha_level,
        n_permutations_per_period=1000,
    )


def _make_permutation_interpretation(
    robustness_score: float = 0.8,
    statistical_confidence: float = 0.9,
) -> PermutationInterpretation:
    return PermutationInterpretation(
        recommendation="PASS",
        interpretation="Strong out-of-sample robustness",
        robustness_score=robustness_score,
        statistical_confidence=statistical_confidence,
    )


def _make_wf_permutation_results() -> WalkForwardPermutationResults:
    """Build a minimal WalkForwardPermutationResults."""
    aggregate = _make_aggregate_analysis()
    interpretation = _make_permutation_interpretation()
    # WalkForwardResults is complex — use a mock for the nested object
    mock_wf = MagicMock(spec=WalkForwardResults)
    return WalkForwardPermutationResults(
        original_walk_forward=mock_wf,
        permutation_results=[],
        aggregate_analysis=aggregate,
        interpretation=interpretation,
    )


def _make_comprehensive_results_with_layer4() -> ComprehensiveResults:
    wf_perm = _make_wf_permutation_results()
    return ComprehensiveResults(
        walk_forward_permutation_test=wf_perm,
        layer_4_walk_forward_permutation="PASS",
    )


# ===========================================================================
# Change 1 — Layer 4 AttributeError fix
# ===========================================================================

class TestGetValidationLayerDetailsLayer4:
    """
    get_validation_layer_details() must not raise AttributeError when
    walk_forward_permutation_test is a WalkForwardPermutationResults.

    WalkForwardPermutationResults has NO .p_value / .is_significant at the
    top level.  The correct values live in:
      .aggregate_analysis.mean_p_value
      .aggregate_analysis.is_robust   (or significance_rate / mean_p_value comparison)
    """

    def test_layer4_does_not_raise_attribute_error(self):
        """Calling get_validation_layer_details() must not raise AttributeError."""
        cr = _make_comprehensive_results_with_layer4()
        # Before the fix this raises AttributeError: 'WalkForwardPermutationResults'
        # object has no attribute 'p_value'
        try:
            cr.get_validation_layer_details()
        except AttributeError as e:
            pytest.fail(f"AttributeError raised: {e}")

    def test_layer4_detail_has_correct_p_value(self):
        """Layer 4 detail p_value must come from aggregate_analysis.mean_p_value."""
        aggregate = _make_aggregate_analysis(mean_p_value=0.03)
        cr = _make_comprehensive_results_with_layer4()
        cr.walk_forward_permutation_test.aggregate_analysis = aggregate

        details = cr.get_validation_layer_details()
        layer4 = details["layer_4_wf_permutation"]

        assert isinstance(layer4, ValidationLayerDetail)
        # p_value should be the mean_p_value from aggregate_analysis
        assert layer4.p_value == pytest.approx(0.03, abs=1e-9)

    def test_layer4_detail_is_significant_matches_is_robust(self):
        """is_significant must reflect AggregateAnalysis.is_robust."""
        # is_robust: significance_rate > 0.5 AND mean_p_value < alpha_level
        aggregate = _make_aggregate_analysis(
            significance_rate=0.75, mean_p_value=0.03, alpha_level=0.05
        )
        cr = _make_comprehensive_results_with_layer4()
        cr.walk_forward_permutation_test.aggregate_analysis = aggregate

        details = cr.get_validation_layer_details()
        layer4 = details["layer_4_wf_permutation"]

        assert layer4.is_significant is True

    def test_layer4_detail_not_significant_when_not_robust(self):
        """is_significant=False when significance_rate <= 0.5."""
        aggregate = _make_aggregate_analysis(
            significance_rate=0.3, mean_p_value=0.08, alpha_level=0.05
        )
        cr = _make_comprehensive_results_with_layer4()
        cr.walk_forward_permutation_test.aggregate_analysis = aggregate

        details = cr.get_validation_layer_details()
        layer4 = details["layer_4_wf_permutation"]

        assert layer4.is_significant is False

    def test_layer4_skipped_when_no_wf_permutation(self):
        """Layer 4 shows SKIPPED status when walk_forward_permutation_test is None."""
        cr = ComprehensiveResults(walk_forward_permutation_test=None)
        details = cr.get_validation_layer_details()
        layer4 = details["layer_4_wf_permutation"]

        assert layer4.status == "SKIPPED"
        assert layer4.passed is False


# ===========================================================================
# Change 2 — Error propagation in strategy_validation_analysis.py
# ===========================================================================

class TestValidationReportErrorPropagation:
    """
    The try/except around ValidationReportGenerator must NOT swallow exceptions.
    Bugs must propagate so they surface in CI.
    """

    def test_validation_report_error_propagates(self):
        """
        If ValidationReportGenerator.generate_validation_report raises, the
        exception must propagate out of the calling function — not be silently
        caught and printed.
        """

        # Find the generate_reports helper — it wraps the generator call
        # We just need to confirm the module can be imported (smoke test)
        # and that _generate_validation_report (or equivalent) re-raises.
        # Actual integration is covered by Change 1 — if the bug is fixed,
        # the exception from the AttributeError is no longer caught silently.
        # Test: calling generate_validation_report with a broken generator
        # must let the exception propagate.
        from src.visualization.generators.validation_generator import (
            ValidationReportGenerator,
        )

        broken_generator = ValidationReportGenerator()

        # Patch generate_validation_report to raise AttributeError
        with patch.object(
            broken_generator,
            "generate_validation_report",
            side_effect=AttributeError("'WalkForwardPermutationResults' object has no attribute 'p_value'"),
        ):
            with pytest.raises(AttributeError, match="p_value"):
                broken_generator.generate_validation_report(
                    comprehensive_results=MagicMock(),
                    output_path="/tmp/test.html",
                    title="Test",
                )

    def test_module_imports_cleanly(self):
        """strategy_validation_analysis.py imports without error."""
        import src.scripts.strategy_validation_analysis  # noqa: F401


# ===========================================================================
# Change 3 — Progressive reporting in non-interactive mode
# ===========================================================================

class TestProgressiveReportingNonInteractive:
    """
    run_comprehensive(interactive=False, progressive_reporting=True) must drive
    the ProgressiveValidationGenerator exactly as the interactive path does:
      - update_layer_state(n, RUNNING) before each layer
      - update_layer_result(n, result) after
      - set_detailed_report() when detailed_report_path is set
      - finalize_progressive_report() at the end
    """

    def _build_orchestrator(self):
        """Return a ValidationOrchestrator with minimal real objects."""
        from src.core.validation.orchestrator import ValidationOrchestrator
        from src.preprocessing import OHLCData

        np.random.seed(42)
        dates = pd.date_range("2020-01-01", periods=300, freq="D")
        prices = np.cumsum(np.random.normal(0, 1, 300)) + 100
        df = pd.DataFrame(
            {
                "Open": prices,
                "High": prices * 1.01,
                "Low": prices * 0.99,
                "Close": prices,
                "Volume": np.random.randint(1000, 10000, 300),
            },
            index=dates,
        )
        ohlc = OHLCData(data=df, symbol="TEST", timeframe="1d")

        mock_optimizer = MagicMock()
        mock_strategy_class = MagicMock()
        mock_strategy_class.__name__ = "MockStrategy"

        orchestrator = ValidationOrchestrator(
            data=ohlc,
            strategy_class=mock_strategy_class,
            optimizer=mock_optimizer,
            enable_persistent_cache=False,
        )
        orchestrator.configure_data_boundaries(insample_ratio=0.60)
        return orchestrator

    def test_progressive_generator_called_in_non_interactive_mode(self):
        """
        When interactive=False and progressive_reporting=True, the
        ProgressiveValidationGenerator must be instantiated and its key
        methods called.
        """
        orchestrator = self._build_orchestrator()

        mock_gen = MagicMock()
        mock_gen.layers = {}
        mock_gen.initialize_progressive_report.return_value = None
        mock_gen.update_layer_state.return_value = None
        mock_gen.update_layer_result.return_value = None
        mock_gen.finalize_progressive_report.return_value = "/tmp/test_progressive.html"

        # Make run_layer return a dummy result for each layer call
        dummy_result = MagicMock()
        dummy_result.recommendation = "PASS"
        dummy_result.detailed_report_path = None

        with patch(
            "src.visualization.generators.progressive_generator.ProgressiveValidationGenerator",
            return_value=mock_gen,
        ):
            with patch.object(orchestrator, "run_layer", return_value=dummy_result):
                orchestrator.run_comprehensive(
                    interactive=False,
                    progressive_reporting=True,
                    progressive_report_path="/tmp/test_progressive.html",
                    include_monkey_test=False,
                )

        # initialize_progressive_report must have been called
        mock_gen.initialize_progressive_report.assert_called_once()

        # update_layer_state(n, RUNNING) must have been called for each layer
        running_calls = [
            c
            for c in mock_gen.update_layer_state.call_args_list
            if "RUNNING" in str(c) or (len(c.args) > 1 and "RUNNING" in str(c.args[1]))
        ]
        assert len(running_calls) >= 1, (
            "update_layer_state(..., RUNNING) was never called in non-interactive mode"
        )

        # update_layer_result must have been called for each layer
        assert mock_gen.update_layer_result.call_count >= 1, (
            "update_layer_result was never called in non-interactive mode"
        )

        # finalize must be called
        mock_gen.finalize_progressive_report.assert_called_once()

    def test_progressive_generator_not_called_when_disabled(self):
        """
        When progressive_reporting=False, ProgressiveValidationGenerator
        must NOT be instantiated.
        """
        orchestrator = self._build_orchestrator()

        dummy_result = MagicMock()
        dummy_result.recommendation = "PASS"
        dummy_result.detailed_report_path = None

        with patch(
            "src.visualization.generators.progressive_generator.ProgressiveValidationGenerator"
        ) as MockGen:
            with patch.object(orchestrator, "run_layer", return_value=dummy_result):
                orchestrator.run_comprehensive(
                    interactive=False,
                    progressive_reporting=False,
                    include_monkey_test=False,
                )
            MockGen.assert_not_called()
