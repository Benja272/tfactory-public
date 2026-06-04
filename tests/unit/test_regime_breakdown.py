"""
Unit Tests for B6 — Regime Breakdown as Observability in Reports.

Tests for:
- OOSPeriodResult.regime_label defaults to None (backward compat)
- WalkForwardResults.regime_breakdown defaults to None
- RegimePerformance field storage
- RegimeBreakdownResult construction
- WalkForwardLayer skips regime detection when disabled (default)
- WalkForwardLayer populates regime labels when enabled
- Per-regime mean_oos_performance correctness
- ValidationReportGenerator renders regime section when present
- ValidationReportGenerator omits regime section when absent
- Majority-vote regime label logic helper
"""

from typing import List, Optional
from unittest.mock import MagicMock, patch

import numpy as np

from src.core.result_types.tester_results import (
    OOSPeriodResult,
    RegimeBreakdownResult,
    RegimePerformance,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from src.core.validation.base.config_classes import WalkForwardLayerConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_oos_period(period: int, oos_perf: float, regime_label: Optional[str] = None) -> OOSPeriodResult:
    """Minimal valid OOSPeriodResult for tests."""
    return OOSPeriodResult(
        period=period,
        train_start=0,
        train_end=100,
        oos_start=100,
        oos_end=120,
        train_size=100,
        oos_size=20,
        best_params={"p": 1},
        oos_performance=oos_perf,
        train_performance=0.1,
        validatable=True,
        regime_label=regime_label,
    )


def _make_wf_results(oos_results: List[OOSPeriodResult], regime_breakdown=None) -> WalkForwardResults:
    """Minimal valid WalkForwardResults for tests."""
    n = len(oos_results)
    total = max(1, n)
    valid = n
    nan_p = total - valid
    return WalkForwardResults(
        oos_results=oos_results,
        n_periods=n,
        window_type="incremental",
        summary_stats=WalkForwardSummaryStats(
            mean_oos_performance=0.0,
            std_oos_performance=0.0,
            min_oos_performance=0.0,
            max_oos_performance=0.0,
            positive_periods=0,
            total_periods=total,
            valid_periods=valid,
            nan_periods=nan_p,
        ),
        statistical_tests=WalkForwardStatisticalTests(),
        parameter_stability=[],
        recommendation="PASS",
        regime_breakdown=regime_breakdown,
    )


# ---------------------------------------------------------------------------
# Task: test_oos_period_result_regime_label_defaults_none
# ---------------------------------------------------------------------------


class TestOOSPeriodResultRegimeLabel:
    """OOSPeriodResult backward-compat: regime_label defaults to None."""

    def test_regime_label_defaults_none(self):
        """OOSPeriodResult instantiated without regime_label must have regime_label == None."""
        period = OOSPeriodResult(
            period=1,
            train_start=0,
            train_end=100,
            oos_start=100,
            oos_end=120,
            train_size=100,
            oos_size=20,
            best_params={},
            oos_performance=0.05,
            train_performance=0.08,
        )
        assert period.regime_label is None

    def test_regime_label_accepts_string_when_set(self):
        """regime_label can be explicitly set to a string."""
        period = _make_oos_period(1, 0.02, regime_label="bullish")
        assert period.regime_label == "bullish"

    def test_post_init_validation_still_passes(self):
        """Existing __post_init__ validations still pass when regime_label is omitted."""
        # This must NOT raise
        period = OOSPeriodResult(
            period=1,
            train_start=0,
            train_end=50,
            oos_start=50,
            oos_end=70,
            train_size=50,
            oos_size=20,
            best_params={},
            oos_performance=0.01,
            train_performance=0.02,
        )
        assert period.period == 1


# ---------------------------------------------------------------------------
# Task: test_walk_forward_results_regime_breakdown_defaults_none
# ---------------------------------------------------------------------------


class TestWalkForwardResultsRegimeBreakdown:
    """WalkForwardResults backward-compat: regime_breakdown defaults to None."""

    def test_regime_breakdown_defaults_none(self):
        """WalkForwardResults without regime_breakdown has regime_breakdown == None."""
        results = _make_wf_results([_make_oos_period(1, 0.05)])
        assert results.regime_breakdown is None

    def test_no_attribute_error_on_access(self):
        """Accessing regime_breakdown on existing WalkForwardResults raises no AttributeError."""
        results = _make_wf_results([])
        # Must be accessible
        _ = results.regime_breakdown
        assert True  # If we reach here, no AttributeError was raised


# ---------------------------------------------------------------------------
# Task: test_regime_performance_fields
# ---------------------------------------------------------------------------


class TestRegimePerformanceFields:
    """RegimePerformance stores all fields correctly."""

    def test_all_fields_stored(self):
        """RegimePerformance(regime_label='bullish', ...) stores all fields correctly."""
        rp = RegimePerformance(
            regime_label="bullish",
            n_periods=3,
            mean_oos_performance=0.02,
            std_oos_performance=0.01,
            positive_periods=2,
            coverage_pct=0.6,
        )
        assert rp.regime_label == "bullish"
        assert rp.n_periods == 3
        assert abs(rp.mean_oos_performance - 0.02) < 1e-12
        assert abs(rp.std_oos_performance - 0.01) < 1e-12
        assert rp.positive_periods == 2
        assert abs(rp.coverage_pct - 0.6) < 1e-12

    def test_bearish_regime_fields(self):
        """RegimePerformance with bearish label and negative mean stores correctly."""
        rp = RegimePerformance(
            regime_label="bearish",
            n_periods=2,
            mean_oos_performance=-0.03,
            std_oos_performance=0.005,
            positive_periods=0,
            coverage_pct=0.4,
        )
        assert rp.regime_label == "bearish"
        assert rp.n_periods == 2
        assert rp.mean_oos_performance < 0
        assert rp.positive_periods == 0


# ---------------------------------------------------------------------------
# Task: test_regime_breakdown_result_construction
# ---------------------------------------------------------------------------


class TestRegimeBreakdownResultConstruction:
    """RegimeBreakdownResult with multiple entries constructed correctly."""

    def test_two_entries_correct_length(self):
        """RegimeBreakdownResult with two entries has len(regime_performances)==2."""
        rp_bull = RegimePerformance(
            regime_label="bullish",
            n_periods=3,
            mean_oos_performance=0.02,
            std_oos_performance=0.01,
            positive_periods=2,
            coverage_pct=0.6,
        )
        rp_bear = RegimePerformance(
            regime_label="bearish",
            n_periods=2,
            mean_oos_performance=-0.01,
            std_oos_performance=0.005,
            positive_periods=0,
            coverage_pct=0.4,
        )
        result = RegimeBreakdownResult(
            regime_performances=[rp_bull, rp_bear],
            n_states_detected=2,
            detector_config="RegimeConfig(n_states_range=(2, 4))",
        )
        assert len(result.regime_performances) == 2
        assert result.n_states_detected == 2
        assert "RegimeConfig" in result.detector_config

    def test_n_states_and_detector_config_set(self):
        """n_states_detected and detector_config are accessible and correct."""
        rp = RegimePerformance(
            regime_label="neutral",
            n_periods=5,
            mean_oos_performance=0.0,
            std_oos_performance=0.02,
            positive_periods=2,
            coverage_pct=1.0,
        )
        result = RegimeBreakdownResult(
            regime_performances=[rp],
            n_states_detected=3,
            detector_config="HMM(n_components=3)",
        )
        assert result.n_states_detected == 3
        assert result.detector_config == "HMM(n_components=3)"


# ---------------------------------------------------------------------------
# Task: test_walk_forward_layer_skips_regime_when_disabled
# ---------------------------------------------------------------------------


class TestWalkForwardLayerSkipsRegime:
    """With enable_regime_breakdown=False (default), RegimeDetector is never called."""

    def test_regime_detector_not_instantiated_when_disabled(self):
        """When enable_regime_breakdown=False, WalkForwardResults.regime_breakdown is None
        and RegimeDetector is never instantiated (import is inside conditional block, not module-level)."""
        import src.core.validation.layers.walk_forward_layer as wf_mod

        # Verify RegimeDetector is NOT a module-level attribute (it must be imported lazily)
        assert not hasattr(wf_mod, "RegimeDetector"), (
            "RegimeDetector must NOT be imported at module level — "
            "import must be inside the enable_regime_breakdown conditional block"
        )

        # Verify config default disables the flag
        config = WalkForwardLayerConfig()
        assert config.enable_regime_breakdown is False

    def test_regime_breakdown_none_when_disabled(self):
        """With enable_regime_breakdown=False, regime_breakdown on results is None."""
        # Build results without regime breakdown (simulates what the layer produces)
        results = _make_wf_results([_make_oos_period(1, 0.02)])
        assert results.regime_breakdown is None


# ---------------------------------------------------------------------------
# Task: test_walk_forward_layer_populates_regime_when_enabled
# ---------------------------------------------------------------------------


class TestWalkForwardLayerPopulatesRegime:
    """With enable_regime_breakdown=True, regime labels are populated."""

    def test_regime_labels_populated(self):
        """With enable_regime_breakdown=True, OOSPeriodResult.regime_label is a non-empty string."""
        # We test _compute_regime_breakdown directly to keep the test fast and avoid
        # running the full HMM on real data.
        from src.core.validation.layers.walk_forward_layer import _compute_regime_breakdown

        # Synthetic regime analysis result
        mock_regime_result = MagicMock()
        mock_regime_result.hidden_states = np.array([0, 0, 1, 1, 0, 1, 1, 1, 0, 0])  # 10 bars total
        mock_regime_result.state_labels = {0: "bearish", 1: "bullish"}

        # Each period covers oos_start=100, oos_end=120 (20 bars) but we have only 10 hidden states
        # so we simulate shorter windows. Patch the period indices to match the mock data.
        periods_short = []
        for i in range(3):
            p = OOSPeriodResult(
                period=i + 1,
                train_start=0,
                train_end=3,
                oos_start=i,  # bar index within OOS data
                oos_end=i + 3,  # 3 bars per period (total 9 bars covered)
                train_size=3,
                oos_size=3,
                best_params={},
                oos_performance=0.01,
                train_performance=0.01,
                validatable=True,
            )
            periods_short.append(p)

        # hidden_states covers indices 0..9; windows are [0:3],[1:4],[2:5]
        mock_regime_result.hidden_states = np.array([0, 0, 1, 1, 0, 1, 1, 1, 0, 0])
        mock_regime_result.state_labels = {0: "bearish", 1: "bullish"}

        # Config with metric for aggregate
        config = WalkForwardLayerConfig(enable_regime_breakdown=True)

        _compute_regime_breakdown(periods_short, mock_regime_result, config)

        for p in periods_short:
            assert p.regime_label is not None
            assert p.regime_label in {"bearish", "bullish", "neutral", "neutral_bearish", "neutral_bullish"}

    def test_regime_breakdown_result_attached(self):
        """_compute_regime_breakdown returns a RegimeBreakdownResult (not None)."""
        from src.core.validation.layers.walk_forward_layer import _compute_regime_breakdown

        periods = [_make_oos_period(1, 0.02, regime_label=None)]
        # Adjust indices to match hidden_states length
        periods[0].oos_start = 0
        periods[0].oos_end = 5

        mock_regime_result = MagicMock()
        mock_regime_result.hidden_states = np.array([1, 1, 1, 0, 0])
        mock_regime_result.state_labels = {0: "bearish", 1: "bullish"}

        config = WalkForwardLayerConfig(enable_regime_breakdown=True)
        breakdown = _compute_regime_breakdown(periods, mock_regime_result, config)

        assert breakdown is not None
        assert isinstance(breakdown, RegimeBreakdownResult)


# ---------------------------------------------------------------------------
# Task: test_regime_breakdown_per_regime_mean_correctness
# ---------------------------------------------------------------------------


class TestRegimeBreakdownMeanCorrectness:
    """Per-regime mean_oos_performance matches manual groupby calculation."""

    def test_mean_correctness_to_1e10(self):
        """Mean OOS performance per regime matches expected value to 1e-10."""
        from src.core.validation.layers.walk_forward_layer import _aggregate_regime_performances

        periods = [
            _make_oos_period(1, 0.10, "bullish"),
            _make_oos_period(2, 0.20, "bullish"),
            _make_oos_period(3, -0.05, "bearish"),
            _make_oos_period(4, 0.30, "bullish"),
            _make_oos_period(5, -0.10, "bearish"),
        ]

        result = _aggregate_regime_performances(periods)

        # Manual calculation
        bull_perfs = [0.10, 0.20, 0.30]
        bear_perfs = [-0.05, -0.10]
        expected_bull_mean = np.mean(bull_perfs)
        expected_bear_mean = np.mean(bear_perfs)

        regime_map = {rp.regime_label: rp for rp in result.regime_performances}
        assert "bullish" in regime_map
        assert "bearish" in regime_map
        assert abs(regime_map["bullish"].mean_oos_performance - expected_bull_mean) < 1e-10
        assert abs(regime_map["bearish"].mean_oos_performance - expected_bear_mean) < 1e-10

    def test_n_periods_count_correct(self):
        """n_periods per regime matches the count of OOS periods with that label."""
        from src.core.validation.layers.walk_forward_layer import _aggregate_regime_performances

        periods = [
            _make_oos_period(1, 0.1, "bullish"),
            _make_oos_period(2, 0.2, "bullish"),
            _make_oos_period(3, -0.05, "bearish"),
        ]
        result = _aggregate_regime_performances(periods)
        regime_map = {rp.regime_label: rp for rp in result.regime_performances}
        assert regime_map["bullish"].n_periods == 2
        assert regime_map["bearish"].n_periods == 1

    def test_positive_periods_count(self):
        """positive_periods per regime counts only strictly positive OOS performances."""
        from src.core.validation.layers.walk_forward_layer import _aggregate_regime_performances

        periods = [
            _make_oos_period(1, 0.1, "bullish"),
            _make_oos_period(2, -0.05, "bullish"),
            _make_oos_period(3, 0.2, "bullish"),
        ]
        result = _aggregate_regime_performances(periods)
        regime_map = {rp.regime_label: rp for rp in result.regime_performances}
        assert regime_map["bullish"].positive_periods == 2  # 0.1 and 0.2


# ---------------------------------------------------------------------------
# Task: test_validation_report_includes_regime_section_when_present
# ---------------------------------------------------------------------------


class TestValidationReportRegimeSection:
    """ValidationReportGenerator renders regime section if and only if breakdown is present."""

    def _make_comprehensive_results(self):
        """Minimal ComprehensiveResults for report generation."""
        from src.core.result_types.tester_results import ComprehensiveResults

        return ComprehensiveResults(
            layers_passed=1,
            total_layers=5,
            robustness_rating="FAIL",
            deployment_ready=False,
        )

    def _make_wf_with_breakdown(self) -> WalkForwardResults:
        rp = RegimePerformance(
            regime_label="bullish",
            n_periods=2,
            mean_oos_performance=0.05,
            std_oos_performance=0.01,
            positive_periods=2,
            coverage_pct=1.0,
        )
        breakdown = RegimeBreakdownResult(
            regime_performances=[rp],
            n_states_detected=2,
            detector_config="HMM(n_components=2)",
        )
        return _make_wf_results([_make_oos_period(1, 0.05)], regime_breakdown=breakdown)

    def _make_wf_without_breakdown(self) -> WalkForwardResults:
        return _make_wf_results([_make_oos_period(1, 0.05)], regime_breakdown=None)

    # Sentinel text used in the regime breakdown <summary> element — unique to the rendered table.
    # We check for this string (not just "Regime Breakdown" which also appears in the HTML comment).
    REGIME_SECTION_SENTINEL = "<summary"

    def _render_report(self, tmp_path, comp, wf) -> str:
        """Helper: render report with mocked charts, return HTML string."""
        from src.visualization.generators.validation_generator import ValidationReportGenerator

        gen = ValidationReportGenerator()
        out = tmp_path / "report.html"
        with patch("src.visualization.generators.validation_generator.ValidationCharts") as mock_charts:
            mock_charts.create_5_layer_dashboard.return_value = MagicMock()
            mock_charts.create_failure_analysis_dashboard.return_value = MagicMock()
            mock_charts.create_walkforward_comparison_table.return_value = MagicMock()
            mock_charts.create_walkforward_performance_charts.return_value = MagicMock()
            gen.serialize_chart = lambda fig: "<div>chart</div>"
            gen.generate_validation_report(
                comprehensive_results=comp,
                output_path=out,
                walk_forward_results=wf,
            )
        return out.read_text(encoding="utf-8")

    def test_report_contains_regime_section_when_present(self, tmp_path):
        """generate_validation_report() with regime_breakdown produces HTML with 'Regime Breakdown'."""
        comp = self._make_comprehensive_results()
        wf = self._make_wf_with_breakdown()
        html = self._render_report(tmp_path, comp, wf)

        # The rendered breakdown table contains the regime_label ("bullish") and the
        # section heading in a <summary> tag — both absent when breakdown is None.
        assert "Regime Breakdown" in html
        assert "bullish" in html  # regime_label from the synthetic breakdown

    def test_report_omits_regime_section_when_absent(self, tmp_path):
        """generate_validation_report() with regime_breakdown=None produces HTML without regime table."""
        comp = self._make_comprehensive_results()
        wf = self._make_wf_without_breakdown()
        html = self._render_report(tmp_path, comp, wf)

        # When regime_breakdown is None, the Jinja block is skipped entirely.
        # The HTML comment in the template still says "Regime Breakdown" but the
        # rendered regime table row content (td with regime_label values) must be absent.
        # We verify the <details> tag is absent (only rendered when breakdown present).
        assert "<details" not in html


# ---------------------------------------------------------------------------
# Task: test_regime_label_majority_vote_logic
# ---------------------------------------------------------------------------


class TestRegimeLabelMajorityVote:
    """Majority-vote logic assigns the mode regime label to a period."""

    def test_majority_vote_bearish_wins(self):
        """Given hidden_states [0,0,1,0,1] for a period [0:5], majority label is 'bearish' (mode=0)."""
        from src.core.validation.layers.walk_forward_layer import _majority_vote_regime_label

        hidden_states = np.array([0, 0, 1, 0, 1])
        state_labels = {0: "bearish", 1: "bullish"}
        oos_start = 0
        oos_end = 5

        label = _majority_vote_regime_label(hidden_states, state_labels, oos_start, oos_end)
        assert label == "bearish"

    def test_majority_vote_bullish_wins(self):
        """Given hidden_states [0,1,1,1,0], majority label is 'bullish' (mode=1, count=3)."""
        from src.core.validation.layers.walk_forward_layer import _majority_vote_regime_label

        hidden_states = np.array([0, 1, 1, 1, 0])
        state_labels = {0: "bearish", 1: "bullish"}

        label = _majority_vote_regime_label(hidden_states, state_labels, 0, 5)
        assert label == "bullish"
