"""
Tests for P11 (Wave 6) report visibility: renderers consume typed fields,
never recompute or infer a statistic.

Strict TDD: written before the renderer changes. Each test constructs a
typed result object with a deliberately identifiable value on the field a
renderer must display, and asserts the RENDERED output reflects that exact
field rather than something re-derived from other fields on the object.
"""

from pathlib import Path

import numpy as np

from src.core.result_types.metrics_results import DeflatedSharpeResult, MinBtlResult, ParticipationRatioResult
from src.core.result_types.optimization_results import OptimizationResult
from src.core.return_series import ReturnSeriesKind
from src.core.validation.results.monkey_test_results import (
    MonkeyPlacementResults,
    PlacementAlgorithm,
    ScoringProvenance,
)
from src.core.validation.results.permutation_results import PermutationFidelityResults
from src.simulation.calibration.report_types import GranularityResult

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_fidelity_result(**overrides) -> PermutationFidelityResults:
    """PermutationFidelityResults (P9) with distinguishable field values."""
    base = dict(
        test_statistic=1.2,
        p_value=0.04,
        confidence_interval=(-0.3, 0.9),
        effect_size=0.5,
        is_significant=True,
        n_samples=480,
        method="in_sample_overfitting_test_full_shuffle",
        recommendation="PASS",
        alpha=0.05,
        series_kind=ReturnSeriesKind.PER_TRADE,
        series_label="per-trade sharpe_ratio",
        n_permutations_attempted=500,
        search_procedure="HybridBayesianOptimizer",
        search_budget=200,
        compound_null_declaration="genuine in-sample edge, OR an equally powerful search finding it anyway",
        min_trades_filter_applied=True,
        trend=0.01,
        training_bias=0.02,
        skill=0.07,
        decomposition_metric_is_return_scale=True,
        decomposition_definition="total = trend + training_bias + skill (MCPT_TRN.CPP:357,371,385-394)",
        trend_per_return=0.0001,
        original_long_bars=120,
        original_short_bars=30,
    )
    base.update(overrides)
    return PermutationFidelityResults(**base)


def make_optimization_result(**overrides) -> OptimizationResult:
    base = dict(
        best_params={"fast": 10},
        best_metric_value=1.4,
        best_signals=None,
        best_backtest_result=None,
        best_strategy_returns=None,
        optimization_success=True,
        n_evaluations=64,
        objective_metric="sharpe_ratio",
    )
    base.update(overrides)
    return OptimizationResult(**base)


def make_deflated_sharpe(**overrides) -> DeflatedSharpeResult:
    base = dict(
        sr_hat=0.1132,
        skew=-0.2,
        kurtosis_raw=4.5,
        n_periods=1000,
        n_trials=46,
        sr_variance=0.001,
        expected_max_sr=0.35,
        sr0=0.35,
        dsr=0.9505,
    )
    base.update(overrides)
    return DeflatedSharpeResult(**base)


def make_min_btl(**overrides) -> MinBtlResult:
    base = dict(n_trials=46, sr_target=1.0, expected_max_sr=1.574598, min_btl_years=2.4794, upper_bound_years=15.0)
    base.update(overrides)
    return MinBtlResult(**base)


def make_participation_ratio(**overrides) -> ParticipationRatioResult:
    base = dict(n_eff=12.3, n_measured=46, avg_pairwise_correlation=0.42)
    base.update(overrides)
    return ParticipationRatioResult(**base)


def make_monkey_result(**overrides) -> MonkeyPlacementResults:
    base = dict(
        original_performance=0.08,
        percentile_rank=0.97,
        p_value=0.03,
        is_significant=True,
        random_distribution=None,
        n_random_strategies=999,
        recommendation="PASS",
        series_kind=ReturnSeriesKind.ALL_BARS,
        series_label="all-bars total_return",
        placement_algorithm=PlacementAlgorithm.SEGMENT_REPLACEMENT,
        n_segments=12,
        n_trades=14,
        n_reversals=2,
        duration_multiset=(3, 4, 5),
        segment_multiset=((1, 1, -1), (1,)),
        interior_gap_multiset=(2, 3),
        end_budget=5,
        long_short_mix=(80, 40),
        time_in_market_layout=0.55,
        transition_cost_units=28,
        layout_bars=220,
        placement_assignments=4.4e17,
        placement_distinct_layouts_lower_bound=7.63e12,
        random_seed=42,
        null_statistics=(0.01, 0.02, 0.03),
        granularity=GranularityResult(
            window_bars=220, b=999, distinct_count=812, alpha=0.05, resolves_alpha=True, generator_id="n1", seed=42
        ),
        compound_null_declaration="the timing of exposure has no selectivity, conditional on the operative structure",
        scoring_provenance=ScoringProvenance(
            scoring_function="run_backtest",
            series_kind=ReturnSeriesKind.ALL_BARS,
            n_scored_columns=1000,
            observed_column=0,
        ),
        p_min=0.001,
        n_valid=999,
        n_attempted=999,
        trade_durations_summary=(2, 4, 9),
    )
    base.update(overrides)
    return MonkeyPlacementResults(**base)


def make_strategy_info() -> dict:
    return {"name": "TestStrategy", "description": "Synthetic strategy for unit tests"}


# ---------------------------------------------------------------------------
# VT1/VT2/VT3/VT6/RS5/VT8 — Layer 2 (permutation) renders the P9 fidelity fields
# ---------------------------------------------------------------------------


class TestPermutationFidelityRendering:
    """The renderer must show the P9 typed fields verbatim, never re-derive them."""

    def test_summary_renders_series_kind_and_label_from_the_field(self):
        """VT6/RS5: series_kind/series_label come from the field, not inferred from method name."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        gen = PermutationReportGenerator()
        result = make_fidelity_result(series_kind=ReturnSeriesKind.PER_TRADE, series_label="per-trade sharpe_ratio")
        summary = gen._create_fidelity_panel(result)

        assert summary["series_kind"] == "per_trade"
        assert summary["series_label"] == "per-trade sharpe_ratio"

    def test_summary_renders_a_different_series_kind_verbatim(self):
        """Triangulation: a different field value produces a different render — proves consumption not a hardcode."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        gen = PermutationReportGenerator()
        result = make_fidelity_result(series_kind=ReturnSeriesKind.ALL_BARS, series_label="all-bars total_return")
        summary = gen._create_fidelity_panel(result)

        assert summary["series_kind"] == "all_bars"
        assert summary["series_label"] == "all-bars total_return"

    def test_summary_states_search_procedure_and_budget(self):
        """VT2: report states the search procedure and budget actually used."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        gen = PermutationReportGenerator()
        result = make_fidelity_result(search_procedure="HybridBayesianOptimizer", search_budget=321)
        summary = gen._create_fidelity_panel(result)

        assert summary["search_procedure"] == "HybridBayesianOptimizer"
        assert summary["search_budget"] == 321

    def test_summary_renders_none_search_budget_as_unknown_not_zero(self):
        """A None search_budget (Layer 1 cache unavailable) must never render as 0."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        gen = PermutationReportGenerator()
        result = make_fidelity_result(search_budget=None)
        summary = gen._create_fidelity_panel(result)

        assert summary["search_budget"] is None
        assert summary["search_budget_display"] == "Unknown"

    def test_summary_states_compound_null_declaration(self):
        """VT3: the compound-null declaration for Layer 2 renders verbatim."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        gen = PermutationReportGenerator()
        declaration = "a very specific and identifiable declaration string 12345"
        result = make_fidelity_result(compound_null_declaration=declaration)
        summary = gen._create_fidelity_panel(result)

        assert summary["compound_null_declaration"] == declaration

    def test_summary_renders_the_m5_decomposition_triplet(self):
        """VT1: trend/training_bias/skill come straight from the typed fields, and sum to total."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        gen = PermutationReportGenerator()
        result = make_fidelity_result(trend=0.011, training_bias=0.022, skill=0.033)
        summary = gen._create_fidelity_panel(result)

        assert summary["trend_fmt"] == "0.0110"
        assert summary["training_bias_fmt"] == "0.0220"
        assert summary["skill_fmt"] == "0.0330"
        np.testing.assert_allclose(
            result.trend + result.training_bias + result.skill, 0.011 + 0.022 + 0.033, atol=1e-12
        )

    def test_summary_renders_nan_decomposition_as_not_computed(self):
        """Degenerate decomposition (NaN fields) must render 'Not computed', never '0.0000'."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        gen = PermutationReportGenerator()
        result = make_fidelity_result(trend=float("nan"), training_bias=float("nan"), skill=float("nan"))
        summary = gen._create_fidelity_panel(result)

        assert summary["decomposition_computed"] is False
        assert summary["trend_fmt"] == "Not computed"

    def test_summary_reports_attempted_vs_valid_replicates(self):
        """VT8: reduced evidence is visible — n_samples (valid) vs n_permutations_attempted."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        gen = PermutationReportGenerator()
        result = make_fidelity_result(n_samples=300, n_permutations_attempted=500)
        summary = gen._create_fidelity_panel(result)

        assert summary["n_valid"] == 300
        assert summary["n_attempted"] == 500
        assert summary["n_failed"] == 200

    def test_summary_falls_back_gracefully_on_legacy_permutation_results(self):
        """A legacy (pre-P9) PermutationResults, lacking the new fields, must not raise."""
        from src.core.result_types.tester_results import PermutationResults
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        gen = PermutationReportGenerator()
        legacy = PermutationResults(
            test_statistic=1.0,
            p_value=0.1,
            confidence_interval=(-1.0, 1.0),
            effect_size=0.2,
            is_significant=False,
            n_samples=100,
            method="legacy",
        )
        summary = gen._create_fidelity_panel(legacy)

        assert summary["compound_null_declaration"] == ""
        assert summary["search_procedure"] == ""

    def test_generate_phase_report_wires_fidelity_panel_into_context(self, tmp_path):
        """The generator actually calls the panel builder and threads it through generate_report."""
        from unittest.mock import patch

        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        gen = PermutationReportGenerator()
        result = make_fidelity_result()
        captured = {}

        original_generate_report = gen.generate_report

        def spy(template_name, output_path, context):
            captured.update(context)
            return original_generate_report(template_name, output_path, context)

        with patch.object(gen, "generate_report", side_effect=spy):
            gen.generate_phase_report(result, tmp_path / "report.html", make_strategy_info())

        assert "fidelity_panel" in captured
        assert captured["fidelity_panel"]["compound_null_declaration"] == result.compound_null_declaration

    def test_generate_phase_report_renders_the_compound_null_declaration_in_html(self, tmp_path):
        """End-to-end: the compound-null declaration in the panel dict must
        actually reach the produced HTML, not just the context passed to the
        template engine."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        gen = PermutationReportGenerator()
        declaration = "a very specific and identifiable declaration string 67890"
        result = make_fidelity_result(compound_null_declaration=declaration)
        output_path = tmp_path / "permutation_report.html"

        gen.generate_phase_report(result, output_path, make_strategy_info())

        html = output_path.read_text(encoding="utf-8")
        assert declaration in html


# ---------------------------------------------------------------------------
# VT6/RS5 — Layer 1 (optimization) DSR/N_eff triplet next to raw Sharpe
# ---------------------------------------------------------------------------


class TestOptimizationDeflationRendering:
    def test_deflation_panel_renders_dsr_triplet_from_typed_fields(self):
        """VT6/RS5: DSR, its N_eff, and raw sr_hat render together from the typed results."""
        from src.visualization.generators.phase_generators.optimization_report_generator import (
            OptimizationReportGenerator,
        )

        gen = OptimizationReportGenerator()
        result = make_optimization_result(
            deflated_sharpe=make_deflated_sharpe(sr_hat=0.1132, dsr=0.9004),
            min_btl=make_min_btl(min_btl_years=2.4794),
            participation_ratio=make_participation_ratio(n_eff=12.3, n_measured=46),
        )
        panel = gen._create_deflation_panel(result)

        assert panel["sr_hat_fmt"] == "0.1132"
        assert panel["dsr_fmt"] == "0.9004"
        assert panel["n_eff_fmt"] == "12.30"
        assert panel["n_measured"] == 46
        assert panel["min_btl_years_fmt"] == "2.4794"

    def test_deflation_panel_renders_a_different_dsr_verbatim(self):
        """Triangulation: a different DSR value renders a different display string."""
        from src.visualization.generators.phase_generators.optimization_report_generator import (
            OptimizationReportGenerator,
        )

        gen = OptimizationReportGenerator()
        result = make_optimization_result(deflated_sharpe=make_deflated_sharpe(sr_hat=0.55, dsr=0.6789))
        panel = gen._create_deflation_panel(result)

        assert panel["sr_hat_fmt"] == "0.5500"
        assert panel["dsr_fmt"] == "0.6789"

    def test_deflation_panel_reports_absence_honestly_when_not_computed(self):
        """When deflated_sharpe/min_btl/participation_ratio are all None, the panel must say so
        explicitly rather than inventing zeros — the renderer never computes statistics."""
        from src.visualization.generators.phase_generators.optimization_report_generator import (
            OptimizationReportGenerator,
        )

        gen = OptimizationReportGenerator()
        result = make_optimization_result(deflated_sharpe=None, min_btl=None, participation_ratio=None)
        panel = gen._create_deflation_panel(result)

        assert panel["deflated_sharpe_available"] is False
        assert panel["min_btl_available"] is False
        assert panel["participation_ratio_available"] is False

    def test_generate_phase_report_renders_deflation_panel_context_in_html(self, tmp_path):
        """End-to-end: MinBTL's sr_target and upper bound, and the DSR inputs
        (expected_max_sr, skew, kurtosis_raw, n_periods), must actually reach
        the produced HTML — a dead context key a template never references
        stays invisible to a reader no matter how faithfully the panel dict
        is built."""
        from src.visualization.generators.phase_generators.optimization_report_generator import (
            OptimizationReportGenerator,
        )

        gen = OptimizationReportGenerator()
        result = make_optimization_result(
            deflated_sharpe=make_deflated_sharpe(
                expected_max_sr=0.4321, skew=-0.6789, kurtosis_raw=5.4321, n_periods=777
            ),
            min_btl=make_min_btl(sr_target=1.2345, upper_bound_years=9.8765),
        )
        output_path = tmp_path / "optimization_report.html"

        gen.generate_phase_report(result, output_path, make_strategy_info())

        html = output_path.read_text(encoding="utf-8")
        assert "1.2345" in html  # MinBTL sr_target
        assert "9.8765" in html  # MinBTL upper_bound_years
        assert "0.4321" in html  # DSR expected_max_sr
        assert "-0.6789" in html  # DSR skew
        assert "5.4321" in html  # DSR kurtosis_raw
        assert "777" in html  # DSR n_periods


# ---------------------------------------------------------------------------
# VT1/VT3/VT8 — monkey test compound-null declaration and reduced-evidence
# ---------------------------------------------------------------------------


class TestMonkeyTestReportGenerator:
    def test_generator_can_be_imported(self):
        from src.visualization.generators.phase_generators.monkey_test_report_generator import (
            MonkeyTestReportGenerator,
        )

        assert MonkeyTestReportGenerator is not None

    def test_summary_states_compound_null_declaration(self):
        """VT3: the monkey test's compound-null declaration renders verbatim."""
        from src.visualization.generators.phase_generators.monkey_test_report_generator import (
            MonkeyTestReportGenerator,
        )

        gen = MonkeyTestReportGenerator()
        declaration = "monkey-specific declaration text distinguishable-98765"
        result = make_monkey_result(compound_null_declaration=declaration)
        summary = gen._create_monkey_summary(result)

        assert summary["compound_null_declaration"] == declaration

    def test_summary_renders_reduced_evidence_counts_and_p_min(self):
        """VT8: n_valid/n_attempted and the risen p_min floor render from the typed fields."""
        from src.visualization.generators.phase_generators.monkey_test_report_generator import (
            MonkeyTestReportGenerator,
        )

        gen = MonkeyTestReportGenerator()
        result = make_monkey_result(n_valid=600, n_attempted=1000, p_min=1.0 / 601.0)
        summary = gen._create_monkey_summary(result)

        assert summary["n_valid"] == 600
        assert summary["n_attempted"] == 1000
        assert summary["n_failed"] == 400
        assert summary["p_min_fmt"] == f"{1.0 / 601.0:.4f}"

    def test_summary_renders_not_validatable_reason(self):
        """A NOT_VALIDATABLE recommendation renders as a neutral state, not a red FAIL."""
        from src.visualization.generators.phase_generators.monkey_test_report_generator import (
            MonkeyTestReportGenerator,
        )

        gen = MonkeyTestReportGenerator()
        result = make_monkey_result(recommendation="NOT_VALIDATABLE", is_significant=False)
        summary = gen._create_monkey_summary(result)

        assert summary["verdict_class"] == "neutral"
        assert summary["verdict"] == "NOT_VALIDATABLE"

    def test_generate_phase_report_writes_html_file(self, tmp_path):
        """End-to-end: the generator writes a real HTML file from the typed result."""
        from src.visualization.generators.phase_generators.monkey_test_report_generator import (
            MonkeyTestReportGenerator,
        )

        gen = MonkeyTestReportGenerator()
        result = make_monkey_result()
        output_path = tmp_path / "monkey_report.html"

        returned = gen.generate_phase_report(result, output_path, make_strategy_info())

        assert isinstance(returned, Path)
        assert returned.exists()
        html = returned.read_text(encoding="utf-8")
        assert result.compound_null_declaration in html


# ---------------------------------------------------------------------------
# VT7 — overall summary reads "4 formal gates + 1 descriptive consistency panel"
# ---------------------------------------------------------------------------


class TestValidationSummaryGatePanel:
    def test_gate_panel_summary_uses_the_exact_phrase(self):
        """VT7: the phrase is exact, not paraphrased, so it is grep-able in the report."""
        from src.visualization.generators.validation_generator import ValidationReportGenerator

        gen = ValidationReportGenerator()
        assert gen._gate_panel_summary() == "4 formal gates + 1 descriptive consistency panel"

    def test_generate_validation_report_renders_the_gate_panel_phrase_in_html(self, tmp_path):
        """End-to-end: the exact grep-able phrase must reach the produced HTML,
        not just the context dict the template may or may not consume."""
        from src.core.result_types.tester_results import ComprehensiveResults
        from src.visualization.generators.validation_generator import ValidationReportGenerator

        gen = ValidationReportGenerator()
        result = ComprehensiveResults()
        output_path = tmp_path / "validation_report.html"

        gen.generate_validation_report(result, output_path)

        html = output_path.read_text(encoding="utf-8")
        assert "4 formal gates + 1 descriptive consistency panel" in html


# ---------------------------------------------------------------------------
# VT9/EC7 — standing limitations surfaced on every report
# ---------------------------------------------------------------------------


class TestStandingLimitations:
    def test_standing_limitations_names_all_three_caveats(self):
        """VT9/EC7: calibration coverage, the reproducibility break, and characterized
        distortion under non-exchangeable dynamics are all present, not silently dropped."""
        from src.visualization.generators.validation_generator import ValidationReportGenerator

        gen = ValidationReportGenerator()
        limitations = gen._extract_standing_limitations()

        assert "N1" in limitations["calibration_coverage_caveat"] and "N6" in limitations["calibration_coverage_caveat"]
        assert "Contract A" in limitations["reproducibility_break"]
        assert "non-exchangeable" in limitations["non_exchangeable_distortion"].lower()

    def test_generate_validation_report_renders_all_three_caveats_in_html(self, tmp_path):
        """End-to-end: all three standing-limitations strings must reach the
        produced HTML, not just the context dict the template may drop."""
        from src.core.result_types.tester_results import ComprehensiveResults
        from src.visualization.generators.validation_generator import ValidationReportGenerator

        gen = ValidationReportGenerator()
        result = ComprehensiveResults()
        output_path = tmp_path / "validation_report.html"

        gen.generate_validation_report(result, output_path)

        # The Jinja env auto-escapes HTML (quotes/apostrophes), so match on
        # substrings the caveat strings carry that survive escaping intact.
        html = output_path.read_text(encoding="utf-8")
        assert "N1-N6" in html and "null_generators.py" in html
        assert "Contract A" in html and "signal-to-position timing by one bar" in html
        assert "non-exchangeable dynamics" in html and "distortion_ratio" in html


# ---------------------------------------------------------------------------
# VT5 — the autocorrelation pre-flight ladder renders prominently, all 3 tiers
# ---------------------------------------------------------------------------


class TestAutocorrTierProminence:
    def test_escalate_block_gets_a_distinct_css_class_from_proceed(self):
        """An escalation must be visually distinguishable from the clean case,
        not just a different word in the same plain table cell."""
        from src.visualization.generators.phase_generators.wf_permutation_report_generator import (
            WFPermutationReportGenerator,
        )

        gen = WFPermutationReportGenerator()
        assert gen._autocorr_tier_class("proceed") == "tier-proceed"
        assert gen._autocorr_tier_class("escalate_block") == "tier-escalate"
        assert gen._autocorr_tier_class("not_validatable") == "tier-refused"

    def test_period_table_carries_the_tier_class_per_row(self):
        """Triangulation: the per-window table row itself carries the class,
        derived from that row's own tier, not a fixed value."""
        from src.visualization.generators.phase_generators.wf_permutation_report_generator import (
            WFPermutationReportGenerator,
        )

        gen = WFPermutationReportGenerator()
        rows = [
            {"period": 1, "refusal_reason": None, "autocorr_tier": "proceed"},
            {"period": 2, "refusal_reason": None, "autocorr_tier": "escalate_block"},
        ]
        table = gen._build_period_table(rows)

        assert table[0]["autocorr_tier_class"] == "tier-proceed"
        assert table[1]["autocorr_tier_class"] == "tier-escalate"

    def test_missing_autocorr_tier_gets_neutral_class_not_green(self):
        """A legacy record with no autocorr_tier field must never render as
        the clean-window green (tier-proceed) — that would silently claim a
        pre-flight tier the producer never recorded."""
        from src.visualization.generators.phase_generators.wf_permutation_report_generator import (
            WFPermutationReportGenerator,
        )

        gen = WFPermutationReportGenerator()
        rows = [{"period": 1, "refusal_reason": None}]  # no autocorr_tier key

        table = gen._build_period_table(rows)

        assert table[0]["autocorr_tier_class"] == "tier-unknown"
        assert table[0]["autocorr_tier_class"] != "tier-proceed"
        assert gen._autocorr_tier_class("unknown") == "tier-unknown"

    def test_generate_phase_report_renders_the_unknown_tier_badge_class_in_html(self, tmp_path):
        """End-to-end: a legacy window with no autocorr_tier field must render
        with the neutral badge class in the produced HTML, not the green
        tier-proceed class."""
        from conftest import make_pooled_verdict

        from src.core.result_types.tester_results import (
            PermutationInterpretation,
            WalkForwardPermutationResults,
            WalkForwardResults,
            WalkForwardStatisticalTests,
            WalkForwardSummaryStats,
        )
        from src.core.validation.results.wf_permutation_results import (
            COMPOSITE_NULL_DECLARATION,
            PooledOOSPermutationResult,
            PooledVerdict,
        )
        from src.visualization.generators.phase_generators.wf_permutation_report_generator import (
            WFPermutationReportGenerator,
        )

        verdict = make_pooled_verdict(verdict=PooledVerdict.PASS, p_value=0.0476)
        wf_results = WalkForwardResults(
            oos_results=[],
            n_periods=1,
            window_type="rolling",
            summary_stats=WalkForwardSummaryStats(
                mean_oos_performance=0.05,
                std_oos_performance=0.02,
                min_oos_performance=-0.01,
                max_oos_performance=0.12,
                positive_periods=1,
                total_periods=1,
                valid_periods=1,
                nan_periods=0,
            ),
            statistical_tests=WalkForwardStatisticalTests(),
            parameter_stability=[],
            recommendation="DESCRIPTIVE",
        )
        pooled = PooledOOSPermutationResult(
            observed_statistic=verdict.observed_statistic,
            pooled_p_value=verdict.p_value,
            n_permutations=20,
            pooled_statistic_name=verdict.statistic_name,
            n_windows=verdict.n_windows_pooled,
            is_significant=verdict.is_significant,
            null_statistics=list(np.random.default_rng(1).normal(0.0, 0.05, 20)),
            n_valid_permutations=verdict.n_valid_replicates,
            n_attempted_permutations=verdict.n_attempted_replicates,
            p_min=verdict.p_min,
            series_kind=verdict.series_kind,
            autocorr_decisions=list(verdict.autocorr_decisions),
            verdict=verdict,
        )
        interpretation = PermutationInterpretation(
            recommendation=verdict.verdict.value,
            interpretation="Pooled OOS total_return",
            robustness_score=0.95,
            statistical_confidence=0.95,
        )
        # A legacy window record with no "autocorr_tier" key at all.
        legacy_window = {
            "period": 1,
            "original_oos_performance": 0.01,
            "permuted_performances": [0.0] * 20,
            "permuted_mean": 0.0,
            "permuted_std": 0.01,
            "effect_size": 0.5,
            "refusal_reason": None,
            "n_permutations": 20,
            "n_valid_permutations": 20,
            "failed_permutations": 0,
            "degenerate_permutations": 0,
            "oos_size": 60,
            "observed_total_return": 0.02,
            "permuted_total_returns": [0.0] * 20,
            "composite_null_declaration": COMPOSITE_NULL_DECLARATION,
        }
        results = WalkForwardPermutationResults(
            original_walk_forward=wf_results,
            permutation_results=[legacy_window],
            aggregate_analysis=None,
            interpretation=interpretation,
            pooled_analysis=pooled,
        )

        gen = WFPermutationReportGenerator()
        output_path = tmp_path / "wf_permutation_report.html"
        gen.generate_phase_report(results, output_path, make_strategy_info())

        html = output_path.read_text(encoding="utf-8")
        assert 'class="autocorr-badge tier-unknown"' in html
        assert 'class="autocorr-badge tier-proceed"' not in html
