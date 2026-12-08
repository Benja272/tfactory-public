"""P4b — the Phase 4 report survives the DEFAULT pooled path with a refused window.

Inherited P4a follow-up (P4a review, item 3): the pooled path and the
refused-window path were each covered on their own, and their COMBINATION was
not. That is the combination production runs, because pooled aggregation is the
default and the pre-flight ladder refuses a window on real data regularly. Both
of P4a's report crashes were exactly this shape — a `None` where the chart
builders expected a float — and `_generate_phase_report` swallows every
exception, so a crash there shows up only as a missing HTML file rather than as
a failing run.

The assertions are end to end on purpose: the layer's own report hook, the
generator, and the template together, with the file read back.
"""

import pytest
from conftest import make_ladder_decision

from src.core.result_types.tester_results import (
    PermutationInterpretation,
    WalkForwardPermutationResults,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from src.core.validation.base.config_classes import WFPermutationLayerConfig
from src.core.validation.layers import wf_permutation_layer as l4_module
from src.core.validation.layers.wf_permutation_layer import WFPermutationLayer
from src.core.validation.results.wf_permutation_results import (
    PooledRefusalReason,
    PooledVerdict,
    WindowRefusalReason,
)
from src.preprocessing import MetricType
from src.simulation.autocorr_detection import AutocorrTier
from src.visualization.generators.phase_generators.wf_permutation_report_generator import (
    REFUSED_LABEL,
    WFPermutationReportGenerator,
)

pytestmark = pytest.mark.fast


def _run_layer4(context, **overrides):
    config = WFPermutationLayerConfig(
        n_permutations=overrides.pop("n_permutations", 19),
        metric=overrides.pop("metric", MetricType.ROMAD),
        enable_cache=False,
        **overrides,
    )
    layer = WFPermutationLayer()
    context.get_memory_cache().pop(layer.cache_key, None)
    return layer.execute(context=context, config=config), config


@pytest.fixture(scope="module")
def pooled_result_with_a_refused_window(p4b_context_many_folds):
    """A DEFAULT pooled run over a fixture that MIXES ladder tiers."""
    result, _ = _run_layer4(p4b_context_many_folds, n_permutations=19)
    return result


class TestPooledReportWithARefusedWindow:
    def test_the_fixture_actually_mixes_pooled_and_refused_windows(self, pooled_result_with_a_refused_window):
        """Without both states present the test proves nothing about either."""
        windows = pooled_result_with_a_refused_window.window_results
        refused = [w for w in windows if w.refusal_reason is not None]
        pooled = [w for w in windows if w.refusal_reason is None]
        assert refused, "fixture no longer contains a window the ladder refused"
        assert pooled, "fixture no longer contains a window that reached the pooled stream"
        assert all(w.refusal_reason is WindowRefusalReason.AUTOCORRELATION_PREFLIGHT for w in refused)

    def test_the_verdict_is_computed_over_the_pooled_windows_only(self, pooled_result_with_a_refused_window):
        verdict = pooled_result_with_a_refused_window.pooled_verdict
        windows = pooled_result_with_a_refused_window.window_results
        assert verdict.n_windows_pooled == sum(1 for w in windows if w.refusal_reason is None)
        assert verdict.n_windows_refused == sum(1 for w in windows if w.refusal_reason is not None)
        assert verdict.n_windows_refused > 0
        assert len(verdict.autocorr_decisions) == verdict.n_windows_pooled

    def test_the_generator_writes_the_html(self, pooled_result_with_a_refused_window, tmp_path):
        generated = WFPermutationReportGenerator().generate_phase_report(
            wf_permutation_results=pooled_result_with_a_refused_window,
            output_path=tmp_path / "phase4_wf_permutation.html",
            strategy_info={"name": "TestStrategy", "description": "", "parameters": {}},
        )

        assert generated.exists(), "no Phase 4 HTML was produced for a pooled run with a refused window"
        html = generated.read_text(encoding="utf-8")
        assert len(html) > 0
        assert REFUSED_LABEL in html, (
            "the refused window was dropped silently — it must be rendered as its own labelled category"
        )

    def test_the_legend_describes_the_pooled_verdict_not_per_window_gates(
        self, pooled_result_with_a_refused_window, tmp_path
    ):
        """The report must not promise machinery the layer no longer runs."""
        generated = WFPermutationReportGenerator().generate_phase_report(
            wf_permutation_results=pooled_result_with_a_refused_window,
            output_path=tmp_path / "legend.html",
            strategy_info={"name": "TestStrategy", "description": "", "parameters": {}},
        )
        html = generated.read_text(encoding="utf-8")

        assert "One test, one verdict" in html
        assert "no per-window p-values" in html
        # The deleted machinery must not appear as a RENDERED ARTEFACT — a
        # corrected-p column, a BH-FDR tag or a significance-rate gauge. The
        # legend does name Benjamini-Hochberg once, to say it is not run; that
        # is a statement about the method, not an offer of its output.
        assert "Corrected p-value" not in html
        assert "BH-FDR" not in html
        assert "Significance Rate" not in html
        assert "Raw p-value" not in html
        # The narrow-null scope and the compound-null declaration are rendered,
        # not implied: they are the two sentences that say what a rejection here
        # does and does not license.
        assert "edge OR intra-window non-exchangeability" in html
        assert "these parameters, chosen this way" in html

    def test_the_layer_publishes_the_report_path_on_the_default_pooled_path(self, p4b_context_many_folds, tmp_path):
        """The layer's own hook: it catches every exception, so a crash inside
        it shows up ONLY as a missing `detailed_report_path`.
        """
        context = p4b_context_many_folds
        original_output_dir = context.output_dir
        original_flag = context.enable_phase_reports
        context.output_dir = tmp_path
        context.enable_phase_reports = True
        try:
            result, _ = _run_layer4(context, n_permutations=8)
        finally:
            context.output_dir = original_output_dir
            context.enable_phase_reports = original_flag

        assert any(w.refusal_reason is not None for w in result.window_results), (
            "fixture no longer refuses a window — the combination under test is not exercised"
        )
        assert result.pooled_verdict.verdict in (PooledVerdict.PASS, PooledVerdict.FAIL, PooledVerdict.NOT_VALIDATABLE)
        assert result.detailed_report_path, "the layer produced no Phase 4 report path"
        from pathlib import Path

        assert Path(result.detailed_report_path).exists()


def _refuse_every_window(monkeypatch):
    """Make the DG8 pre-flight ladder refuse every window it is handed."""

    class RefusingGate:
        @staticmethod
        def evaluate(series, significance_level):
            return make_ladder_decision(AutocorrTier.NOT_VALIDATABLE)

    monkeypatch.setattr(l4_module, "AutocorrelationGate", RefusingGate)


class TestEveryWindowRefused:
    """ALL_WINDOWS_REFUSED — the first test this branch has ever had.

    The verdict is COMPUTED for this run and then has to survive: the layer used
    to drop the result object that carries it, which left the report with no
    verdict at all and killed the Phase 4 HTML inside an exception handler that
    prints and returns None.
    """

    @pytest.fixture(scope="class")
    def refused_run(self, p4b_context, request):
        monkeypatch = pytest.MonkeyPatch()
        request.addfinalizer(monkeypatch.undo)
        _refuse_every_window(monkeypatch)
        result, _ = _run_layer4(p4b_context, n_permutations=9)
        return result

    def test_every_window_was_refused(self, refused_run):
        assert refused_run.window_results
        assert all(
            w.refusal_reason is WindowRefusalReason.AUTOCORRELATION_PREFLIGHT for w in refused_run.window_results
        )

    def test_the_verdict_survives_the_refusal(self, refused_run):
        assert refused_run.pooled_analysis is not None, "the computed verdict was dropped and is unrecoverable"
        verdict = refused_run.pooled_verdict
        assert verdict is not None
        assert verdict.verdict is PooledVerdict.NOT_VALIDATABLE
        assert verdict.refusal_reason is PooledRefusalReason.ALL_WINDOWS_REFUSED
        assert verdict.n_windows_pooled == 0
        assert verdict.n_windows_refused == len(refused_run.window_results)

    def test_no_number_is_invented_for_a_test_that_never_ran(self, refused_run):
        verdict = refused_run.pooled_verdict
        assert verdict.p_value is None
        assert verdict.observed_statistic is None, "an empty pooled stream has no observed statistic to report"
        # These are the values that get PICKLED into the persistent cache.
        assert refused_run.pooled_analysis.pooled_p_value is None
        assert refused_run.pooled_analysis.observed_statistic is None
        assert refused_run.pooled_analysis.is_significant is None

    def test_the_phase_4_html_exists_and_states_the_refusal(self, refused_run, tmp_path):
        generated = WFPermutationReportGenerator().generate_phase_report(
            wf_permutation_results=refused_run,
            output_path=tmp_path / "phase4_all_refused.html",
            strategy_info={"name": "TestStrategy", "description": "", "parameters": {}},
        )
        assert generated.exists(), "no Phase 4 HTML was produced for an all-refused run"
        html = generated.read_text(encoding="utf-8")
        assert "NOT_VALIDATABLE" in html
        assert "all windows refused" in html
        assert "could <strong>not be run</strong>" in html
        # The observed-statistic card: "N/A", never a rendered 0.0000 that a
        # reader would take for a measured flat pooled return.
        assert '<div class="stat-number">N/A</div>' in html


class TestARefusedRunFabricatesNoScore:
    """B.W2 / A.NEW-3 / A.NEW-4 — the numbers BESIDE the honest "N/A" card.

    Round 1 fixed the stat cards and left the interpretation card alone, so the
    same refused page still printed Robustness Score 0.0000, Statistical
    Confidence 0.0000, a 0% confidence bar, a "LOW" confidence level and red
    fail-card styling. A reader who scrolled past the banner saw a strategy
    scored at rock bottom, which is a measurement the run never made.
    """

    @pytest.fixture(scope="class")
    def refused_run(self, p4b_context, request):
        monkeypatch = pytest.MonkeyPatch()
        request.addfinalizer(monkeypatch.undo)
        _refuse_every_window(monkeypatch)
        result, _ = _run_layer4(p4b_context, n_permutations=9)
        return result

    @pytest.fixture(scope="class")
    def refused_html(self, refused_run, tmp_path_factory):
        generated = WFPermutationReportGenerator().generate_phase_report(
            wf_permutation_results=refused_run,
            output_path=tmp_path_factory.mktemp("refused") / "phase4.html",
            strategy_info={"name": "TestStrategy", "description": "", "parameters": {}},
        )
        return generated.read_text(encoding="utf-8")

    def test_the_interpretation_reports_no_score_at_all(self, refused_run):
        interpretation = refused_run.interpretation
        assert interpretation.recommendation == "NOT_VALIDATABLE"
        assert interpretation.robustness_score is None, "a refused run was scored 0.0 — that is a measurement"
        assert interpretation.statistical_confidence is None

    def test_the_confidence_level_is_not_graded_low(self, refused_run):
        assert refused_run.interpretation.confidence_level != "LOW", (
            "an absent confidence was graded on the scale it never entered"
        )

    def test_the_interpretation_card_prints_no_fabricated_zeros(self, refused_html):
        card = refused_html[refused_html.index("Interpretation &amp; Recommendation") :]
        assert "0.0000" not in card, "the refused interpretation card still renders a measured-looking 0.0000"
        assert "N/A" in card

    def test_the_refused_card_carries_no_confidence_bar(self, refused_html):
        card = refused_html[refused_html.index("Interpretation &amp; Recommendation") :]
        assert "confidence-bar-fill" not in card, "a 0%-wide bar is still a bar drawn off no measurement"

    def test_the_refused_card_is_not_styled_as_a_failure(self, refused_html):
        assert "interpretation-card fail-card" not in refused_html, "NOT_VALIDATABLE was painted with the FAIL styling"

    def test_a_refused_window_reports_no_effect_size(self, refused_run):
        """Its null is all-NaN, so there is nothing for the observation to stand
        against — 0.0 there reads as a measured null effect."""
        for row in refused_run.permutation_results:
            if row["refusal_reason"] is not None:
                assert row["effect_size"] is None

    def test_the_refused_rows_render_no_effect_size(self, refused_html):
        assert "<td>0.0000</td>" not in refused_html


class TestTheRefusalBannerMatchesWhatWasMeasured:
    """A.NEW-3 — the banner claimed "no observed statistic" for every refusal.

    Only an EMPTY pooled stream has no observed statistic. A run refused after
    the pool was measured (attrition, a degenerate null, insufficient
    granularity) does have one, and the stat card renders it — so the banner and
    the card contradicted each other on the same page.
    """

    @pytest.fixture(scope="class")
    def granularity_refused(self, p4b_context_many_folds):
        result, _ = _run_layer4(p4b_context_many_folds, n_permutations=9)
        return result

    def test_the_fixture_is_refused_with_the_pool_measured(self, granularity_refused):
        verdict = granularity_refused.pooled_verdict
        assert verdict.verdict is PooledVerdict.NOT_VALIDATABLE
        assert verdict.refusal_reason is PooledRefusalReason.INSUFFICIENT_GRANULARITY
        assert verdict.observed_statistic is not None
        assert verdict.p_value is None

    def test_the_banner_does_not_deny_a_statistic_the_page_reports(self, granularity_refused, tmp_path):
        html = (
            WFPermutationReportGenerator()
            .generate_phase_report(
                wf_permutation_results=granularity_refused,
                output_path=tmp_path / "phase4_granularity.html",
                strategy_info={"name": "TestStrategy", "description": "", "parameters": {}},
            )
            .read_text(encoding="utf-8")
        )
        banner = html[html.index('<div class="verdict-banner">') : html.index('<div class="stats-overview">')]
        assert "no p-value" in banner
        assert "no observed statistic" not in banner, (
            "the banner denied an observed statistic the stat card renders three lines later"
        )

    def test_an_empty_stream_banner_still_says_there_is_no_statistic(self, p4b_context, tmp_path, request):
        monkeypatch = pytest.MonkeyPatch()
        request.addfinalizer(monkeypatch.undo)
        _refuse_every_window(monkeypatch)
        result, _ = _run_layer4(p4b_context, n_permutations=9)

        html = (
            WFPermutationReportGenerator()
            .generate_phase_report(
                wf_permutation_results=result,
                output_path=tmp_path / "phase4_empty.html",
                strategy_info={"name": "TestStrategy", "description": "", "parameters": {}},
            )
            .read_text(encoding="utf-8")
        )
        banner = html[html.index('<div class="verdict-banner">') : html.index('<div class="stats-overview">')]
        assert "no observed statistic" in banner


class TestNoTestableWindows:
    @pytest.fixture(scope="class")
    def empty_run(self, p4b_context, request):
        monkeypatch = pytest.MonkeyPatch()
        request.addfinalizer(monkeypatch.undo)
        monkeypatch.setattr(WFPermutationLayer, "build_window_artifacts", lambda self, context: [])
        result, _ = _run_layer4(p4b_context, n_permutations=9)
        return result

    def test_nothing_was_refused_because_nothing_existed(self, empty_run):
        verdict = empty_run.pooled_verdict
        assert verdict.refusal_reason is PooledRefusalReason.NO_TESTABLE_WINDOWS
        assert verdict.observed_statistic is None
        assert verdict.p_value is None

    def test_the_phase_4_html_exists_and_states_the_refusal(self, empty_run, tmp_path):
        generated = WFPermutationReportGenerator().generate_phase_report(
            wf_permutation_results=empty_run,
            output_path=tmp_path / "phase4_no_windows.html",
            strategy_info={"name": "TestStrategy", "description": "", "parameters": {}},
        )
        html = generated.read_text(encoding="utf-8")
        assert "no testable windows" in html
        assert '<div class="stat-number">N/A</div>' in html


class TestNoPooledVerdictAtAll:
    def test_a_result_without_a_pooled_analysis_renders_an_explicit_page(self, tmp_path):
        """The legacy `tester.py` shape: no pooled analysis, so no verdict.

        The template read `verdict_summary.alpha` unconditionally and raised a
        jinja2 UndefinedError, which `_generate_phase_report` swallowed.
        """
        results = WalkForwardPermutationResults(
            original_walk_forward=WalkForwardResults(
                oos_results=[],
                n_periods=0,
                window_type="incremental",
                summary_stats=WalkForwardSummaryStats(),
                statistical_tests=WalkForwardStatisticalTests(),
                parameter_stability=[],
                recommendation="",
            ),
            permutation_results=[],
            aggregate_analysis=None,
            interpretation=PermutationInterpretation(
                recommendation="NOT_VALIDATABLE",
                interpretation="no pooled verdict",
                robustness_score=0.0,
                statistical_confidence=0.0,
            ),
            pooled_analysis=None,
        )

        generated = WFPermutationReportGenerator().generate_phase_report(
            wf_permutation_results=results,
            output_path=tmp_path / "phase4_unavailable.html",
            strategy_info={"name": "TestStrategy", "description": "", "parameters": {}},
        )
        assert generated.exists()
        assert "No pooled verdict" in generated.read_text(encoding="utf-8")
