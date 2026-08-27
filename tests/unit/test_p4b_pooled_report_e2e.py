"""P4b — the Phase 4 report survives the DEFAULT pooled path with a refused window.

Inherited P4a follow-up (project notes #1439, item 3): the pooled path and the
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

from src.core.validation.base.config_classes import WFPermutationLayerConfig
from src.core.validation.layers.wf_permutation_layer import WFPermutationLayer
from src.core.validation.results.wf_permutation_results import PooledVerdict, WindowRefusalReason
from src.preprocessing import MetricType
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
        html = generated.read_text()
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
        html = generated.read_text()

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
