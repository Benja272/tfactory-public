"""Portfolio panel report rendering (VT11-VT13).

Drives the REAL render path: an actual pipeline run produces the typed panel
results, the real generator renders real Jinja2 templates to a real HTML
file on disk, and assertions match against the produced markup -- never
against a mock or a hand-built context dict (the P11 lesson).
"""

import dataclasses

import pytest
from fixtures.synthetic_scanner import (
    SCANNER_STRATEGY_GRID,
    ThresholdContinuationScanner,
    build_known_edge_universe,
)

from src.core.validation.base.config_classes import (
    PortfolioValidationConfig,
    WalkForwardLayerConfig,
    WFPermutationLayerConfig,
)
from src.core.validation.layers.walk_forward_layer import BootstrapStatus
from src.core.validation.layers.wf_permutation_layer import (
    PooledRefusalReason,
    PortfolioPooledResult,
    PortfolioPooledVerdict,
)
from src.core.validation.orchestrator import ValidationOrchestrator
from src.core.validation.results.wf_permutation_results import PooledVerdict
from src.preprocessing import MultiMarketOHLC
from src.visualization.generators.portfolio_validation_generator import PortfolioValidationReportGenerator


def _build_orchestrator(n_assets=4, n_bars=400, **portfolio_kwargs):
    markets = [m.slice_by_index(0, n_bars) for m in build_known_edge_universe()[:n_assets]]
    universe = MultiMarketOHLC(markets)
    return ValidationOrchestrator(
        data=markets[0],
        strategy_class=ThresholdContinuationScanner,
        optimizer=None,
        enable_persistent_cache=False,
        random_state=99,
        universe=universe,
        portfolio_config=PortfolioValidationConfig(param_grid=SCANNER_STRATEGY_GRID, **portfolio_kwargs),
    )


def _run_l3_l4_l5(orchestrator):
    wf_config = WalkForwardLayerConfig(train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200)
    l3 = orchestrator.run_layer(3, config=wf_config)
    l4 = orchestrator.run_layer(4, config=WFPermutationLayerConfig(n_permutations=25, alpha=0.05))
    l5 = orchestrator.run_layer(5)
    return l3, l4, l5


class TestPortfolioReportRendersKnownEdgeVerdict:
    """Real known-edge pipeline run -> real render -> assert on the produced HTML."""

    @pytest.fixture(scope="class")
    def rendered_html(self, tmp_path_factory):
        orchestrator = _build_orchestrator()
        l3, l4, l5 = _run_l3_l4_l5(orchestrator)
        out_dir = tmp_path_factory.mktemp("portfolio_report")
        path = PortfolioValidationReportGenerator().generate_portfolio_report(
            l3, l4, l5, out_dir / "portfolio_validation_report.html"
        )
        return path.read_text(encoding="utf-8"), l3, l4, l5

    def test_scheme_and_universe_named(self, rendered_html):
        html, l3, l4, l5 = rendered_html
        assert "TIME_ALIGNED_JOINT" in html
        assert "cross-asset covariance" in html
        for symbol in l4.verdict.symbols:
            assert symbol in html
        assert str(l4.verdict.as_of_date.date()) in html or str(l4.verdict.as_of_date) in html

    def test_survivorship_and_composite_null_and_cost_sensitivity_present(self, rendered_html):
        html, *_ = rendered_html
        assert "Survivorship caveat" in html
        assert "Composite-null caveat" in html
        assert "Bajgrowicz" in html

    def test_attribution_headline_and_top3(self, rendered_html):
        html, l3, *_ = rendered_html
        assert "Effective assets carrying the edge" in html
        assert f"{l3.effective_asset_count:.1f}" in html
        assert f"of {len(l3.symbols)}" in html

    def test_transition_bar_exclusion_absent_once_the_carry_is_ported(self, rendered_html):
        # Slice 3b (task 3.33): this fixture's config (`warmup_bars=30`,
        # `train_size=150`) satisfies `has_boundary_carry` for every window,
        # so the Contract-A boundary carry recovers every window's own
        # transition bar -- nothing is excluded, and the caveat the template
        # only renders `{% if transition_bar_excluded %}` correctly stays out
        # of a real, ported report.
        html, l3, l4, l5 = rendered_html
        assert l3.transition_bar_excluded is False
        assert l4.verdict.transition_bar_excluded is False
        assert "Transition bar excluded" not in html

    def test_pooled_verdict_panel_shows_p_value_and_replicate_counts(self, rendered_html):
        html, l3, l4, l5 = rendered_html
        assert "Layer 4: pooled portfolio verdict" in html
        assert f"{l4.verdict.n_valid_replicates} / {l4.verdict.n_attempted_replicates}" in html
        assert l4.verdict.verdict.value in html

    def test_l3_descriptive_panel_shows_window_count_never_a_p_value_label(self, rendered_html):
        html, l3, *_ = rendered_html
        assert f"{l3.windows_positive} of {l3.windows_total} windows positive" in html
        assert "Layer 3: descriptive consistency panel (no p-value, no verdict)" in html

    def test_l5_diagnostic_panel_present(self, rendered_html):
        html, l3, l4, l5 = rendered_html
        assert "Layer 5: portfolio path-risk diagnostic" in html
        if l5.diagnostic is not None:
            assert "Cohort width" in html
        else:
            assert l5.diagnostic_refusal_reason in html


class TestPortfolioReportRendersRefusalAndOptIn:
    """Constructed edge-case verdicts (NOT_VALIDATABLE, INDEPENDENT_PER_ASSET opt-in) --
    these paths are cheap to construct directly since `PortfolioPooledVerdict` is a
    plain frozen dataclass; no re-run of the statistical machinery is needed to prove
    the renderer surfaces a refusal reason or a justification verbatim."""

    def _l3_stub(self):
        from src.core.validation.layers.walk_forward_layer import PortfolioConsistencyPanelResult

        return PortfolioConsistencyPanelResult(
            windows_positive=3,
            windows_total=5,
            worst_window_total_return=-0.02,
            dispersion=0.01,
            bootstrap_ci_lower=-0.01,
            bootstrap_ci_upper=0.03,
            per_asset_attribution={"AAA": 0.05, "BBB": -0.01, "CCC": 0.002, "DDD": 0.001},
            effective_asset_count=1.8,
            top3_share=0.95,
            symbols=["AAA", "BBB", "CCC", "DDD"],
            as_of_date=__import__("pandas").Timestamp("2026-01-01"),
            scheme_name="INDEPENDENT_PER_ASSET",
            independent_per_asset_justification="Assets are pre-screened for near-zero pairwise correlation.",
            n_windows=5,
            pooled_oos_total_return=0.0,
            pooled_oos_bar_count=0,
            window_oos=(),
            window_selections=(),
        )

    def test_not_validatable_refusal_reason_rendered_verbatim(self, tmp_path):
        l3 = self._l3_stub()
        verdict = PortfolioPooledVerdict(
            observed_statistic=None,
            p_value=None,
            p_min=1.0,
            n_valid_replicates=0,
            n_attempted_replicates=25,
            alpha=0.05,
            verdict=PooledVerdict.NOT_VALIDATABLE,
            scheme_name="INDEPENDENT_PER_ASSET",
            independent_per_asset_justification="Assets are pre-screened for near-zero pairwise correlation.",
            symbols=l3.symbols,
            as_of_date=l3.as_of_date,
            n_windows=5,
            shared_index_digests=[[] for _ in range(5)],
            refusal_reason=PooledRefusalReason.NO_TESTABLE_WINDOWS,
        )
        l4 = PortfolioPooledResult(verdict=verdict, null_statistics=[])
        path = PortfolioValidationReportGenerator().generate_portfolio_report(l3, l4, None, tmp_path / "refused.html")
        html = path.read_text(encoding="utf-8")
        assert "NOT_VALIDATABLE" in html
        assert "no testable windows" in html.lower()
        assert "valid only under cross-asset independence" in html.lower()
        assert "pre-screened for near-zero pairwise correlation" in html
        # `_l3_stub`/`verdict` above take the dataclass DEFAULT
        # (`transition_bar_excluded=True`) -- the template's OTHER branch,
        # still exercised when a run has a window the carry cannot reach.
        assert "Transition bar excluded" in html
        assert "Layer 5 was not run for this report." in html


class TestPortfolioReportAttributionUndefinedDomain:
    """Judgment Day round 1 (Slice 3b fix round): when total attribution
    magnitude is <= 0, `effective_asset_count`/`top3_share` are `None`
    (undefined, outside their documented domains) rather than a misleading
    `0.0`. The rendered report must say so explicitly, never print
    "0.0 of N"."""

    def _l3_stub_undefined_attribution(self):
        from src.core.validation.layers.walk_forward_layer import PortfolioConsistencyPanelResult

        return PortfolioConsistencyPanelResult(
            windows_positive=0,
            windows_total=5,
            worst_window_total_return=0.0,
            dispersion=0.0,
            bootstrap_ci_lower=None,
            bootstrap_ci_upper=None,
            per_asset_attribution={"AAA": 0.0, "BBB": 0.0, "CCC": 0.0, "DDD": 0.0},
            effective_asset_count=None,
            top3_share=None,
            symbols=["AAA", "BBB", "CCC", "DDD"],
            as_of_date=__import__("pandas").Timestamp("2026-01-01"),
            scheme_name="TIME_ALIGNED_JOINT",
            independent_per_asset_justification=None,
            n_windows=5,
            pooled_oos_total_return=0.0,
            pooled_oos_bar_count=0,
            window_oos=(),
            window_selections=(),
        )

    def test_undefined_attribution_renders_explicit_na_not_zero_of_n(self, tmp_path):
        l3 = self._l3_stub_undefined_attribution()
        verdict = PortfolioPooledVerdict(
            observed_statistic=None,
            p_value=None,
            p_min=1.0,
            n_valid_replicates=0,
            n_attempted_replicates=25,
            alpha=0.05,
            verdict=PooledVerdict.NOT_VALIDATABLE,
            scheme_name="TIME_ALIGNED_JOINT",
            independent_per_asset_justification=None,
            symbols=l3.symbols,
            as_of_date=l3.as_of_date,
            n_windows=5,
            shared_index_digests=[[] for _ in range(5)],
            refusal_reason=PooledRefusalReason.NO_TESTABLE_WINDOWS,
        )
        l4 = PortfolioPooledResult(verdict=verdict, null_statistics=[])
        path = PortfolioValidationReportGenerator().generate_portfolio_report(
            l3, l4, None, tmp_path / "attribution_undefined.html"
        )
        html = path.read_text(encoding="utf-8")
        assert "N/A" in html
        assert "attribution undefined" in html.lower()
        assert "0.0 of" not in html

    def test_skipped_bootstrap_range_renders_its_reason(self, tmp_path):
        l3 = dataclasses.replace(
            self._l3_stub_undefined_attribution(), bootstrap_status=BootstrapStatus.SKIPPED_ZERO_VARIANCE
        )
        verdict = PortfolioPooledVerdict(
            observed_statistic=None,
            p_value=None,
            p_min=1.0,
            n_valid_replicates=0,
            n_attempted_replicates=25,
            alpha=0.05,
            verdict=PooledVerdict.NOT_VALIDATABLE,
            scheme_name="TIME_ALIGNED_JOINT",
            independent_per_asset_justification=None,
            symbols=l3.symbols,
            as_of_date=l3.as_of_date,
            n_windows=5,
            shared_index_digests=[[] for _ in range(5)],
            refusal_reason=PooledRefusalReason.NO_TESTABLE_WINDOWS,
        )
        path = PortfolioValidationReportGenerator().generate_portfolio_report(
            l3, PortfolioPooledResult(verdict=verdict, null_statistics=[]), None, tmp_path / "bootstrap_skipped.html"
        )
        assert "skipped zero variance" in path.read_text(encoding="utf-8")
