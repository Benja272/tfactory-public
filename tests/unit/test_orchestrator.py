"""Orchestrator panel dispatch (design §1 lock 1): `LayerExecutionContext.universe`
defaults to `None`, and single-asset construction never sets it."""

from fixtures.synthetic_scanner import (
    SCANNER_STRATEGY_PARAMS,
    ThresholdContinuationScanner,
    build_known_edge_universe,
    build_known_no_edge_universe,
)

from src.core.validation.base.config_classes import (
    PortfolioValidationConfig,
    PositionSizingLayerConfig,
    WalkForwardLayerConfig,
    WFPermutationLayerConfig,
)
from src.core.validation.orchestrator import ValidationOrchestrator
from src.core.validation.results.wf_permutation_results import PooledVerdict
from src.preprocessing import MultiMarketOHLC


class TestPanelDispatchLock:
    """Design §1 lock 1: universe defaults to None; no existing single-asset
    constructor sets it."""

    def test_single_asset_orchestrator_universe_defaults_none(self):
        markets = build_known_edge_universe()[:1]
        orchestrator = ValidationOrchestrator(
            data=markets[0], strategy_class=ThresholdContinuationScanner, optimizer=None, enable_persistent_cache=False
        )
        assert orchestrator.context.universe is None
        assert orchestrator.context.portfolio_config is None

    def test_panel_orchestrator_declares_universe(self):
        markets = [m.slice_by_index(0, 300) for m in build_known_edge_universe()[:3]]
        universe = MultiMarketOHLC(markets)
        orchestrator = ValidationOrchestrator(
            data=markets[0],
            strategy_class=ThresholdContinuationScanner,
            optimizer=None,
            enable_persistent_cache=False,
            universe=universe,
            portfolio_config=PortfolioValidationConfig(fixed_params=SCANNER_STRATEGY_PARAMS),
        )
        assert orchestrator.context.universe is universe
        assert orchestrator.context.portfolio_config.fixed_params == SCANNER_STRATEGY_PARAMS

    def test_panel_layer_dependencies_skip_layer_1(self):
        markets = [m.slice_by_index(0, 300) for m in build_known_edge_universe()[:3]]
        universe = MultiMarketOHLC(markets)
        orchestrator = ValidationOrchestrator(
            data=markets[0],
            strategy_class=ThresholdContinuationScanner,
            optimizer=None,
            enable_persistent_cache=False,
            universe=universe,
            portfolio_config=PortfolioValidationConfig(fixed_params=SCANNER_STRATEGY_PARAMS),
        )
        assert 1 not in orchestrator.get_layer_dependencies(3)
        assert 1 not in orchestrator.get_layer_dependencies(4)

    def test_single_asset_layer_dependencies_unchanged(self):
        markets = build_known_edge_universe()[:1]
        orchestrator = ValidationOrchestrator(
            data=markets[0], strategy_class=ThresholdContinuationScanner, optimizer=None, enable_persistent_cache=False
        )
        assert orchestrator.get_layer_dependencies(3) == [1]
        assert orchestrator.get_layer_dependencies(4) == [1, 3]


def _panel_orchestrator(builder, n_assets=4, n_bars=400, random_state=99):
    markets = [m.slice_by_index(0, n_bars) for m in builder()[:n_assets]]
    universe = MultiMarketOHLC(markets)
    return ValidationOrchestrator(
        data=markets[0],
        strategy_class=ThresholdContinuationScanner,
        optimizer=None,
        enable_persistent_cache=False,
        random_state=random_state,
        universe=universe,
        portfolio_config=PortfolioValidationConfig(fixed_params=SCANNER_STRATEGY_PARAMS),
    )


class TestResolveLayerStatusPanelResults:
    """Judgment Day round 1, Block 3.6: `_resolve_layer_status` must recognize
    `PortfolioPooledResult`/`PortfolioPositionSizingResult` -- neither carries
    a `recommendation` attribute, so before this fix both fell through to the
    "FAIL" default regardless of their actual verdict/refusal (a refusal is
    NOT a FAIL)."""

    def test_panel_l4_pass_resolves_to_pass(self):
        orchestrator = _panel_orchestrator(build_known_edge_universe)
        wf_config = WalkForwardLayerConfig(
            train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200
        )
        orchestrator.run_layer(3, config=wf_config)
        l4_result = orchestrator.run_layer(4, config=WFPermutationLayerConfig(n_permutations=25, alpha=0.05))
        assert l4_result.verdict.verdict is PooledVerdict.PASS
        assert orchestrator._resolve_layer_status(l4_result) == "PASS"

    def test_panel_l4_not_validatable_resolves_to_not_validatable_not_fail(self):
        orchestrator = _panel_orchestrator(build_known_no_edge_universe, n_bars=250)
        wf_config = WalkForwardLayerConfig(
            train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200
        )
        orchestrator.run_layer(3, config=wf_config)
        # Two permutations: p_min=1/3 > default alpha=0.05 -- INSUFFICIENT_GRANULARITY.
        l4_result = orchestrator.run_layer(4, config=WFPermutationLayerConfig(n_permutations=2, alpha=0.05))
        assert l4_result.verdict.verdict.value == "NOT_VALIDATABLE"
        assert orchestrator._resolve_layer_status(l4_result) == "NOT_VALIDATABLE"

    def test_panel_l5_refused_diagnostic_resolves_to_not_validatable(self):
        orchestrator = _panel_orchestrator(build_known_edge_universe)
        wf_config = WalkForwardLayerConfig(
            train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200
        )
        orchestrator.run_layer(3, config=wf_config)
        l5_result = orchestrator.run_layer(5, config=PositionSizingLayerConfig(compute_path_risk_diagnostic=False))
        assert l5_result.diagnostic is None
        assert orchestrator._resolve_layer_status(l5_result) == "NOT_VALIDATABLE"

    def test_panel_l5_computed_diagnostic_resolves_to_descriptive(self):
        orchestrator = _panel_orchestrator(build_known_edge_universe)
        wf_config = WalkForwardLayerConfig(
            train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200
        )
        orchestrator.run_layer(3, config=wf_config)
        l5_result = orchestrator.run_layer(5)
        assert l5_result.diagnostic is not None
        assert orchestrator._resolve_layer_status(l5_result) == "DESCRIPTIVE"
