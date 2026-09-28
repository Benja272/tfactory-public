"""Orchestrator panel dispatch (design §1 lock 1): `LayerExecutionContext.universe`
defaults to `None`, and single-asset construction never sets it."""

from types import SimpleNamespace

from fixtures.synthetic_scanner import (
    SCANNER_STRATEGY_GRID,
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
            portfolio_config=PortfolioValidationConfig(param_grid=SCANNER_STRATEGY_GRID),
        )
        assert orchestrator.context.universe is universe
        assert orchestrator.context.portfolio_config.param_grid == SCANNER_STRATEGY_GRID

    def test_panel_layer_dependencies_skip_layer_1(self):
        markets = [m.slice_by_index(0, 300) for m in build_known_edge_universe()[:3]]
        universe = MultiMarketOHLC(markets)
        orchestrator = ValidationOrchestrator(
            data=markets[0],
            strategy_class=ThresholdContinuationScanner,
            optimizer=None,
            enable_persistent_cache=False,
            universe=universe,
            portfolio_config=PortfolioValidationConfig(param_grid=SCANNER_STRATEGY_GRID),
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


class TestPanelDependenciesWithLayer1:
    """B2.13 (design §3): now that panel Layer 1 exists, the panel
    dependency graph is `{1: [], 2: [1], 3: [], 4: [3], 5: [3]}` -- L1
    output is read only by L2 and reporting, never by L3, L4 or L5."""

    def test_panel_dependencies_resolve_as_designed(self):
        markets = [m.slice_by_index(0, 300) for m in build_known_edge_universe()[:3]]
        universe = MultiMarketOHLC(markets)
        orchestrator = ValidationOrchestrator(
            data=markets[0],
            strategy_class=ThresholdContinuationScanner,
            optimizer=None,
            enable_persistent_cache=False,
            universe=universe,
            portfolio_config=PortfolioValidationConfig(param_grid=SCANNER_STRATEGY_GRID),
        )
        expected = {1: [], 2: [1], 3: [], 4: [3], 5: [3]}
        for layer_number, expected_deps in expected.items():
            assert orchestrator.get_layer_dependencies(layer_number) == expected_deps

    def test_panel_layer_1_is_registered_descriptive(self):
        markets = [m.slice_by_index(0, 300) for m in build_known_edge_universe()[:3]]
        universe = MultiMarketOHLC(markets)
        orchestrator = ValidationOrchestrator(
            data=markets[0],
            strategy_class=ThresholdContinuationScanner,
            optimizer=None,
            enable_persistent_cache=False,
            universe=universe,
            portfolio_config=PortfolioValidationConfig(param_grid=SCANNER_STRATEGY_GRID),
        )
        orchestrator.configure_data_boundaries()
        panel_l1_result = orchestrator.run_layer(1)
        assert orchestrator._resolve_layer_status(panel_l1_result) == "DESCRIPTIVE"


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
        portfolio_config=PortfolioValidationConfig(param_grid=SCANNER_STRATEGY_GRID),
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


class TestPanelDescriptiveL5ExcludedFromFormalGateTrinary:
    """Judgment Day round 2, fix 2: `FORMAL_GATE_LAYERS = (1, 2, 4, 5)` still
    routed a PANEL Layer 5 result into the trinary PASS/FAIL/NOT_VALIDATABLE
    math even when it resolved to `DESCRIPTIVE_LAYER_STATUS` -- a descriptive
    result has no case in that trinary, so it coerced the recommendation to
    MIXED regardless of what the actual formal gates (e.g. Layer 4) decided."""

    def test_panel_l4_pass_and_l5_descriptive_yields_pass_not_mixed(self):
        orchestrator = _panel_orchestrator(build_known_edge_universe)
        wf_config = WalkForwardLayerConfig(
            train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200
        )
        orchestrator.run_layer(3, config=wf_config)
        l4_result = orchestrator.run_layer(4, config=WFPermutationLayerConfig(n_permutations=25, alpha=0.05))
        l5_result = orchestrator.run_layer(5)
        assert l4_result.verdict.verdict is PooledVerdict.PASS
        assert l5_result.diagnostic is not None
        assert orchestrator._resolve_layer_status(l5_result) == "DESCRIPTIVE"

        results = {4: l4_result, 5: l5_result}
        gate_statuses = orchestrator._resolved_gate_statuses(results)
        # The descriptive Layer 5 result is folded out of the gate tally --
        # only Layer 4's PASS remains.
        assert gate_statuses == {4: "PASS"}
        assert orchestrator._determine_overall_recommendation(results) == "PASS"

    def test_single_asset_l5_still_a_formal_gate(self):
        """Guards against fix (2) accidentally excluding L5 for single-asset
        runs, where it always resolves to PASS/FAIL/NOT_VALIDATABLE, never
        `DESCRIPTIVE_LAYER_STATUS`. A bare `recommendation`-carrying stub
        (mirroring `PositionSizingResults`'s attribute, not its full
        dataclass) is enough to exercise `_resolve_layer_status`'s
        `getattr(result, "recommendation", None)` path.
        """
        orchestrator = ValidationOrchestrator(
            data=build_known_edge_universe()[0],
            strategy_class=ThresholdContinuationScanner,
            optimizer=None,
            enable_persistent_cache=False,
        )
        l5_result = SimpleNamespace(recommendation="PASS")
        results = {5: l5_result}
        assert orchestrator._resolved_gate_statuses(results) == {5: "PASS"}
