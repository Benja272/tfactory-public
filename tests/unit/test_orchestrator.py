"""Orchestrator panel dispatch (design §1 lock 1): `LayerExecutionContext.universe`
defaults to `None`, and single-asset construction never sets it."""

from fixtures.synthetic_scanner import SCANNER_STRATEGY_PARAMS, ThresholdContinuationScanner, build_known_edge_universe

from src.core.validation.base.config_classes import PortfolioValidationConfig
from src.core.validation.orchestrator import ValidationOrchestrator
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
