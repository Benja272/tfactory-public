"""End-to-end portfolio pipeline through the ORCHESTRATOR panel path (PV7).

Both synthetic fixtures (Slice 2) exercise Layer 3 (panel admission + descriptive)
through Layer 5 (panel cohort resampling), with the known-edge fixture clearing
the portfolio Layer 4 verdict and the known-no-edge fixture not clearing it.
"""

import dataclasses

import numpy as np
from fixtures.synthetic_scanner import (
    SCANNER_STRATEGY_GRID,
    ThresholdContinuationScanner,
    build_known_edge_universe,
    build_known_no_edge_universe,
)

from src.core.backtest import Backtester
from src.core.panel_grid_evaluator import PanelGridEvaluator, PanelParameterGrid
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import (
    PortfolioValidationConfig,
    WalkForwardLayerConfig,
    WFPermutationLayerConfig,
)
from src.core.validation.layers.position_sizing_layer import PortfolioPositionSizingResult
from src.core.validation.layers.walk_forward_layer import PortfolioConsistencyPanelResult
from src.core.validation.layers.wf_permutation_layer import PortfolioPooledResult
from src.core.validation.orchestrator import ValidationOrchestrator
from src.core.validation.results.wf_permutation_results import PooledVerdict
from src.preprocessing import MultiMarketOHLC

SCANNER_REOPT_GRID = {"zscore_lookback": [20], "zscore_threshold": [2.5, 3.0], "holding_period": [3, 5]}
"""A real 4-combination search, so every window genuinely re-selects."""

L1_SENTINEL_PARAMS = {"zscore_lookback": 7, "zscore_threshold": 9.0, "holding_period": 1}
"""Planted as a fake Layer 1 winner: outside the grid, so if it ever scores a
window, the trace below catches it."""

WF_CONFIG = dict(train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200)


def _build_orchestrator(builder, n_assets=4, n_bars=400, param_grid=SCANNER_STRATEGY_GRID):
    markets = [m.slice_by_index(0, n_bars) for m in builder()[:n_assets]]
    universe = MultiMarketOHLC(markets)
    orchestrator = ValidationOrchestrator(
        data=markets[0],
        strategy_class=ThresholdContinuationScanner,
        optimizer=None,
        enable_persistent_cache=False,
        random_state=99,
        universe=universe,
        portfolio_config=PortfolioValidationConfig(param_grid=param_grid),
    )
    return orchestrator


def _run_l3_to_l5(orchestrator):
    orchestrator.run_layer(3, config=WalkForwardLayerConfig(**WF_CONFIG))
    l4 = orchestrator.run_layer(4, config=WFPermutationLayerConfig(n_permutations=25, alpha=0.05))
    l5 = orchestrator.run_layer(5)
    return l4, l5


class TestPortfolioPipelineEndToEnd:
    """PV7: known-edge clears the portfolio Layer 4 verdict; known-no-edge
    does not -- driven through `run_layer`, exercising L3 (admission +
    descriptive) through L5 (cohort resampling), never touching the
    single-asset layers."""

    def test_known_edge_clears_l3_through_l5(self):
        orchestrator = _build_orchestrator(build_known_edge_universe)
        wf_config = WalkForwardLayerConfig(
            train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200
        )
        l3_result = orchestrator.run_layer(3, config=wf_config)
        assert isinstance(l3_result, PortfolioConsistencyPanelResult)
        assert l3_result.n_windows > 0
        # Slice 3b (VT13, RATIFIED C): 1/HHI effective-asset-count headline is
        # bounded in [1, n_assets] and the top-3 share in [0, 1] -- both
        # computed on the REAL per_asset_attribution this run produced, so
        # both are DEFINED here (Judgment Day round 1, Slice 3b fix round:
        # both fields are `Optional[float]`, `None` only when total
        # attribution magnitude is <= 0 -- not the case on a real known-edge
        # run with nonzero per-asset contributions).
        n_assets = len(l3_result.symbols)
        assert l3_result.effective_asset_count is not None
        assert l3_result.top3_share is not None
        assert 1.0 <= l3_result.effective_asset_count <= n_assets
        assert 0.0 <= l3_result.top3_share <= 1.0

        l4_result = orchestrator.run_layer(4, config=WFPermutationLayerConfig(n_permutations=25, alpha=0.05))
        assert isinstance(l4_result, PortfolioPooledResult)
        assert l4_result.verdict.verdict is PooledVerdict.PASS

        l5_result = orchestrator.run_layer(5)
        assert isinstance(l5_result, PortfolioPositionSizingResult)
        assert l5_result.cohort_width >= 1

    def test_known_no_edge_does_not_clear_l4(self):
        orchestrator = _build_orchestrator(build_known_no_edge_universe)
        wf_config = WalkForwardLayerConfig(
            train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200
        )
        orchestrator.run_layer(3, config=wf_config)
        l4_result = orchestrator.run_layer(4, config=WFPermutationLayerConfig(n_permutations=25, alpha=0.05))
        assert l4_result.verdict.verdict is not PooledVerdict.PASS

    def test_panel_oos_layers_never_read_layer_1(self):
        """Superseded design §10 (replaces the retired
        `test_layer_1_is_never_invoked_on_the_panel_path`): its assertion
        still held, but its rationale flipped once panel Layer 1 started to
        exist (B2) -- L3 does not read it because L1 output is scoped to L2
        and reporting only, not because no panel L1 exists. Planting a fake
        `layer_1_optimization` cache entry before running panel L3 leaves its
        pooled OOS stream byte-identical to a run where L1 never executed.
        Interim (B2.15): L3 only -- extended to L4/L5 in Slice D.
        """
        wf_config = WalkForwardLayerConfig(
            train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200
        )

        baseline = _build_orchestrator(build_known_edge_universe)
        baseline.run_layer(3, config=wf_config)
        baseline_cache = baseline.context.memory_cache["_panel_oos_bar_returns_cache"]

        poisoned = _build_orchestrator(build_known_edge_universe)
        poisoned.context.memory_cache["layer_1_optimization"] = object()  # a fake, unrelated L1 result
        poisoned.run_layer(3, config=wf_config)
        poisoned_cache = poisoned.context.memory_cache["_panel_oos_bar_returns_cache"]

        assert set(baseline_cache) == set(poisoned_cache)
        for period_idx in baseline_cache:
            assert np.array_equal(baseline_cache[period_idx], poisoned_cache[period_idx])


class TestPanelOOSLayersNeverReadLayer1:
    """D.22/D.23 (PVP1): with per-window re-selection on a real grid, Layers
    3, 4 and 5 never read Layer 1. Planting a fake Layer 1 result changes
    nothing downstream, and tracing every scored OOS window's parameters
    shows each comes from that window's own TRAIN search."""

    def test_fake_layer_1_leaves_layer_4_and_layer_5_unchanged(self):
        baseline = _build_orchestrator(build_known_edge_universe, param_grid=SCANNER_REOPT_GRID)
        baseline_l4, baseline_l5 = _run_l3_to_l5(baseline)

        poisoned = _build_orchestrator(build_known_edge_universe, param_grid=SCANNER_REOPT_GRID)
        poisoned.context.memory_cache["layer_1_optimization"] = object()
        poisoned_l4, poisoned_l5 = _run_l3_to_l5(poisoned)

        assert poisoned_l4.verdict.observed_statistic == baseline_l4.verdict.observed_statistic
        assert poisoned_l4.verdict.p_value == baseline_l4.verdict.p_value
        assert poisoned_l4.null_statistics == baseline_l4.null_statistics
        assert poisoned_l5.cohort_width == baseline_l5.cohort_width
        assert poisoned_l5.politis_white_length == baseline_l5.politis_white_length
        assert poisoned_l5.diagnostic == baseline_l5.diagnostic

    def test_every_scored_window_uses_its_own_train_selection(self, monkeypatch):
        orchestrator = _build_orchestrator(build_known_edge_universe, param_grid=SCANNER_REOPT_GRID)
        orchestrator.configure_data_boundaries(insample_ratio=0.6)
        real_l1 = orchestrator.run_layer(1)
        orchestrator.context.memory_cache["layer_1_optimization"] = dataclasses.replace(
            real_l1, best_params=L1_SENTINEL_PARAMS
        )

        traced = []
        original = Strategy.resolve_universe_positions

        def trace(self, universe, allow_long, allow_short):
            traced.append(dict(self.parameters))
            return original(self, universe, allow_long, allow_short)

        monkeypatch.setattr(ThresholdContinuationScanner, "resolve_universe_positions", trace)
        _run_l3_to_l5(orchestrator)

        cache = orchestrator.context.memory_cache
        selections = cache["_panel_window_selections"]
        windows = cache["_panel_windows"]
        universe = orchestrator.context.universe
        grid = PanelParameterGrid.from_param_grid(ThresholdContinuationScanner, SCANNER_REOPT_GRID)
        for period_idx, window in enumerate(windows):
            evaluation = PanelGridEvaluator(
                strategy_class=ThresholdContinuationScanner,
                markets=universe.slice_by_index(window.train_start, window.train_end).markets,
                backtester=Backtester(commission_type="percentage"),
            ).evaluate(grid)
            best = evaluation.best_index()
            assert selections[period_idx].params == (grid.combos[best] if best is not None else None)

        admitted_params = [sel.params for sel in selections.values() if sel.admitted]
        assert traced, "Layers 3-4 must have scored at least one window"
        assert L1_SENTINEL_PARAMS not in traced
        assert all(params in admitted_params for params in traced)
