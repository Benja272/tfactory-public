"""Panel Layer 3 per-window re-optimization (Slice D, design §5-6).

Every walk-forward window re-selects its parameters by running the full
`PanelGridEvaluator` grid search on its TRAIN span only, gates it with the
DG22 threshold of that span, and scores the OOS span with the selected
parameters. These tests pin that the selection never sees a bar at or after
`oos_start`, how a window with no admissible parameter set is excluded, the
INCREMENTAL prefix-reuse shortcut and its audit, and the 1-bar-extension
causality guard.
"""

import dataclasses

import numpy as np
import pytest
from fixtures.panel_reoptimization import (
    REOPT_GRID,
    EarlyOnlyStrategy,
    FullSeriesDemeanStrategy,
    LateStarterStrategy,
    NeverTradesStrategy,
    PeekNextBarStrategy,
    PriorBarStrategy,
    n6_sample,
    n6_universe,
    panel_context,
    perturb_from,
    reopt_wf_config,
)

from src.core.backtest import Backtester
from src.core.cache import algo_registry
from src.core.cache.fingerprint import generate_strategy_fingerprint
from src.core.cache.strategy_cache import StrategyCache
from src.core.panel_grid_evaluator import PanelGridEvaluator, PanelParameterGrid
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import PositionSizingLayerConfig, WalkForwardLayerConfig, WindowType
from src.core.validation.layers import walk_forward_layer as walk_forward_module
from src.core.validation.layers.walk_forward_layer import (
    BootstrapStatus,
    PanelAdmissionRefusedError,
    PanelCausalityViolationError,
    WalkForwardLayer,
    pooled_panel_oos_bar_returns,
)
from src.core.validation.panel_windows import PanelWindowPlanner
from src.simulation.bootstrap_engine import BootstrapEngine
from src.simulation.calibration.panel_optimizer_study import PanelMomentumCalibrationStrategy

_SEED = 11
EARLY_GRID = {"period": [7, 11]}


def _run_l3(sample, config=None, strategy_class=PanelMomentumCalibrationStrategy, grid=REOPT_GRID):
    context = panel_context(n6_universe(sample), strategy_class, grid)
    result = WalkForwardLayer()._execute_layer(context, config or reopt_wf_config())
    return context, result


class TestSelectionReadsTrainBarsOnly:
    """D.1 (PVP-M1): θ̂_w = argmax of the grid on `[train_start, train_end)`
    alone -- redrawing every bar at or after a window's `oos_start` leaves
    that window's selection (and every earlier window's) bit-identical."""

    def test_perturbing_bars_from_oos_start_leaves_every_earlier_selection_unchanged(self):
        sample = n6_sample(_SEED)
        baseline_context, _ = _run_l3(sample)
        baseline = baseline_context.memory_cache["_panel_window_selections"]
        windows = baseline_context.memory_cache["_panel_windows"]
        assert len(windows) == 4
        assert len({tuple(sorted(s.params.items())) for s in baseline.values()}) > 1, (
            "fixture must make windows pick different winners, or the test proves nothing"
        )

        for period_idx, window in enumerate(windows):
            perturbed_context, _ = _run_l3(perturb_from(sample, window.oos_start, seed=100 + period_idx))
            perturbed = perturbed_context.memory_cache["_panel_window_selections"]
            for earlier in range(period_idx + 1):
                assert perturbed[earlier] == baseline[earlier]

    def test_perturbing_a_training_bar_changes_that_windows_train_objective(self):
        """Triangulation: the selection DOES read its own TRAIN bars."""
        sample = n6_sample(_SEED)
        baseline_context, _ = _run_l3(sample)
        baseline = baseline_context.memory_cache["_panel_window_selections"]

        perturbed_context, _ = _run_l3(perturb_from(sample, 60, seed=5))
        perturbed = perturbed_context.memory_cache["_panel_window_selections"]
        assert perturbed[0].train_objective != baseline[0].train_objective


class TestContiguousWindows:
    """D.2 (PVP-M1): `train_end == oos_start` for every window, with no purge
    or embargo gap -- `purge_bars()` stays unused on this path (purge belongs
    to the out-of-scope B7 opt-in mode)."""

    def test_every_window_trains_up_to_its_oos_start(self):
        context, _ = _run_l3(n6_sample(_SEED))
        windows = context.memory_cache["_panel_windows"]
        selections = context.memory_cache["_panel_window_selections"]
        for period_idx, window in enumerate(windows):
            assert window.train_end == window.oos_start
            assert selections[period_idx].train_end == window.oos_start

    def test_purge_bars_is_never_called(self, monkeypatch):
        def refuse(*args, **kwargs):
            raise AssertionError("purge_bars must stay unused on the panel walk-forward path")

        monkeypatch.setattr(PanelWindowPlanner, "purge_bars", staticmethod(refuse))
        _, result = _run_l3(n6_sample(_SEED))
        assert result.n_windows == 4


class TestUniformWarmupUnchanged:
    """D.3 (PVP-M1): the uniformly sized warm-up before each OOS start is the
    same mechanism as before re-optimization -- every asset's decided OOS
    positions come from resolving θ̂_w over `[oos_start - warmup, oos_end)`
    with `warmup = min(oos_start, warmup_bars)`, clipped to the OOS span."""

    @pytest.mark.parametrize("warmup_bars", [25, 200])
    def test_decided_positions_use_the_clamped_uniform_warmup(self, warmup_bars):
        context, _ = _run_l3(n6_sample(_SEED), reopt_wf_config(warmup_bars=warmup_bars))
        universe = context.universe
        windows = context.memory_cache["_panel_windows"]
        selections = context.memory_cache["_panel_window_selections"]
        decided = context.memory_cache["_panel_oos_decided_positions"]
        assert context.memory_cache["_panel_warmup_bars"] == warmup_bars

        for period_idx, window in enumerate(windows):
            warmup = min(window.oos_start, warmup_bars)
            strategy = PanelMomentumCalibrationStrategy(selections[period_idx].params)
            for market in universe.markets:
                expected = strategy.resolve_positions(
                    market.slice_by_index(window.oos_start - warmup, window.oos_end), allow_long=True, allow_short=False
                ).iloc[warmup:]
                actual = decided[period_idx][market.symbol]
                assert actual.index.equals(universe.index[window.oos_start : window.oos_end])
                np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())


class TestAllWindowsRejected:
    """D.5: when DG22 leaves no admissible parameter set in ANY window's
    TRAIN span, the layer refuses the run with the typed admission error."""

    def test_zero_admitted_windows_raises_typed_refusal(self):
        context = panel_context(n6_universe(n6_sample(_SEED)), NeverTradesStrategy, {"unused": [0, 1]})
        with pytest.raises(PanelAdmissionRefusedError, match="no walk-forward window"):
            WalkForwardLayer()._execute_layer(context, reopt_wf_config())
        assert "_panel_base_walk_forward_complete" not in context.memory_cache

    def test_one_admitted_window_is_enough_to_run(self):
        """Triangulation: the refusal needs ALL windows rejected."""
        context, result = _run_l3(n6_sample(_SEED), strategy_class=LateStarterStrategy, grid={"period": [3, 4]})
        assert result.windows_total == 3
        assert context.memory_cache["_panel_base_walk_forward_complete"] is True


class TestNonAdmittedWindowExcluded:
    """D.7 (Layer 3 side): a window whose TRAIN span admits no parameter set
    contributes nothing to the pooled stream, the per-asset attribution or
    the decided-positions cache; every other window is scored normally."""

    def test_gated_first_window_is_left_out_of_every_layer_3_stream(self):
        context, result = _run_l3(n6_sample(_SEED), strategy_class=LateStarterStrategy, grid={"period": [3, 4]})
        cache = context.memory_cache
        selections = cache["_panel_window_selections"]

        assert selections[0].admitted is False
        assert selections[0].params is None and selections[0].train_objective is None
        assert selections[0].n_admissible == 0
        assert all(selections[i].admitted for i in (1, 2, 3))

        for key in (
            "_panel_oos_bar_returns_cache",
            "_panel_per_asset_bar_returns_cache",
            "_panel_oos_decided_positions",
        ):
            assert sorted(cache[key]) == [1, 2, 3]

        pooled = pooled_panel_oos_bar_returns(cache["_panel_oos_bar_returns_cache"])
        windows = cache["_panel_windows"]
        assert pooled.size == sum(windows[i].oos_size for i in (1, 2, 3))
        assert result.n_windows == 4
        assert result.windows_total == 3
        assert result.windows_positive == sum(
            1 for i in (1, 2, 3) if np.sum(cache["_panel_oos_bar_returns_cache"][i]) > 0
        )


def _cold_selection(universe, strategy_class, grid, window):
    """Reference: the grid evaluated COLD on the window's TRAIN slice alone."""
    evaluation = PanelGridEvaluator(
        strategy_class=strategy_class,
        markets=universe.slice_by_index(window.train_start, window.train_end).markets,
        backtester=Backtester(commission_type="percentage"),
    ).evaluate(PanelParameterGrid.from_param_grid(strategy_class, grid))
    best = evaluation.best_index()
    return evaluation.grid.combos[best], float(evaluation.objective_values[best]), evaluation.min_trades_threshold


def _select(universe, strategy_class, grid, window_type):
    config = reopt_wf_config(window_type=window_type)
    windows = PanelWindowPlanner.plan(universe, config)
    parameter_grid = PanelParameterGrid.from_param_grid(strategy_class, grid)
    return windows, WalkForwardLayer._select_window_params(
        strategy_class, universe, parameter_grid, windows, config, None
    )


class TestIncrementalPrefixReuse:
    """D.9/D.10 (design §6): INCREMENTAL windows all start at bar 0, so
    positions are resolved ONCE per asset and every window reads its
    `[0, train_end)` prefix. The result must equal the cold per-window
    search exactly; FIXED windows always run cold."""

    @pytest.mark.parametrize("window_type", [WindowType.INCREMENTAL, WindowType.FIXED])
    def test_selection_equals_the_cold_train_slice_search(self, window_type):
        universe = n6_universe(n6_sample(_SEED))
        windows, selections = _select(universe, PanelMomentumCalibrationStrategy, REOPT_GRID, window_type)
        for period_idx, window in enumerate(windows):
            params, objective, threshold = _cold_selection(
                universe, PanelMomentumCalibrationStrategy, REOPT_GRID, window
            )
            assert selections[period_idx].params == params
            assert selections[period_idx].train_objective == objective
            assert selections[period_idx].min_trades_threshold == threshold

    @pytest.mark.parametrize(
        "window_type, expected_calls",
        [(WindowType.INCREMENTAL, 2 * 4), (WindowType.FIXED, 4 * 4)],
    )
    def test_incremental_resolves_positions_once_per_asset_plus_one_audit(
        self, monkeypatch, window_type, expected_calls
    ):
        """INCREMENTAL: one full-history resolve per asset plus one cold audit
        resolve per asset, whatever the window count. FIXED: one cold resolve
        per asset per window (4 assets x 4 windows)."""
        calls = []
        original = Strategy.resolve_positions_batch

        def spy(self, data, combos, allow_long, allow_short):
            calls.append(len(data.data))
            return original(self, data, combos, allow_long, allow_short)

        monkeypatch.setattr(PanelMomentumCalibrationStrategy, "resolve_positions_batch", spy)
        _select(n6_universe(n6_sample(_SEED)), PanelMomentumCalibrationStrategy, REOPT_GRID, window_type)
        assert len(calls) == expected_calls


class TestPrefixReuseAudit:
    """D.11/D.12 (design §6): before trusting prefix reuse, the full-history
    positions truncated at the first window's boundary b must equal a cold
    resolve on `[0, b)` for every asset and combo. A mismatch refuses BOTH
    the reuse and the run -- there is no silent fallback to the cold path."""

    def test_slice_dependent_strategy_is_refused_on_incremental_windows(self):
        universe = n6_universe(n6_sample(_SEED))
        with pytest.raises(PanelCausalityViolationError, match="Prefix-reuse audit"):
            _select(universe, FullSeriesDemeanStrategy, {"offset": [0.0, 0.01]}, WindowType.INCREMENTAL)

    def test_refusal_stops_the_whole_layer(self):
        context = panel_context(n6_universe(n6_sample(_SEED)), FullSeriesDemeanStrategy, {"offset": [0.0, 0.01]})
        with pytest.raises(PanelCausalityViolationError):
            WalkForwardLayer()._execute_layer(context, reopt_wf_config())
        assert "_panel_base_walk_forward_complete" not in context.memory_cache

    def test_fixed_windows_never_reuse_so_never_audit(self):
        """Triangulation: FIXED windows search cold, so the selection step
        itself has nothing to audit for the same strategy."""
        universe = n6_universe(n6_sample(_SEED))
        windows, selections = _select(universe, FullSeriesDemeanStrategy, {"offset": [0.0, 0.01]}, WindowType.FIXED)
        assert len(selections) == len(windows) == 4


def _score_first_window(strategy, enable_causality_check):
    universe = n6_universe(n6_sample(_SEED))
    window = PanelWindowPlanner.plan(universe, reopt_wf_config(window_type=WindowType.FIXED))[0]
    return WalkForwardLayer._score_panel_window(
        universe,
        strategy,
        Backtester(commission_type="percentage"),
        window,
        25,
        list(universe.symbols),
        None,
        True,
        enable_causality_check,
    )


class TestOneBarExtensionGuard:
    """D.13/D.14 (VDG2): the panel port of the single-asset 1-bar extension
    check -- when `oos_end < n` and the check is enabled, the warm OOS slice
    is re-resolved one bar longer and every asset's positions over
    `[oos_start, oos_end)` must not move."""

    def test_one_bar_lookahead_strategy_raises(self):
        with pytest.raises(PanelCausalityViolationError, match="1-bar extension"):
            _score_first_window(PeekNextBarStrategy({"offset": 0.0}), enable_causality_check=True)

    def test_same_strategy_made_causal_passes(self):
        score = _score_first_window(PriorBarStrategy({"offset": 0.0}), enable_causality_check=True)
        assert score.observed_bar_returns.size == 50

    def test_disabled_check_does_not_run(self):
        score = _score_first_window(PeekNextBarStrategy({"offset": 0.0}), enable_causality_check=False)
        assert score.observed_bar_returns.size == 50

    def test_layer_refuses_a_lookahead_strategy_on_fixed_windows(self):
        """FIXED windows skip prefix reuse, so it is the extension guard --
        not the prefix audit -- that stops this run."""
        context = panel_context(n6_universe(n6_sample(_SEED)), PeekNextBarStrategy, {"offset": [0.0, 0.001]})
        with pytest.raises(PanelCausalityViolationError, match="1-bar extension"):
            WalkForwardLayer()._execute_layer(context, reopt_wf_config(window_type=WindowType.FIXED))


class TestLeakArgument:
    """D.15 (design §5): for a causal strategy, with the causality guard
    active, redrawing every bar at or after `oos_start` never changes θ̂_w --
    on both window types."""

    @pytest.mark.parametrize("window_type", [WindowType.INCREMENTAL, WindowType.FIXED])
    def test_oos_bars_never_reach_the_selection(self, window_type):
        config = reopt_wf_config(window_type=window_type, enable_causality_check=True)
        sample = n6_sample(_SEED + 1)
        baseline_context, _ = _run_l3(sample, config)
        baseline = baseline_context.memory_cache["_panel_window_selections"]
        windows = baseline_context.memory_cache["_panel_windows"]

        for period_idx, window in enumerate(windows):
            perturbed_context, perturbed_result = _run_l3(perturb_from(sample, window.oos_start, seed=7), config)
            assert perturbed_result.windows_total == len(windows)
            assert perturbed_context.memory_cache["_panel_window_selections"][period_idx] == baseline[period_idx]


def _fingerprint(market):
    return generate_strategy_fingerprint(
        "PanelMomentumCalibrationStrategy",
        "reopt_grid",
        market,
        WalkForwardLayerConfig(),
        PositionSizingLayerConfig(),
    )


class TestPanelWindowSelectionAlgoToken:
    """D.28/D.29 (PEC2): per-window panel re-optimization registers its own
    algorithm token, folded into every `config_hash`, so a cache entry
    written under the pre-re-optimization scheme misses and is recomputed."""

    def test_token_is_registered(self):
        tokens = {token.name: token.version for token in algo_registry.registered_tokens()}
        assert tokens.get("panel_window_selection") == "v1"

    def test_entry_written_before_the_bump_misses_after_it(self, monkeypatch, tmp_path):
        market = n6_universe(n6_sample(_SEED)).markets[0]

        current = _fingerprint(market)
        with monkeypatch.context() as patch:
            patch.delitem(algo_registry._REGISTRY, "panel_window_selection")
            pre_change = _fingerprint(market)

        cache = StrategyCache(cache_dir=str(tmp_path))
        cache.save_phase_result(pre_change, "layer_3_walk_forward", {"stale": True})
        assert cache.has_phase_result(pre_change, "layer_3_walk_forward")
        assert pre_change.config_hash != current.config_hash
        assert not cache.has_phase_result(current, "layer_3_walk_forward")


class TestPanelBootstrapRangeIsNotSwallowed:
    """JD-06: a failed bootstrap range is never reported as 'bootstrap disabled'."""

    def test_enabled_bootstrap_populates_the_range(self):
        config = dataclasses.replace(reopt_wf_config(), enable_bootstrap_test=True, n_bootstrap=200)
        _, result = _run_l3(n6_sample(_SEED), config=config)
        assert result.bootstrap_ci_lower is not None
        assert result.bootstrap_ci_upper is not None

    def test_bootstrap_failure_propagates_instead_of_returning_none_bounds(self, monkeypatch):
        def failing(self, *args, **kwargs):
            raise RuntimeError("bootstrap engine defect")

        monkeypatch.setattr(BootstrapEngine, "bootstrap_ttest", failing)
        config = dataclasses.replace(reopt_wf_config(), enable_bootstrap_test=True, n_bootstrap=200)
        with pytest.raises(RuntimeError, match="bootstrap engine defect"):
            _run_l3(n6_sample(_SEED), config=config)


class TestPanelBootstrapStatusIsExplicit:
    """JD-06 (round 2): a skipped bootstrap range carries its reason; a flat OOS
    stream is an honest outcome, not an error."""

    _BOOTSTRAP = dataclasses.replace(reopt_wf_config(), enable_bootstrap_test=True, n_bootstrap=200)

    def test_zero_variance_pooled_oos_skips_the_bootstrap_with_a_recorded_status(self):
        _, result = _run_l3(n6_sample(_SEED), config=self._BOOTSTRAP, strategy_class=EarlyOnlyStrategy, grid=EARLY_GRID)
        assert result.windows_total > 0
        assert result.pooled_oos_total_return == 0.0
        assert result.bootstrap_ci_lower is None and result.bootstrap_ci_upper is None
        assert result.bootstrap_status is BootstrapStatus.SKIPPED_ZERO_VARIANCE

    def test_a_pooled_stream_below_twenty_bars_is_skipped_as_too_short(self, monkeypatch):
        monkeypatch.setattr(walk_forward_module, "pooled_panel_oos_bar_returns", lambda cache: np.arange(10.0))
        _, result = _run_l3(n6_sample(_SEED), config=self._BOOTSTRAP)
        assert result.bootstrap_ci_lower is None
        assert result.bootstrap_status is BootstrapStatus.SKIPPED_TOO_SHORT

    def test_normal_path_reports_ran_with_finite_bounds(self):
        _, result = _run_l3(n6_sample(_SEED), config=self._BOOTSTRAP)
        assert result.bootstrap_status is BootstrapStatus.RAN
        assert np.isfinite(result.bootstrap_ci_lower) and np.isfinite(result.bootstrap_ci_upper)

    def test_disabled_bootstrap_reports_disabled(self):
        _, result = _run_l3(n6_sample(_SEED))
        assert result.bootstrap_status is BootstrapStatus.DISABLED


class TestPerWindowOOSContribution:
    """Visibility: each scored window's OOS log-return sum, bar count and trade count are
    carried on the result, taken from the series Layer 3 already cached."""

    def test_contributions_match_the_cached_window_streams(self):
        context, result = _run_l3(n6_sample(_SEED), strategy_class=LateStarterStrategy, grid={"period": [3, 4]})
        cache = context.memory_cache
        stream = cache["_panel_oos_bar_returns_cache"]

        assert [c.period_idx for c in result.window_oos] == sorted(stream) == [1, 2, 3]
        for contribution in result.window_oos:
            assert contribution.total_return == float(np.sum(stream[contribution.period_idx]))
            assert contribution.n_bars == stream[contribution.period_idx].size
            assert contribution.n_trades >= 0
        assert sum(c.total_return for c in result.window_oos) == pytest.approx(result.pooled_oos_total_return)
        assert result.pooled_oos_bar_count == sum(c.n_bars for c in result.window_oos)
        assert result.pooled_oos_bar_count == pooled_panel_oos_bar_returns(stream).size

    def test_some_window_records_trades_for_a_trading_strategy(self):
        _, result = _run_l3(n6_sample(_SEED))
        assert sum(c.n_trades for c in result.window_oos) > 0


class TestWindowSelectionsOnTheResult:
    """The per-window selections (admitted, params, train objective) ride on the result so a
    report never has to read the layer's private cache."""

    def test_selections_cover_every_planned_window_including_the_gated_one(self):
        context, result = _run_l3(n6_sample(_SEED), strategy_class=LateStarterStrategy, grid={"period": [3, 4]})
        cached = context.memory_cache["_panel_window_selections"]

        assert result.window_selections == tuple(cached[i] for i in sorted(cached))
        assert len(result.window_selections) == result.n_windows == 4
        assert [s.admitted for s in result.window_selections] == [False, True, True, True]
