"""Layer 5 panel (portfolio) date-cohort resampling (PV6, RATIFIED B3+B2-floor)."""

import numpy as np
import pandas as pd
import pytest
from fixtures.panel_reoptimization import (
    REOPT_GRID,
    LateStarterStrategy,
    n6_sample,
    n6_universe,
    panel_context,
    reopt_wf_config,
)
from fixtures.synthetic_scanner import SCANNER_STRATEGY_GRID, ThresholdContinuationScanner, build_known_edge_universe

from src.core.backtest import Backtester
from src.core.validation.base.config_classes import (
    PortfolioValidationConfig,
    PositionSizingLayerConfig,
    WalkForwardLayerConfig,
)
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.position_sizing_layer import PortfolioPositionSizingResult, PositionSizingLayer
from src.core.validation.layers.walk_forward_layer import WalkForwardLayer
from src.preprocessing import MultiMarketOHLC
from src.simulation.calibration.panel_optimizer_study import PanelMomentumCalibrationStrategy


def _panel_context(n_assets=4, n_bars=400):
    markets = [m.slice_by_index(0, n_bars) for m in build_known_edge_universe()[:n_assets]]
    universe = MultiMarketOHLC(markets)
    context = LayerExecutionContext(
        data=markets[0],
        strategy_class=ThresholdContinuationScanner,
        optimizer=None,
        memory_cache={},
        random_state=11,
        universe=universe,
        portfolio_config=PortfolioValidationConfig(param_grid=SCANNER_STRATEGY_GRID),
    )
    wf_config = WalkForwardLayerConfig(train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200)
    WalkForwardLayer()._execute_layer(context, wf_config)
    return context


class TestPanelCohortWidth:
    """RATIFIED B3+B2-floor: width = max(politis_white, p90_holding_period),
    both inputs recorded on the result."""

    def test_cohort_width_is_the_max_of_both_inputs(self):
        context = _panel_context()
        result = PositionSizingLayer()._execute_layer(context, PositionSizingLayerConfig())

        assert isinstance(result, PortfolioPositionSizingResult)
        assert result.cohort_width == max(result.politis_white_length, round(result.p90_holding_period_days))
        assert result.politis_white_length >= 1
        assert result.p90_holding_period_days >= 0.0

    def test_diagnostic_reuses_path_risk_diagnostic_contract_with_ci(self):
        context = _panel_context()
        result = PositionSizingLayer()._execute_layer(context, PositionSizingLayerConfig())

        diag = result.diagnostic
        assert 0.0 <= diag.path_risk_percentile <= 1.0
        assert diag.realized_max_dd >= 0.0
        assert diag.n_simulations > 0
        # CI fields present (P6/11.17 fields carried onto the panel diagnostic).
        assert diag.max_dd_ci_lower is not None
        assert diag.max_dd_ci_upper is not None
        assert diag.max_dd_ci_lower <= diag.max_dd_ci_upper


class TestPanelPathRiskCIFields:
    """Judgment Day round 1, Block 3.1-3.4: car_95/max_dd_95 are DIFFERENT
    quantile levels of the same simulated max-dd distribution, each with its
    own `quantile_order_statistic_ci` -- never one CI duplicated across both
    semantically distinct fields, and never a fabricated value where the
    diagnostic genuinely could not be computed."""

    def test_car_ci_and_max_dd_ci_are_not_the_same_values(self):
        context = _panel_context()
        result = PositionSizingLayer()._execute_layer(context, PositionSizingLayerConfig())
        diag = result.diagnostic
        assert diag is not None
        assert (diag.car_ci_lower, diag.car_ci_upper) != (diag.max_dd_ci_lower, diag.max_dd_ci_upper)

    def test_car_ci_matches_quantile_order_statistic_ci_ground_truth(self):
        from src.core.position_sizing import MAX_DD_QUANTILE_LEVEL, quantile_order_statistic_ci
        from src.core.validation.layers.position_sizing_layer import (
            PANEL_CI_LEVEL,
            _block_bootstrap_paths,
            _max_drawdown_and_tuw,
        )

        context = _panel_context()
        memory_cache = context.get_memory_cache()
        windows = memory_cache["_panel_windows"]
        cache = memory_cache["_panel_oos_bar_returns_cache"]
        pooled_bar_returns = np.concatenate([cache[i] for i in sorted(cache)])

        config = PositionSizingLayerConfig()
        result = PositionSizingLayer()._execute_layer(context, config)
        diag = result.diagnostic
        assert diag is not None

        rng = np.random.default_rng(context.random_state)
        paths = _block_bootstrap_paths(pooled_bar_returns, result.cohort_width, diag.n_simulations, rng)
        max_dds = np.array([_max_drawdown_and_tuw(paths[i])[0] for i in range(diag.n_simulations)])
        expected_car_ci = quantile_order_statistic_ci(max_dds, config.car_confidence, PANEL_CI_LEVEL)
        expected_max_dd_ci = quantile_order_statistic_ci(max_dds, MAX_DD_QUANTILE_LEVEL, PANEL_CI_LEVEL)

        assert (diag.car_ci_lower, diag.car_ci_upper) == expected_car_ci
        assert (diag.max_dd_ci_lower, diag.max_dd_ci_upper) == expected_max_dd_ci
        assert len(windows) > 0

    def test_empty_pooled_returns_ci_fields_are_none_not_zero(self):
        context = _panel_context()
        memory_cache = context.get_memory_cache()
        memory_cache["_panel_oos_bar_returns_cache"] = {
            i: np.empty(0, dtype=np.float64) for i in memory_cache["_panel_oos_bar_returns_cache"]
        }
        result = PositionSizingLayer()._execute_layer(context, PositionSizingLayerConfig())
        # Judgment Day round 2, fix 1: an empty pooled stream cannot be
        # bootstrapped at all -- `diagnostic` must be None, like the
        # flag-off and degenerate-cohort refusal branches, never a
        # fabricated `PathRiskDiagnostic` built from placeholder point
        # estimates (path_risk_percentile=0.5, realized_max_dd=0.0, ...).
        assert result.diagnostic is None
        assert result.diagnostic_refusal_reason is not None

    def test_degenerate_cohort_width_refuses_diagnostic_instead_of_fabricating_ci(self):
        context = _panel_context()
        memory_cache = context.get_memory_cache()
        cache = memory_cache["_panel_oos_bar_returns_cache"]
        pooled_len = sum(len(cache[i]) for i in cache)
        # Force cohort_width >= pooled stream length by shrinking the cache to
        # far fewer bars than any real cohort width the panel measured.
        memory_cache["_panel_oos_bar_returns_cache"] = {0: np.ones(2, dtype=np.float64)}
        assert pooled_len > 2  # sanity: the real pooled stream is longer than our forced stub

        result = PositionSizingLayer()._execute_layer(context, PositionSizingLayerConfig())
        assert result.diagnostic is None
        assert result.diagnostic_refusal_reason is not None
        assert "cohort_width" in result.diagnostic_refusal_reason

    def test_compute_path_risk_diagnostic_false_skips_diagnostic(self):
        context = _panel_context()
        result = PositionSizingLayer()._execute_layer(
            context, PositionSizingLayerConfig(compute_path_risk_diagnostic=False)
        )
        assert result.diagnostic is None
        assert result.diagnostic_refusal_reason is not None

    def test_diagnostic_and_refusal_reason_are_mutually_exclusive_across_all_branches(self):
        """Judgment Day round 2, fix 1: across every branch of the panel
        diagnostic decision -- flag-off, empty pooled stream, degenerate
        cohort width, and the normal computed case -- exactly one of
        `(diagnostic, diagnostic_refusal_reason)` is None. No branch may
        carry both a refusal reason AND a fabricated diagnostic, and no
        branch may carry neither."""

        def assert_mutually_exclusive(result):
            assert (result.diagnostic is None) != (result.diagnostic_refusal_reason is None)

        context = _panel_context()
        computed = PositionSizingLayer()._execute_layer(context, PositionSizingLayerConfig())
        assert_mutually_exclusive(computed)
        assert computed.diagnostic is not None

        flag_off_context = _panel_context()
        flag_off = PositionSizingLayer()._execute_layer(
            flag_off_context, PositionSizingLayerConfig(compute_path_risk_diagnostic=False)
        )
        assert_mutually_exclusive(flag_off)
        assert flag_off.diagnostic is None

        empty_stream_context = _panel_context()
        empty_cache = empty_stream_context.get_memory_cache()
        empty_cache["_panel_oos_bar_returns_cache"] = {
            i: np.empty(0, dtype=np.float64) for i in empty_cache["_panel_oos_bar_returns_cache"]
        }
        empty_stream = PositionSizingLayer()._execute_layer(empty_stream_context, PositionSizingLayerConfig())
        assert_mutually_exclusive(empty_stream)
        assert empty_stream.diagnostic is None

        degenerate_context = _panel_context()
        degenerate_cache = degenerate_context.get_memory_cache()
        degenerate_cache["_panel_oos_bar_returns_cache"] = {0: np.ones(2, dtype=np.float64)}
        degenerate = PositionSizingLayer()._execute_layer(degenerate_context, PositionSizingLayerConfig())
        assert_mutually_exclusive(degenerate)
        assert degenerate.diagnostic is None

    def test_degenerate_cohort_width_exact_boundary(self):
        """Judgment Day round 2, fix 5: the exact len/len-1 boundary of the
        degenerate-cohort guard (`elif cohort_width >= pooled_bar_returns.size`).

        At `cohort_width == len(pooled)` there is exactly one valid moving-block
        start position (zero variance across simulated paths) -- refused. At
        `cohort_width == len(pooled) - 1` there are exactly two valid start
        positions -- a real (if narrow) resampling distribution, so the
        diagnostic IS computed.
        """
        context = _panel_context()
        # cohort_width is derived from a fresh backtest of `full_result`
        # (politis_white_length, p90_holding), never from
        # `_panel_oos_bar_returns_cache` -- so overriding the cache to a
        # stream of a known length lets us pin the boundary exactly against
        # whatever cohort_width this context measures.
        baseline = PositionSizingLayer()._execute_layer(context, PositionSizingLayerConfig())
        cohort_width = baseline.cohort_width

        at_width_context = _panel_context()
        at_width_cache = at_width_context.get_memory_cache()
        at_width_cache["_panel_oos_bar_returns_cache"] = {0: np.linspace(0.001, 0.002, cohort_width, dtype=np.float64)}
        at_width = PositionSizingLayer()._execute_layer(at_width_context, PositionSizingLayerConfig())
        assert at_width.diagnostic is None
        assert at_width.diagnostic_refusal_reason is not None
        assert "cohort_width" in at_width.diagnostic_refusal_reason

        below_width_context = _panel_context()
        below_width_cache = below_width_context.get_memory_cache()
        below_width_cache["_panel_oos_bar_returns_cache"] = {
            0: np.linspace(0.001, 0.002, cohort_width + 1, dtype=np.float64)
        }
        below_width = PositionSizingLayer()._execute_layer(below_width_context, PositionSizingLayerConfig())
        assert below_width.diagnostic is not None
        assert below_width.diagnostic_refusal_reason is None


class TestPanelTransitionBarContainment:
    """Judgment Day round 1, Block 2, UPDATED by Slice 3b (task 3.33):
    `pooled_bar_returns` is read from Layer 3's cache, which now recovers
    each window's own transition bar via the Contract-A boundary carry
    (`_panel_context`'s config satisfies `has_boundary_carry` for every
    window) instead of dropping it -- so the stream Layer 5 resamples has NO
    bars missing at all, one more real bar per window than Slice 3a left it
    with."""

    def test_pooled_bar_returns_length_recovers_every_window_fully(self):
        context = _panel_context()
        memory_cache = context.get_memory_cache()
        windows = memory_cache["_panel_windows"]
        cache = memory_cache["_panel_oos_bar_returns_cache"]
        pooled = np.concatenate([cache[i] for i in sorted(cache)])
        expected_len = sum(w.oos_size for w in windows)
        assert len(pooled) == expected_len

    def test_result_declares_the_carry_ported_not_excluded(self):
        context = _panel_context()
        result = PositionSizingLayer()._execute_layer(context, PositionSizingLayerConfig())
        assert result.transition_bar_excluded is False
        assert "carry" in result.transition_bar_exclusion_reason.lower()


class TestPanelConcurrencyPreserved:
    """PV6: a synchronized drawdown across assets in one window stays
    together after resampling -- never shuffling individual trades
    independently. Verified indirectly: the resampler operates on the
    PORTFOLIO stream (one array), so there is no per-trade granularity to
    shuffle independently in the first place."""

    def test_resampling_operates_on_the_pooled_portfolio_stream(self):
        context = _panel_context()
        memory_cache = context.get_memory_cache()
        pooled = np.concatenate(
            [
                memory_cache["_panel_oos_bar_returns_cache"][i]
                for i in sorted(memory_cache["_panel_oos_bar_returns_cache"])
            ]
        )
        result = PositionSizingLayer()._execute_layer(context, PositionSizingLayerConfig())
        # The block size never exceeds the pooled stream's own length.
        assert result.cohort_width <= len(pooled)


class TestLayer5ReadsPerWindowDecidedPositions:
    """D.20/D.21 (PVP3): Layer 5's continuous calibration backtest runs on the
    ordered concatenation of Layer 3's `_panel_oos_decided_positions` (θ̂_w
    positions per window), a non-admitted window contributing a flat segment.
    Its bootstrap stream stays Layer 3's pooled cache."""

    @pytest.mark.parametrize(
        "strategy_class, grid",
        [(PanelMomentumCalibrationStrategy, REOPT_GRID), (LateStarterStrategy, {"period": [3, 4]})],
    )
    def test_backtest_positions_are_the_window_ordered_decided_positions(self, monkeypatch, strategy_class, grid):
        context = panel_context(n6_universe(n6_sample(11)), strategy_class, grid)
        WalkForwardLayer()._execute_layer(context, reopt_wf_config())
        cache = context.memory_cache
        windows = cache["_panel_windows"]
        selections = cache["_panel_window_selections"]
        decided = cache["_panel_oos_decided_positions"]

        captured = []
        original = Backtester.run_portfolio_backtest

        def spy(self, panel_positions, markets, *args, **kwargs):
            captured.append(panel_positions)
            return original(self, panel_positions, markets, *args, **kwargs)

        monkeypatch.setattr(Backtester, "run_portfolio_backtest", spy)
        PositionSizingLayer()._execute_layer(context, PositionSizingLayerConfig())
        assert len(captured) == 1

        universe = context.universe
        for symbol in universe.symbols:
            segments = [
                decided[w][symbol]
                if selections[w].admitted
                else pd.Series(0, index=universe.index[window.oos_start : window.oos_end], dtype=int)
                for w, window in enumerate(windows)
            ]
            expected = pd.concat(segments)
            actual = captured[0][symbol]
            assert actual.index.equals(universe.index[windows[0].oos_start : windows[-1].oos_end])
            np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())

        if strategy_class is LateStarterStrategy:
            assert selections[0].admitted is False
            first = captured[0][universe.symbols[0]].iloc[: windows[0].oos_size]
            assert int(np.abs(first.to_numpy()).sum()) == 0
