"""Layer 4 panel (portfolio) walk-forward permutation test.

THE GATE: `TestDG21StatisticCalibration` MUST run and measure a non-degenerate
null BEFORE any pooled panel verdict code is trusted (Slice 3 apply
instructions). It re-executes the strategy on real `TIME_ALIGNED_JOINT`
replicates through the REAL execution seam (`resolve_universe_positions` +
`run_portfolio_backtest` + `PortfolioReturnSeriesProducer`), exactly the path
the DG21 pooled verdict uses, and asserts the null's spread sits orders of
magnitude above float roundoff (~1e-12), not that a specific value emerges.
"""

import numpy as np
import pandas as pd
import pytest
from fixtures.panel_reoptimization import (
    N6_START_DATE,
    REOPT_GRID,
    LateStarterStrategy,
    TogglesThenHoldsStrategy,
    n6_sample,
    n6_universe,
    panel_context,
    reopt_wf_config,
)
from fixtures.synthetic_scanner import (
    SCANNER_STRATEGY_GRID,
    SCANNER_STRATEGY_PARAMS,
    ThresholdContinuationScanner,
    build_known_edge_universe,
    build_known_no_edge_universe,
)

from src.core.backtest import Backtester
from src.core.portfolio_return_series import PortfolioReturnSeriesProducer
from src.core.result_types.backtest_results import PanelPositions
from src.core.return_series import ReturnSeriesKind
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import (
    PortfolioValidationConfig,
    WalkForwardLayerConfig,
    WFPermutationLayerConfig,
)
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.walk_forward_layer import WalkForwardLayer
from src.core.validation.layers.wf_permutation_layer import (
    PANEL_L2_STREAM,
    PortfolioPooledResult,
    WFPermutationLayer,
    derive_panel_l2_seed,
    derive_permutation_seed,
)
from src.core.validation.panel_windows import DateWindow
from src.core.validation.results.wf_permutation_results import PooledRefusalReason, PooledVerdict
from src.preprocessing import MultiMarketOHLC, OHLCData
from src.simulation import MonteCarloEngine
from src.simulation.calibration.panel_optimizer_study import PanelMomentumCalibrationStrategy
from src.simulation.permutation_scheme import PermutationScheme

ROUNDOFF_STD = 1e-12
"""Same tolerance `MIN_NULL_STATISTIC_STD` uses in the single-asset layer:
below this, the null carries no information (floating-point noise only)."""


def _small_panel():
    """A small (4-asset, 250-bar) slice of the known-no-edge fixture -- fast
    enough for a calibration-grade measurement, still exercised through the
    real permutation + re-execution path (not a bare-matrix shortcut)."""
    markets = [m.slice_by_index(0, 250) for m in build_known_no_edge_universe()[:4]]
    return markets


class TestDG21StatisticCalibration:
    """Measures whether the pooled portfolio L4 statistic (TOTAL_RETURN on
    STRATEGY returns -- positions times asset returns, re-decided every
    replicate) is degenerate under `TIME_ALIGNED_JOINT`, unlike per-asset
    buy-and-hold total return (proven exactly invariant in Slice 1). This
    MUST run and pass before `_execute_panel_layer`'s verdict is trusted."""

    def test_pooled_strategy_return_null_is_non_degenerate(self):
        markets = _small_panel()
        universe = MultiMarketOHLC(markets)
        strategy = ThresholdContinuationScanner(SCANNER_STRATEGY_PARAMS)
        backtester = Backtester(commission_type="percentage")

        panel_positions = strategy.resolve_universe_positions(universe, allow_long=True, allow_short=False)
        observed_result = backtester.run_portfolio_backtest(panel_positions, markets)
        observed_all_bars = PortfolioReturnSeriesProducer.from_panel(
            observed_result.per_asset_backtesters, None, ReturnSeriesKind.ALL_BARS
        )
        observed_total = float(np.sum(observed_all_bars.values))
        assert np.isfinite(observed_total)

        engine = MonteCarloEngine(use_gpu=False)
        n_replicates = 30
        null_totals = []
        for perm_idx in range(n_replicates):
            batch = engine.generate_portfolio_permutation_batch(
                universe,
                n_permutations=1,
                scheme=PermutationScheme.TIME_ALIGNED_JOINT,
                seed=derive_permutation_seed(12345, 0, perm_idx),
            )
            replicate_log_space = batch.replicates[0]
            replicate_markets = [m.to_price_space() if m.is_log_space else m for m in replicate_log_space.markets]
            replicate_universe = MultiMarketOHLC(replicate_markets)
            replicate_positions = strategy.resolve_universe_positions(
                replicate_universe, allow_long=True, allow_short=False
            )
            replicate_result = backtester.run_portfolio_backtest(replicate_positions, replicate_markets)
            replicate_all_bars = PortfolioReturnSeriesProducer.from_panel(
                replicate_result.per_asset_backtesters, None, ReturnSeriesKind.ALL_BARS
            )
            null_totals.append(float(np.sum(replicate_all_bars.values)))

        null_totals = np.asarray(null_totals, dtype=np.float64)
        assert np.all(np.isfinite(null_totals))
        null_std = float(np.std(null_totals))

        # THE GATE: if this measures degenerate (std at float-roundoff scale),
        # DG21's pooled verdict is structurally uninformative and the rest of
        # this slice must STOP -- reshaping the verdict is Benjamin's call.
        assert null_std > ROUNDOFF_STD * 1000, (
            f"Pooled portfolio TOTAL_RETURN null measured DEGENERATE (std={null_std:.3e}, "
            f"floor={ROUNDOFF_STD * 1000:.3e}) -- DG21's verdict would be structurally "
            f"uninformative. STOP: this reshapes the slice, escalate to Benjamin."
        )


def _panel_context(builder, n_assets=4, n_bars=400, n_permutations=25):
    markets = [m.slice_by_index(0, n_bars) for m in builder()[:n_assets]]
    universe = MultiMarketOHLC(markets)
    context = LayerExecutionContext(
        data=markets[0],
        strategy_class=ThresholdContinuationScanner,
        optimizer=None,
        memory_cache={},
        random_state=7,
        universe=universe,
        portfolio_config=PortfolioValidationConfig(param_grid=SCANNER_STRATEGY_GRID),
    )
    wf_config = WalkForwardLayerConfig(train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200)
    WalkForwardLayer()._execute_layer(context, wf_config)
    return context, WFPermutationLayerConfig(n_permutations=n_permutations, alpha=0.05)


class TestPanelPooledVerdictDG21:
    """DG21: Layer 4 emits exactly ONE pooled OOS verdict over the panel."""

    def test_one_verdict_no_per_asset_or_per_window_gate(self):
        context, config = _panel_context(build_known_edge_universe)
        result = WFPermutationLayer()._execute_layer(context, config)

        assert isinstance(result, PortfolioPooledResult)
        verdict = result.verdict
        assert verdict.p_value is not None
        assert isinstance(verdict.verdict, PooledVerdict)
        # ONE p-value, ONE verdict -- no per-asset/per-window fields exist on
        # the typed result at all (structurally: PortfolioPooledVerdict has no
        # per-asset or per-window container of gates).
        assert not hasattr(verdict, "per_asset_verdicts")
        assert not hasattr(verdict, "per_window_verdicts")
        assert verdict.n_windows == len(context.get_memory_cache()["_panel_windows"])

    def test_known_edge_passes_known_no_edge_fails(self):
        edge_context, edge_config = _panel_context(build_known_edge_universe)
        edge_result = WFPermutationLayer()._execute_layer(edge_context, edge_config)

        noedge_context, noedge_config = _panel_context(build_known_no_edge_universe)
        noedge_result = WFPermutationLayer()._execute_layer(noedge_context, noedge_config)

        assert edge_result.verdict.verdict is PooledVerdict.PASS
        assert noedge_result.verdict.verdict is not PooledVerdict.PASS


class TestPanelSharedDrawPP4:
    """PP4: the panel null shares one draw across assets within a window."""

    def test_shared_index_digest_recorded_per_window(self):
        context, config = _panel_context(build_known_no_edge_universe)
        result = WFPermutationLayer()._execute_layer(context, config)
        digests = result.verdict.shared_index_digests

        # Judgment Day round 1, Block 3.7 (task 3.13): one digest is recorded
        # per window, and that SCALAR-per-window structure is itself the proof
        # every asset in the window shared the identical permutation draw --
        # see `PortfolioPermutationEvidence.shared_index_digest`'s own
        # docstring: it is the sha1 of the ONE intrabar+gap index pair applied
        # to EVERY asset, so a per-asset draw would have no single digest to
        # collapse to in the first place. Comparing digests ACROSS windows
        # additionally proves each window drew its OWN permutation rather than
        # recycling a single draw for every window (`derive_permutation_seed`
        # is keyed on `period_idx`, so a collision here would be a real bug).
        assert len(digests) == result.verdict.n_windows
        assert all(len(window_digests) == config.n_permutations for window_digests in digests)
        assert all(d is not None for window_digests in digests for d in window_digests)
        # Judgment Day round 2, fix 4: this distinctness assertion relies on
        # `_panel_context`'s windows being large enough (~80 bars each here)
        # that a permutation-space birthday collision across windows is
        # negligible. A fixture with single-digit-bar windows would make this
        # assertion flaky BY CONSTRUCTION (a real, if rare, digest collision
        # between two independently-drawn permutations) rather than by an
        # actual regression in `derive_permutation_seed`'s per-window keying.
        flat = [d for window_digests in digests for d in window_digests]
        assert len(set(flat)) == len(flat), f"expected every recorded digest to be distinct, got {digests}"

    def test_every_replicate_of_a_window_records_its_own_digest(self):
        """JD-09: two replicates -> two digests per window, not just the last one."""
        context, config = _panel_context(build_known_no_edge_universe, n_permutations=2)
        result = WFPermutationLayer()._execute_layer(context, config)

        assert config.n_permutations == 2
        assert all(len(window_digests) == 2 for window_digests in result.verdict.shared_index_digests)


class TestPanelVerdictGuards:
    """Judgment Day round 1, Block 1: the panel pooled verdict ports the
    single-asset replicate-attrition floor and granularity guard, applied to
    the POOLED replicate series -- the series the verdict is computed from."""

    def test_replicate_attrition_floor_refuses_not_validatable(self, monkeypatch):
        context, config = _panel_context(build_known_no_edge_universe, n_bars=250, n_permutations=5)
        calls = {"n": 0}
        original = Backtester.run_portfolio_backtest

        def flaky(self, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] % 2 == 1:
                raise ValueError("forced replicate failure")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Backtester, "run_portfolio_backtest", flaky)
        result = WFPermutationLayer()._execute_layer(context, config)

        assert result.verdict.verdict is PooledVerdict.NOT_VALIDATABLE
        assert result.verdict.refusal_reason is PooledRefusalReason.REPLICATE_ATTRITION
        assert result.verdict.p_value is None
        assert result.verdict.n_valid_replicates < result.verdict.n_attempted_replicates

    def test_programming_error_in_the_replicate_loop_propagates(self, monkeypatch):
        """JD-05: only domain refusals (ValueError) count as failed replicates."""
        context, config = _panel_context(build_known_no_edge_universe, n_bars=250, n_permutations=5)

        def defective(self, *args, **kwargs):
            raise TypeError("programming defect")

        monkeypatch.setattr(Backtester, "run_portfolio_backtest", defective)
        with pytest.raises(TypeError, match="programming defect"):
            WFPermutationLayer()._execute_layer(context, config)

    def test_insufficient_granularity_refuses_not_validatable(self):
        context, config = _panel_context(build_known_no_edge_universe, n_bars=250, n_permutations=2)
        result = WFPermutationLayer()._execute_layer(context, config)

        assert result.verdict.verdict is PooledVerdict.NOT_VALIDATABLE
        assert result.verdict.refusal_reason is PooledRefusalReason.INSUFFICIENT_GRANULARITY
        assert result.verdict.p_value is None


class TestTransitionBarContainment:
    """Judgment Day round 1, Block 2, UPDATED by Slice 3b (task 3.33): the
    D1-forced flat bar at each window's own oos_start is an engine artifact,
    never a real observation. `_panel_context`'s config (`warmup_bars=30`,
    `train_size=150`) satisfies `has_boundary_carry` for every window, so the
    Contract-A boundary carry now recovers it instead of dropping it -- see
    `TestBoundaryCarryPort` below for the mechanism itself, and
    `panel_windows.BOUNDARY_CARRY_PORTED_REASON`/`TRANSITION_BAR_EXCLUSION_REASON`
    for the declaration text."""

    def test_l3_cached_window_series_length_recovers_the_full_window(self):
        context, _ = _panel_context(build_known_no_edge_universe)
        memory_cache = context.get_memory_cache()
        windows = memory_cache["_panel_windows"]
        cache = memory_cache["_panel_oos_bar_returns_cache"]
        for period_idx, window in enumerate(windows):
            assert len(cache[period_idx]) == window.oos_size

    def test_l3_result_declares_the_carry_ported_not_excluded(self):
        markets = [m.slice_by_index(0, 400) for m in build_known_no_edge_universe()[:4]]
        universe = MultiMarketOHLC(markets)
        context = LayerExecutionContext(
            data=markets[0],
            strategy_class=ThresholdContinuationScanner,
            optimizer=None,
            memory_cache={},
            random_state=7,
            universe=universe,
            portfolio_config=PortfolioValidationConfig(param_grid=SCANNER_STRATEGY_GRID),
        )
        wf_config = WalkForwardLayerConfig(
            train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200
        )
        l3_result = WalkForwardLayer()._execute_layer(context, wf_config)
        assert l3_result.transition_bar_excluded is False
        assert "carry" in l3_result.transition_bar_exclusion_reason.lower()

    def test_l4_pooled_verdict_declares_the_carry_ported_not_excluded(self):
        context, config = _panel_context(build_known_no_edge_universe)
        result = WFPermutationLayer()._execute_layer(context, config)
        assert result.verdict.transition_bar_excluded is False
        assert "carry" in result.verdict.transition_bar_exclusion_reason.lower()


class _AlwaysLongStrategy(Strategy):
    """Test-only strategy (mirrors `test_portfolio_backtest.py`'s
    `_FixedPositionStrategy`): CONSTANT position=1 everywhere isolates the
    carry mechanic from real signal-generation logic -- the only thing that
    can differ between a carried and un-carried window is whether Contract
    A's D1 shift lands on a real decided position (carry) or a forced zero
    (no carry)."""

    SIGNALS_ARE_EVENTS = False
    ALLOW_LONG = True
    ALLOW_SHORT = False

    def _validate_parameters(self):
        pass

    def generate_signals(self, data):
        return self.generate_holding_signals(data).iloc[:, 0]

    def generate_holding_signals(self, data):
        ohlc = self._ensure_ohlc_data(data)
        return pd.Series(1, index=ohlc.index, dtype=int).to_frame(name="position")


class TestBoundaryCarryPort:
    """Slice 3b, task 3.33: the full single-asset Contract-A boundary-carry
    shift, ported to the panel path per-asset, symmetric on both the
    observed (Layer 3) and null (Layer 4) sides (DG4)."""

    def test_observed_window_scores_a_real_return_at_its_own_transition_bar(self):
        markets = [m.slice_by_index(0, 400) for m in build_known_edge_universe()[:2]]
        universe = MultiMarketOHLC(markets)
        strategy = _AlwaysLongStrategy({})
        backtester = Backtester(commission_type="percentage")
        symbols = list(universe.symbols)
        oos_start, warmup = 150, 30
        window = DateWindow(
            train_start_ts=universe.index[0],
            train_end_ts=universe.index[oos_start - 1],
            oos_start_ts=universe.index[oos_start],
            oos_end_ts=universe.index[oos_start + 79],
            train_start=0,
            train_end=oos_start,
            oos_start=oos_start,
            oos_end=oos_start + 80,
        )
        observed = WalkForwardLayer._score_panel_window(
            universe, strategy, backtester, window, warmup, symbols, None, True, True
        ).observed_bar_returns
        # The full window is recovered -- no bar excluded (task 3.33).
        assert len(observed) == window.oos_size

        # Ground truth for the recovered transition bar: an ISOLATED 2-bar
        # replay of the SAME 0->1 transition at the SAME absolute bar
        # (oos_start-1 forced flat by D1, oos_start holding the carried
        # decision), via the public `run_portfolio_backtest` contract
        # directly -- independent of the panel loop's own window-extension
        # arithmetic, since Contract A's shift/cost math is strictly local
        # (bar t depends only on bar t-1's decided position, never on
        # anything further back).
        ref_markets = [m.slice_by_index(oos_start - 2, oos_start + 1) for m in universe.markets]
        ref_positions = {s: pd.Series([1.0, 1.0], index=m.data.index[-2:]) for s, m in zip(symbols, ref_markets)}
        ref_result = backtester.run_portfolio_backtest(
            PanelPositions(symbols=symbols, positions_by_symbol=ref_positions), ref_markets
        )
        ref_all_bars = PortfolioReturnSeriesProducer.from_panel(
            ref_result.per_asset_backtesters, None, ReturnSeriesKind.ALL_BARS
        )
        assert observed[0] == pytest.approx(ref_all_bars.values[1])
        assert observed[0] != pytest.approx(0.0)

    def test_null_replicate_carries_symmetrically_with_the_observed_side(self, monkeypatch):
        context, config = _panel_context(build_known_no_edge_universe, n_permutations=2)
        windows = context.get_memory_cache()["_panel_windows"]
        recorded = []
        original = Backtester.run_portfolio_backtest

        def spy(self, panel_positions, markets, *args, **kwargs):
            recorded.append((len(next(iter(panel_positions.positions_by_symbol.values()))), len(markets[0].data)))
            return original(self, panel_positions, markets, *args, **kwargs)

        monkeypatch.setattr(Backtester, "run_portfolio_backtest", spy)
        WFPermutationLayer()._execute_layer(context, config)

        first_window = windows[0]
        position_len, market_len = recorded[0]
        # DG4 symmetry: the null side extends by the SAME carried bar the
        # observed side does -- oos_size+1 decided positions (the carried
        # last-training/warm-up decision plus the window itself), oos_size+2
        # price bars (one extra real diff anchor ahead of the carried bar).
        assert position_len == first_window.oos_size + 1
        assert market_len == first_window.oos_size + 2

    def test_null_replicate_transition_bar_matches_observed_across_seeds(self):
        """Judgment Day round 1 (Slice 3b fix round): pins the DOCUMENTED
        narrowing, not a defect. `generate_portfolio_permutation_batch` keeps
        bar 0 of every replicate as a fixed real anchor identical to the
        observed `oos_start` bar (only bar 1 onward varies per seed), and the
        panel null loop's permutation basis sits at `oos_start` (not
        `oos_start - 1`). So the carried transition bar's return --
        `log(close[oos_start] / close[oos_start - 1])`, the first bar kept
        after the D1-forced-flat bar is dropped -- is REAL and IDENTICAL on
        the observed side and on EVERY null replicate, while a later bar
        genuinely varies with the seed (the permutation itself is real, only
        the transition bar sits outside it). This is the verified scope
        `panel_windows.BOUNDARY_CARRY_PORTED_REASON` and
        `docs/STATISTICAL_FRAMEWORK.md` §6.3 now describe: it does not give
        the panel path the single-asset layer's DG5 property of permuting and
        scoring the transition bar itself (registered follow-up in
        `tasks.md`). This test would FAIL if a future change moved the panel
        permutation basis to `oos_start - 1` without updating that
        declaration -- it pins the documented behavior, not a bug.
        """
        markets = [m.slice_by_index(0, 400) for m in build_known_edge_universe()[:2]]
        universe = MultiMarketOHLC(markets)
        strategy = _AlwaysLongStrategy({})
        backtester = Backtester(commission_type="percentage")
        symbols = list(universe.symbols)
        oos_start, warmup = 150, 30
        window = DateWindow(
            train_start_ts=universe.index[0],
            train_end_ts=universe.index[oos_start - 1],
            oos_start_ts=universe.index[oos_start],
            oos_end_ts=universe.index[oos_start + 79],
            train_start=0,
            train_end=oos_start,
            oos_start=oos_start,
            oos_end=oos_start + 80,
        )
        observed = WalkForwardLayer._score_panel_window(
            universe, strategy, backtester, window, warmup, symbols, None, True, True
        ).observed_bar_returns

        has_boundary_carry = warmup >= 1 and (window.oos_start - warmup - 1) >= 0
        has_prior_bar = window.oos_start >= 1
        assert has_boundary_carry and has_prior_bar  # this window is the carried case under test
        warm_markets = [m.slice_by_index(window.oos_start - warmup, window.oos_start) for m in universe.markets]
        prior_span = 2 if has_boundary_carry else 1
        prior_bars = [m.slice_by_index(window.oos_start - prior_span, window.oos_start) for m in universe.markets]
        oos_universe = universe.slice_by_index(window.oos_start, window.oos_end)
        position_start = warmup - 1 if has_boundary_carry else warmup

        engine = MonteCarloEngine(use_gpu=False)

        def null_bar_series(perm_idx: int) -> np.ndarray:
            # Mirrors `WFPermutationLayer._execute_panel_layer`'s per-window
            # null loop exactly, for ONE window across several seeds -- an
            # existing-helper-only test seam, no production code added.
            batch = engine.generate_portfolio_permutation_batch(
                oos_universe,
                n_permutations=1,
                scheme=PermutationScheme.TIME_ALIGNED_JOINT,
                seed=derive_permutation_seed(777, 0, perm_idx),
            )
            replicate_markets = [m.to_price_space() if m.is_log_space else m for m in batch.replicates[0].markets]
            combined_markets = [
                OHLCData(
                    pd.concat([warm_m.data, perm_m.data]),
                    warm_m.symbol,
                    warm_m.timeframe,
                    is_log_space=warm_m.is_log_space,
                )
                for warm_m, perm_m in zip(warm_markets, replicate_markets)
            ]
            panel_positions_full = strategy.resolve_universe_positions(
                MultiMarketOHLC(combined_markets), allow_long=True, allow_short=False
            )
            null_positions = {s: panel_positions_full[s].iloc[position_start:] for s in symbols}
            scored_markets = [
                OHLCData(
                    pd.concat([prior_m.data, perm_m.data]),
                    prior_m.symbol,
                    prior_m.timeframe,
                    is_log_space=prior_m.is_log_space,
                )
                for prior_m, perm_m in zip(prior_bars, replicate_markets)
            ]
            null_result = backtester.run_portfolio_backtest(
                PanelPositions(symbols=symbols, positions_by_symbol=null_positions), scored_markets
            )
            null_all_bars = PortfolioReturnSeriesProducer.from_panel(
                null_result.per_asset_backtesters, None, ReturnSeriesKind.ALL_BARS
            )
            return null_all_bars.values[1:]

        replicate_series = [null_bar_series(perm_idx) for perm_idx in range(3)]

        for series in replicate_series:
            assert series[0] == pytest.approx(observed[0], abs=1e-12)

        later_bar_values = {round(float(series[-1]), 12) for series in replicate_series}
        assert len(later_bar_values) > 1


class TestDerivePanelL2Seed:
    """C.1 (design §4): panel Layer 2's per-replicate seed is a pure function
    of `(root, r)` on its OWN spawn-key stream, disjoint from every
    `(window, r)` key Layer 4's `derive_permutation_seed` uses."""

    def test_stream_constant_is_the_reserved_top_uint32(self):
        assert PANEL_L2_STREAM == 2**32 - 1

    def test_seed_is_seed_sequence_on_the_panel_l2_spawn_key(self):
        for root, replicate in [(0, 0), (12345, 7), (2**31, 998)]:
            expected = np.random.SeedSequence(entropy=root, spawn_key=(2**32 - 1, replicate)).generate_state(
                1, dtype=np.uint32
            )[0]
            assert derive_panel_l2_seed(root, replicate) == int(expected)

    def test_seed_is_stateless_and_replicate_specific(self):
        seeds = [derive_panel_l2_seed(20260929, r) for r in range(200)]
        assert seeds == [derive_panel_l2_seed(20260929, r) for r in range(200)]
        assert len(set(seeds)) == 200

    def test_never_collides_with_layer_4_window_keys(self):
        root = 20260929
        panel_l2_seeds = {derive_panel_l2_seed(root, r) for r in range(200)}
        layer_4_seeds = {derive_permutation_seed(root, window, r) for window in range(40) for r in range(200)}
        assert panel_l2_seeds.isdisjoint(layer_4_seeds)


def _reopt_run(strategy_class, grid, n_permutations=3, seed=11):
    context = panel_context(n6_universe(n6_sample(seed)), strategy_class, grid)
    l3_result = WalkForwardLayer()._execute_layer(context, reopt_wf_config())
    return context, l3_result, WFPermutationLayerConfig(n_permutations=n_permutations, alpha=0.05)


def _record_scoring_params(monkeypatch, strategy_class):
    recorded = []
    original = Strategy.resolve_universe_positions

    def spy(self, universe, allow_long, allow_short):
        recorded.append(dict(self.parameters))
        return original(self, universe, allow_long, allow_short)

    monkeypatch.setattr(strategy_class, "resolve_universe_positions", spy)
    return recorded


class TestLayer4ReadsPerWindowSelections:
    """D.16/D.17 (VDG3, PVP2): every Layer 4 null replicate of window w is
    scored under θ̂_w from `_panel_window_selections[w]` -- no single
    up-front parameter set, no re-selection inside the replicate loop (the
    layer stays conditional on θ̂_w) -- and a non-admitted window is skipped
    entirely."""

    def test_each_windows_replicates_use_that_windows_selection(self, monkeypatch):
        context, _, config = _reopt_run(PanelMomentumCalibrationStrategy, REOPT_GRID)
        selections = context.memory_cache["_panel_window_selections"]
        assert len({tuple(sorted(sel.params.items())) for sel in selections.values()}) > 1

        recorded = _record_scoring_params(monkeypatch, PanelMomentumCalibrationStrategy)
        WFPermutationLayer()._execute_layer(context, config)

        expected = [selections[w].params for w in sorted(selections) for _ in range(config.n_permutations)]
        assert recorded == expected

    def test_non_admitted_window_draws_no_replicate(self, monkeypatch):
        context, _, config = _reopt_run(LateStarterStrategy, {"period": [3, 4]})
        selections = context.memory_cache["_panel_window_selections"]
        assert selections[0].admitted is False

        recorded = _record_scoring_params(monkeypatch, LateStarterStrategy)
        result = WFPermutationLayer()._execute_layer(context, config)

        assert recorded == [selections[w].params for w in (1, 2, 3) for _ in range(config.n_permutations)]
        assert result.verdict.n_windows == 3
        assert len(result.verdict.shared_index_digests) == 3


class TestLayer4ObservedEqualsLayer3Pooled:
    """D.18/D.19 (PVP5): Layer 4's observed criterion IS Layer 3's pooled OOS
    statistic, bit for bit -- both come from the same cache through the one
    pooling rule."""

    @pytest.mark.parametrize(
        "strategy_class, grid",
        [(PanelMomentumCalibrationStrategy, REOPT_GRID), (LateStarterStrategy, {"period": [3, 4]})],
    )
    def test_observed_statistic_is_bitwise_the_layer_3_pooled_total(self, strategy_class, grid):
        context, l3_result, config = _reopt_run(strategy_class, grid)
        l4_result = WFPermutationLayer()._execute_layer(context, config)
        assert l4_result.verdict.observed_statistic == l3_result.pooled_oos_total_return


class TestPanelNullReplicateSpace:
    """A Layer 4 null replicate is stitched onto the observed warm-up and
    prior bars in the OBSERVED markets' space. The engine always returns log
    space replicates; converting them to price space unconditionally puts a
    spurious level jump at the junction of a log-space universe and makes the
    null unbeatable.

    Exact invariant used: a panel held long through every warm-up and OOS bar
    trades nowhere inside the windows, the joint permutation keeps each
    window's first bar anchored and its bar returns' multiset intact, so every
    replicate's pooled total telescopes to the observed pooled total."""

    @pytest.mark.parametrize("space", ["log", "price"])
    def test_held_long_null_equals_the_observed_statistic(self, space):
        universe = n6_universe(n6_sample(11))
        if space == "price":
            universe = universe.to_price_space()
        assert all(m.is_log_space is (space == "log") for m in universe.markets)
        context = panel_context(universe, TogglesThenHoldsStrategy, {"switch_day": [90]})
        WalkForwardLayer()._execute_layer(context, reopt_wf_config())
        assert all(s.admitted for s in context.memory_cache["_panel_window_selections"].values())

        result = WFPermutationLayer()._execute_layer(context, WFPermutationLayerConfig(n_permutations=5, alpha=0.05))
        observed = result.verdict.observed_statistic
        np.testing.assert_allclose(result.null_statistics, observed, rtol=0.0, atol=1e-12)
        assert (
            pd.Timestamp(N6_START_DATE) + pd.Timedelta(days=90)
            < universe.index[context.memory_cache["_panel_windows"][0].oos_start - 25]
        )
