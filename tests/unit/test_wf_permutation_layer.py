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
import pytest
from fixtures.synthetic_scanner import (
    SCANNER_STRATEGY_PARAMS,
    ThresholdContinuationScanner,
    build_known_edge_universe,
    build_known_no_edge_universe,
)

from src.core.backtest import Backtester
from src.core.portfolio_objective import PanelObjective, PanelObjectiveResult
from src.core.portfolio_return_series import PortfolioReturnSeriesProducer
from src.core.return_series import ReturnSeriesKind
from src.core.validation.base.config_classes import (
    PortfolioValidationConfig,
    WalkForwardLayerConfig,
    WFPermutationLayerConfig,
)
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.walk_forward_layer import PanelAdmissionRefusedError, WalkForwardLayer
from src.core.validation.layers.wf_permutation_layer import (
    PortfolioPooledResult,
    WFPermutationLayer,
    derive_permutation_seed,
)
from src.core.validation.results.wf_permutation_results import PooledRefusalReason, PooledVerdict
from src.preprocessing import MultiMarketOHLC
from src.simulation import MonteCarloEngine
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
        portfolio_config=PortfolioValidationConfig(fixed_params=SCANNER_STRATEGY_PARAMS),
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
        assert all(d is not None for d in digests)
        # Judgment Day round 2, fix 4: this distinctness assertion relies on
        # `_panel_context`'s windows being large enough (~80 bars each here)
        # that a permutation-space birthday collision across windows is
        # negligible. A fixture with single-digit-bar windows would make this
        # assertion flaky BY CONSTRUCTION (a real, if rare, digest collision
        # between two independently-drawn permutations) rather than by an
        # actual regression in `derive_permutation_seed`'s per-window keying.
        assert len(set(digests)) == len(digests), (
            f"expected every window's recorded digest to be distinct, got {digests}"
        )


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
                raise RuntimeError("forced replicate failure")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Backtester, "run_portfolio_backtest", flaky)
        result = WFPermutationLayer()._execute_layer(context, config)

        assert result.verdict.verdict is PooledVerdict.NOT_VALIDATABLE
        assert result.verdict.refusal_reason is PooledRefusalReason.REPLICATE_ATTRITION
        assert result.verdict.p_value is None
        assert result.verdict.n_valid_replicates < result.verdict.n_attempted_replicates

    def test_insufficient_granularity_refuses_not_validatable(self):
        context, config = _panel_context(build_known_no_edge_universe, n_bars=250, n_permutations=2)
        result = WFPermutationLayer()._execute_layer(context, config)

        assert result.verdict.verdict is PooledVerdict.NOT_VALIDATABLE
        assert result.verdict.refusal_reason is PooledRefusalReason.INSUFFICIENT_GRANULARITY
        assert result.verdict.p_value is None


class TestTransitionBarContainment:
    """Judgment Day round 1, Block 2: the D1-forced flat bar at each window's
    own oos_start is an engine artifact, never a real observation -- dropped
    uniformly from every per-window observed AND null series (contained, not
    the full single-asset Contract-A carry port, which is deferred to Slice
    3b; see tasks.md and `panel_windows.TRANSITION_BAR_EXCLUSION_REASON`)."""

    def test_l3_cached_window_series_length_excludes_the_transition_bar(self):
        context, _ = _panel_context(build_known_no_edge_universe)
        memory_cache = context.get_memory_cache()
        windows = memory_cache["_panel_windows"]
        cache = memory_cache["_panel_oos_bar_returns_cache"]
        for period_idx, window in enumerate(windows):
            assert len(cache[period_idx]) == window.oos_size - 1

    def test_l3_result_declares_transition_bar_exclusion(self):
        markets = [m.slice_by_index(0, 400) for m in build_known_no_edge_universe()[:4]]
        universe = MultiMarketOHLC(markets)
        context = LayerExecutionContext(
            data=markets[0],
            strategy_class=ThresholdContinuationScanner,
            optimizer=None,
            memory_cache={},
            random_state=7,
            universe=universe,
            portfolio_config=PortfolioValidationConfig(fixed_params=SCANNER_STRATEGY_PARAMS),
        )
        wf_config = WalkForwardLayerConfig(
            train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200
        )
        l3_result = WalkForwardLayer()._execute_layer(context, wf_config)
        assert l3_result.transition_bar_excluded is True
        assert l3_result.transition_bar_exclusion_reason

    def test_l4_pooled_verdict_declares_transition_bar_exclusion(self):
        context, config = _panel_context(build_known_no_edge_universe)
        result = WFPermutationLayer()._execute_layer(context, config)
        assert result.verdict.transition_bar_excluded is True
        assert result.verdict.transition_bar_exclusion_reason


class TestDG22TypedAdmissionRefusal:
    """Judgment Day round 1, Block 3.5: the DG22 admission gate raises a typed
    exception, consistent with `CausalityViolationError`/`ReplicateAlignmentError`
    in this same codebase, rather than a bare `RuntimeError`."""

    def test_admission_refusal_raises_typed_exception(self, monkeypatch):
        markets = [m.slice_by_index(0, 400) for m in build_known_edge_universe()[:4]]
        universe = MultiMarketOHLC(markets)
        context = LayerExecutionContext(
            data=markets[0],
            strategy_class=ThresholdContinuationScanner,
            optimizer=None,
            memory_cache={},
            random_state=7,
            universe=universe,
            portfolio_config=PortfolioValidationConfig(fixed_params=SCANNER_STRATEGY_PARAMS),
        )

        def fake_evaluate(self, params):
            return PanelObjectiveResult(
                params=params,
                per_asset_n_trades={},
                total_n_trades=1,
                min_trades_threshold=100,
                passes_min_trades_gate=False,
                portfolio_total_return=float("-inf"),
            )

        monkeypatch.setattr(PanelObjective, "evaluate", fake_evaluate)
        wf_config = WalkForwardLayerConfig(
            train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200
        )
        with pytest.raises(PanelAdmissionRefusedError):
            WalkForwardLayer()._execute_layer(context, wf_config)
