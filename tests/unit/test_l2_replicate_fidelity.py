"""Unit tests for Layer 2 (permutation test) replicate fidelity — P9.

DG17: null replicates must run the SAME search procedure and budget the
original in-sample run used, read from that run's own configuration, never a
hardcoded grid search. Before this fix, `PermutationLayer` unconditionally
passed `min_trades_for_metric` to `context.optimizer.optimize_multiple(...)`.
`StrategyOptimizer.optimize()` accepts that kwarg; `HybridBayesianOptimizer`-
shaped optimizers do not (their `optimize(self, data)` takes no extra kwargs),
so `BaseOptimizer.optimize_multiple`'s default per-dataset loop raised a
`TypeError` on EVERY replicate, silently caught and turned into a FAILED
`OptimizationResult` — the search never actually ran, and the layer reported
a confident NOT_VALIDATABLE degenerate-null verdict instead of the crash that
was actually happening. A replicate search "substituted with something
cheaper" (here: nothing at all) must FAIL a fidelity test, not sail through.

DG18/M5: the L2 result carries a `trend + training_bias + skill` decomposition
of the observed in-sample performance, verified against
`MCPT_TRN.CPP:357,371,385-394` (see `permutation_results.py` for the full
derivation and the bar-vs-trade adaptation this module records).
"""

import math
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.core.optimization import BaseOptimizer
from src.core.result_types.optimization_results import OptimizationResult
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import PermutationLayerConfig
from src.core.validation.layers.permutation_layer import PermutationLayer
from src.core.validation.results.permutation_results import PermutationFidelityResults
from src.preprocessing import MetricType, OHLCData
from src.simulation.autocorr_detection import AutocorrelationDetector
from src.simulation.monte_carlo_engine import MonteCarloEngine, MonteCarloResult


class _DummyStrategy(Strategy):
    """Never instantiated by the fake optimizer below — only its class object
    is needed to satisfy `BaseOptimizer.__init__`'s `issubclass` check."""

    def _validate_parameters(self) -> None:
        return None

    def generate_signals(self, data):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_prices(n: int = 300, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    prices = 100 + np.cumsum(np.random.normal(0, 0.5, n))
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.005,
            "Low": prices * 0.995,
            "Close": prices,
            "Volume": np.random.randint(1000, 10000, n),
        },
        index=dates,
    )


def _make_ohlc(df: pd.DataFrame, symbol: str = "TEST", is_log_space: bool = False) -> OHLCData:
    return OHLCData(df, symbol=symbol, timeframe="1d", is_log_space=is_log_space)


def _make_context(
    insample_ohlc: OHLCData,
    best_n_trades: int = 40,
    best_performance: float = 1.2,
    original_optimization_result: Optional[OptimizationResult] = None,
) -> Any:
    """Minimal mocked LayerExecutionContext for PermutationLayer._execute_layer."""
    ctx = MagicMock()
    ctx.universe = None  # single-asset path: a bare MagicMock attribute is truthy
    ctx.get_insample_data.return_value = insample_ohlc
    ctx.data = insample_ohlc
    ctx.random_state = 42
    ctx.enable_phase_reports = False
    ctx.output_dir = None

    layer1_result = MagicMock()
    layer1_result.best_performance = best_performance
    layer1_result.best_n_trades = best_n_trades
    layer1_result.optimization_result = original_optimization_result
    memory_cache: Dict[str, Any] = {"layer_1_optimization": layer1_result}
    ctx.get_memory_cache.return_value = memory_cache

    return ctx


def _run_layer_with_mocked_engine(
    ctx, config: PermutationLayerConfig, n_permutations: int
) -> PermutationFidelityResults:
    layer = PermutationLayer()
    with patch("src.core.validation.layers.permutation_layer.MonteCarloEngine") as mock_engine_cls:
        mock_engine_cls.return_value.generate_permutation_batch.return_value = [object() for _ in range(n_permutations)]
        return layer._execute_layer(ctx, config=config)


def _opt_result(
    best_metric_value: float,
    best_signals: Optional[pd.Series] = None,
    n_evaluations: int = 10,
    n_filtered_by_min_trades: int = 0,
    optimization_success: bool = True,
) -> OptimizationResult:
    return OptimizationResult(
        best_params={},
        best_metric_value=best_metric_value,
        best_signals=best_signals,
        best_backtest_result=None,
        best_strategy_returns=None,
        optimization_success=optimization_success,
        n_evaluations=n_evaluations,
        objective_metric="sharpe_ratio",
        n_filtered_by_min_trades=n_filtered_by_min_trades,
    )


# ---------------------------------------------------------------------------
# DG17: search procedure and budget mirrored, scenario "Bayesian search is
# mirrored" (task 9.1)
# ---------------------------------------------------------------------------


class _BayesianStyleFakeOptimizer(BaseOptimizer):
    """Mimics `HybridBayesianOptimizer`'s call shape: `optimize(self, data)`
    only — no `min_trades_for_metric`, no `**kwargs`. A real `BaseOptimizer`
    subclass (not a `MagicMock`) so `optimize_multiple`'s inherited default
    loop and `inspect.signature` introspection both see the REAL signature.
    """

    def __init__(self, strategy_class, backtester, bo_iterations: int, bo_batch_size: int, random_state: int = 0):
        super().__init__(strategy_class, backtester, MetricType.SHARPE_RATIO, random_state)
        self.bo_iterations = bo_iterations
        self.bo_batch_size = bo_batch_size
        self.calls: List[Any] = []

    def get_id(self) -> str:
        return "fake_bayesian_v1"

    def optimize(self, data) -> OptimizationResult:
        self.calls.append(data)
        # Deterministic but varied value per call, so the null is not degenerate.
        value = 0.1 + 0.01 * len(self.calls)
        return _opt_result(best_metric_value=value, n_evaluations=self.bo_iterations * self.bo_batch_size)


class TestSearchProcedureAndBudgetMirrored:
    def test_bayesian_style_optimizer_runs_the_same_search_for_every_replicate(self):
        """A search-procedure-shaped optimizer that only accepts `optimize(data)`
        must NOT crash every replicate — before the fix it did, silently, via
        `BaseOptimizer.optimize_multiple`'s per-dataset `except Exception`."""
        df = _make_prices(300)
        insample_ohlc = _make_ohlc(df)
        original_result = _opt_result(best_metric_value=1.5, n_evaluations=1234)
        ctx = _make_context(insample_ohlc, original_optimization_result=original_result)

        fake_optimizer = _BayesianStyleFakeOptimizer(
            strategy_class=_DummyStrategy, backtester=MagicMock(), bo_iterations=50, bo_batch_size=5
        )
        ctx.optimizer = fake_optimizer

        config = PermutationLayerConfig(n_permutations=7, metric=MetricType.SHARPE_RATIO)
        result = _run_layer_with_mocked_engine(ctx, config, n_permutations=7)

        # Every replicate dataset actually reached the fake's optimize() — the
        # search really ran, it was not silently substituted with nothing.
        assert len(fake_optimizer.calls) == 7
        assert result.recommendation in {"PASS", "FAIL"}
        assert result.recommendation != "NOT_VALIDATABLE"
        assert not math.isnan(result.p_value)

        assert isinstance(result, PermutationFidelityResults)
        assert result.search_procedure == "_BayesianStyleFakeOptimizer"
        # Budget mirrors the ORIGINAL run's own evaluation count (Layer 1's
        # cached result), not a value invented by Layer 2.
        assert result.search_budget == 1234
        assert result.compound_null_declaration != ""

    def test_a_replicate_search_ignoring_the_configured_kwarg_fails_every_dataset(self):
        """Documents the failure mode the fix avoids: calling
        `optimize_multiple` with the grid-search-only `min_trades_for_metric`
        kwarg directly on a Bayesian-shaped optimizer makes EVERY dataset come
        back failed — "a cheaper search" is, concretely, no search at all."""
        fake_optimizer = _BayesianStyleFakeOptimizer(
            strategy_class=_DummyStrategy, backtester=MagicMock(), bo_iterations=50, bo_batch_size=5
        )
        datasets = [object(), object(), object()]

        results = fake_optimizer.optimize_multiple(datasets, min_trades_for_metric=5)

        assert len(results) == 3
        assert all(not r.optimization_success for r in results)
        assert len(fake_optimizer.calls) == 0, "optimize() must never have been reached successfully"

    def test_grid_search_optimizer_still_receives_min_trades_for_metric(self):
        """Regression: the fix must not stop passing `min_trades_for_metric`
        to optimizers that DO accept it (the production grid-search path)."""
        df = _make_prices(300)
        insample_ohlc = _make_ohlc(df)
        original_result = _opt_result(best_metric_value=1.0, n_evaluations=20)
        ctx = _make_context(insample_ohlc, best_n_trades=40, original_optimization_result=original_result)

        received_kwargs: List[Dict[str, Any]] = []

        def _capturing_optimize_multiple(datasets, **kwargs):
            received_kwargs.append(kwargs)
            return [_opt_result(best_metric_value=0.1 + 0.01 * i, n_evaluations=20) for i in range(len(datasets))]

        ctx.optimizer.optimize_multiple = _capturing_optimize_multiple
        # `inspect.signature` must see a real `min_trades_for_metric` parameter,
        # which a bare MagicMock method does not expose by name.
        ctx.optimizer.optimize = lambda data, min_trades_for_metric=0: None

        config = PermutationLayerConfig(n_permutations=5, metric=MetricType.SHARPE_RATIO)
        _run_layer_with_mocked_engine(ctx, config, n_permutations=5)

        assert len(received_kwargs) == 1
        assert "min_trades_for_metric" in received_kwargs[0]

    def test_budget_is_none_and_declared_unknown_when_layer1_result_is_unavailable(self):
        """P9 fix (b): `search_budget=0` used to mean BOTH "the original run
        evaluated zero param sets" and "Layer 1's cached result is
        unavailable" — indistinguishable. Absence must read as absence, and
        the rendered compound-null sentence must say so in plain language
        rather than interpolate a misleading `budget=0 evaluations`."""
        df = _make_prices(300)
        insample_ohlc = _make_ohlc(df)
        ctx = _make_context(insample_ohlc, best_performance=1.2, original_optimization_result=None)

        replicate_results = [_opt_result(best_metric_value=v) for v in [0.1, 0.2, 0.3, 0.4, 0.5]]
        ctx.optimizer.optimize_multiple.return_value = replicate_results

        config = PermutationLayerConfig(n_permutations=5, metric=MetricType.SHARPE_RATIO)
        result = _run_layer_with_mocked_engine(ctx, config, n_permutations=5)

        assert result.search_budget is None
        assert "budget=0" not in result.compound_null_declaration
        assert "unknown" in result.compound_null_declaration.lower()


# ---------------------------------------------------------------------------
# P9 fix (a): the adaptive min-trades filter must state whether it actually
# ran, rather than always reporting a threshold as if it had silently
# filtered zero param sets when the optimizer never received it (DG17).
# ---------------------------------------------------------------------------


class TestMinTradesFilterHonesty:
    def test_filter_not_applied_reports_none_threshold_and_false_flag(self):
        """A Bayesian-shaped optimizer never receives `min_trades_for_metric`
        (see `_resolve_optimizer_kwargs`) — the result must say the adaptive
        filter did NOT run, not report a threshold as if it had run and
        filtered zero param sets."""
        df = _make_prices(300)
        insample_ohlc = _make_ohlc(df)
        original_result = _opt_result(best_metric_value=1.5, n_evaluations=1234)
        ctx = _make_context(insample_ohlc, original_optimization_result=original_result)

        fake_optimizer = _BayesianStyleFakeOptimizer(
            strategy_class=_DummyStrategy, backtester=MagicMock(), bo_iterations=50, bo_batch_size=5
        )
        ctx.optimizer = fake_optimizer

        config = PermutationLayerConfig(n_permutations=7, metric=MetricType.SHARPE_RATIO)
        result = _run_layer_with_mocked_engine(ctx, config, n_permutations=7)

        assert result.min_trades_filter_applied is False
        assert result.min_trades_threshold is None

    def test_filter_applied_reports_threshold_and_true_flag(self):
        """Regression: a grid-search optimizer that DOES accept
        `min_trades_for_metric` must still report the threshold that was
        actually enforced, with the flag set."""
        df = _make_prices(300)
        insample_ohlc = _make_ohlc(df)
        original_result = _opt_result(best_metric_value=1.0, n_evaluations=20)
        ctx = _make_context(insample_ohlc, best_n_trades=40, original_optimization_result=original_result)
        # `inspect.signature` must see a real `min_trades_for_metric` parameter,
        # which a bare MagicMock method does not expose by name.
        ctx.optimizer.optimize = lambda data, min_trades_for_metric=0: None
        ctx.optimizer.optimize_multiple.return_value = [
            _opt_result(best_metric_value=0.1 + 0.01 * i, n_evaluations=20) for i in range(5)
        ]

        config = PermutationLayerConfig(n_permutations=5, metric=MetricType.SHARPE_RATIO)
        result = _run_layer_with_mocked_engine(ctx, config, n_permutations=5)

        assert result.min_trades_filter_applied is True
        assert result.min_trades_threshold is not None


# ---------------------------------------------------------------------------
# DG18/M5: decomposition sums to total, scenario "Decomposition is reported"
# (task 9.2), verified against MCPT_TRN.CPP:357,371,385-394 with a hand-worked
# fixture.
# ---------------------------------------------------------------------------


def _log_close_ohlc(n_bars: int = 11) -> OHLCData:
    """Log-space OHLC whose close is exactly `0, 1, ..., n_bars-1`, so
    `trend_per_return = (n_bars-1 - 0) / (n_bars - 1) = 1.0` — a clean number
    the M5 fixture below is hand-verified against."""
    dates = pd.date_range("2020-01-01", periods=n_bars, freq="D")
    close = np.arange(n_bars, dtype=float)
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1000.0}, index=dates)
    return OHLCData(df, symbol="TREND", timeframe="1d", is_log_space=True)


def _bar_signals(n_bars: int, n_long: int, n_short: int) -> pd.Series:
    n_flat = n_bars - n_long - n_short
    assert n_flat >= 0
    values = [1.0] * n_long + [-1.0] * n_short + [0.0] * n_flat
    return pd.Series(values)


class TestM5DecompositionSumsToTotal:
    def test_decomposition_matches_hand_worked_mcpt_fixture(self):
        """11-bar log-linear close (`trend_per_return = 1.0`).

        Original: performance 15.0, signals 11 long / 0 short bars ->
            original_trend_component = (11-0)*1.0 = 11.0
        Replicate 1: metric 12.0, signals 8 long / 3 short bars ->
            trend_component = (8-3)*1.0 = 5.0 -> training_bias = 12.0-5.0 = 7.0
        Replicate 2: metric 9.0, signals 5 long / 6 short bars ->
            trend_component = (5-6)*1.0 = -1.0 -> training_bias = 9.0-(-1.0) = 10.0
        mean_training_bias = (7.0+10.0)/2 = 8.5
        skill = (15.0 - 8.5) - 11.0 = -4.5
        total = trend + training_bias + skill = 11.0 + 8.5 + (-4.5) = 15.0
        """
        insample_ohlc = _log_close_ohlc(11)
        original_signals = _bar_signals(11, n_long=11, n_short=0)
        original_result = _opt_result(best_metric_value=15.0, best_signals=original_signals, n_evaluations=20)
        ctx = _make_context(insample_ohlc, best_performance=15.0, original_optimization_result=original_result)

        replicate_results = [
            _opt_result(best_metric_value=12.0, best_signals=_bar_signals(11, n_long=8, n_short=3)),
            _opt_result(best_metric_value=9.0, best_signals=_bar_signals(11, n_long=5, n_short=6)),
        ]
        ctx.optimizer.optimize_multiple.return_value = replicate_results

        config = PermutationLayerConfig(n_permutations=2, metric=MetricType.TOTAL_RETURN)
        result = _run_layer_with_mocked_engine(ctx, config, n_permutations=2)

        assert result.trend_per_return == pytest.approx(1.0)
        assert result.original_long_bars == 11
        assert result.original_short_bars == 0
        assert result.trend == pytest.approx(11.0)
        assert result.training_bias == pytest.approx(8.5)
        assert result.skill == pytest.approx(-4.5)
        assert result.trend + result.training_bias + result.skill == pytest.approx(result.test_statistic)
        assert result.test_statistic == pytest.approx(15.0)
        assert result.decomposition_metric_is_return_scale is True
        assert result.decomposition_definition != ""

    def test_decomposition_is_nan_when_original_signals_are_unavailable(self):
        """No `optimization_result` cached from Layer 1 (e.g. `in_sample_performance`
        passed directly): the decomposition cannot be computed and must say so
        rather than fabricate numbers."""
        df = _make_prices(300)
        insample_ohlc = _make_ohlc(df)
        ctx = _make_context(insample_ohlc, best_performance=1.2, original_optimization_result=None)

        replicate_results = [_opt_result(best_metric_value=v) for v in [0.1, 0.2, 0.3, 0.4, 0.5]]
        ctx.optimizer.optimize_multiple.return_value = replicate_results

        config = PermutationLayerConfig(n_permutations=5, metric=MetricType.SHARPE_RATIO)
        result = _run_layer_with_mocked_engine(ctx, config, n_permutations=5)

        assert math.isnan(result.trend)
        assert math.isnan(result.training_bias)
        assert math.isnan(result.skill)
        assert result.decomposition_definition != ""

    def test_decomposition_is_nan_on_a_degenerate_null(self):
        """A degenerate null (forced NOT_VALIDATABLE) must not report a
        decomposition computed from a meaningless mean."""
        df = _make_prices(300)
        insample_ohlc = _make_ohlc(df)
        original_signals = pd.Series([1.0] * 10)
        original_result = _opt_result(best_metric_value=1.2, best_signals=original_signals, n_evaluations=10)
        ctx = _make_context(insample_ohlc, best_performance=1.2, original_optimization_result=original_result)

        # All iterations fully filtered -> degenerate null (matches the existing
        # degenerate-null regression fixture).
        replicate_results = [
            _opt_result(best_metric_value=-np.inf, n_filtered_by_min_trades=10, optimization_success=True)
            for _ in range(999)
        ]
        ctx.optimizer.optimize_multiple.return_value = replicate_results

        config = PermutationLayerConfig(n_permutations=999, metric=MetricType.SHARPE_RATIO)
        with pytest.warns(UserWarning, match="[Dd]egenerate"):
            result = _run_layer_with_mocked_engine(ctx, config, n_permutations=999)

        assert result.recommendation == "NOT_VALIDATABLE"
        assert math.isnan(result.trend)
        assert math.isnan(result.training_bias)
        assert math.isnan(result.skill)


# ---------------------------------------------------------------------------
# WS.P3-W3 (monte_carlo_engine.py part, manifest extension): `preserve_trend`'s
# default block length must route through the DG9 single provider
# `optimal_block_length`, not the ad-hoc `max(5, sqrt(n_movements))` heuristic.
# ---------------------------------------------------------------------------


class TestPreserveTrendDefaultBlockLengthUsesSingleProvider:
    def test_default_block_size_calls_optimal_block_length(self):
        engine = MonteCarloEngine(use_gpu=False, random_state=7)
        n = 400
        dates = pd.date_range("2021-01-01", periods=n, freq="D")
        prices = 100 + np.cumsum(np.random.default_rng(1).normal(0, 0.3, n))
        df = pd.DataFrame(
            {"Open": prices, "High": prices * 1.001, "Low": prices * 0.999, "Close": prices, "Volume": 1000.0},
            index=dates,
        )
        ohlc = OHLCData(df, symbol="BLK", timeframe="1d", is_log_space=False)

        with patch.object(
            AutocorrelationDetector, "optimal_block_length", wraps=AutocorrelationDetector.optimal_block_length
        ) as spy:
            engine.generate_permutation_batch(ohlc, n_permutations=2, preserve_trend=True, seed=3)

        assert spy.called, "preserve_trend's default block length must be sourced from optimal_block_length (DG9)"

    def test_explicit_block_size_bypasses_the_provider(self):
        """An explicit `block_size` is honored verbatim, matching every other
        resampling path's convention (the provider is a DEFAULT, not a
        override)."""
        engine = MonteCarloEngine(use_gpu=False, random_state=7)
        n = 60
        dates = pd.date_range("2021-01-01", periods=n, freq="D")
        prices = 100 + np.cumsum(np.random.default_rng(2).normal(0, 0.3, n))
        df = pd.DataFrame(
            {"Open": prices, "High": prices * 1.001, "Low": prices * 0.999, "Close": prices, "Volume": 1000.0},
            index=dates,
        )
        ohlc = OHLCData(df, symbol="BLK2", timeframe="1d", is_log_space=False)

        with patch.object(AutocorrelationDetector, "optimal_block_length") as spy:
            engine.generate_permutation_batch(ohlc, n_permutations=2, preserve_trend=True, block_size=9, seed=3)

        assert not spy.called


# ---------------------------------------------------------------------------
# WS.P4a-W1b (manifest extension): `MonteCarloResult.autocorrelation` has no
# producer anywhere in production code (Layer 4 consumes
# `generate_permutation_batch`'s `List[OHLCData]` directly, DG8 is enforced and
# recorded typed on `WindowNullResult` instead). Retired as redundant.
# ---------------------------------------------------------------------------


class TestMonteCarloResultAutocorrelationRetired:
    def test_montecarloresult_has_no_autocorrelation_field(self):
        field_names = {f.name for f in __import__("dataclasses").fields(MonteCarloResult)}
        assert "autocorrelation" not in field_names

    def test_convert_to_bootstrap_result_still_works_without_the_field(self):
        engine = MonteCarloEngine(use_gpu=False)
        mc_result = MonteCarloResult(
            statistic=1.0,
            p_value=0.03,
            confidence_interval=(0.0, 2.0),
            effect_size=0.5,
            statistical_power=0.8,
            permutation_distribution=np.array([0.1, 0.2, 0.3]),
            method_used="full_shuffle",
            n_permutations=3,
        )
        bootstrap_result = engine.convert_to_bootstrap_result(mc_result)
        assert bootstrap_result.statistic == 1.0
        assert bootstrap_result.autocorrelation == 0.0
