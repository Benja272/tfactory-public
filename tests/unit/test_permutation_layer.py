"""Panel Layer 2 (design §4, Slice C): the in-sample permutation null re-runs
the SAME panel Layer 1 grid search on every `TIME_ALIGNED_JOINT` replicate.

Ground truth: `specs/validation-decision-gates/spec.md` (VDG1, the panel
analogue of DG17), `specs/execution-contract/spec.md` (PEC2), design.md §4.

Every expectation below is recomputed INDEPENDENTLY of the layer: each
replicate is regenerated from `derive_panel_l2_seed(root, r)` through the real
`generate_portfolio_permutation_batch` and re-scored through the real
`PanelGridEvaluator`, then the max over admissible columns is taken with a
separate formula (`np.max` over the finite mask, lowest index via
`np.flatnonzero`) rather than the layer's own selection helper.
"""

import dataclasses
import pickle
from typing import List, NamedTuple, Optional

import numpy as np
import pandas as pd
import pytest
from fixtures.synthetic_scanner import SCANNER_STRATEGY_GRID, ThresholdContinuationScanner, build_known_edge_universe

from src.core import panel_kernel
from src.core.backtest import Backtester
from src.core.cache.algo_registry import registered_tokens
from src.core.panel_grid_evaluator import PanelGridEvaluation, PanelGridEvaluator, PanelParameterGrid
from src.core.result_types.optimization_results import PanelOptimizationLayerResult
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import (
    OptimizationLayerConfig,
    PermutationLayerConfig,
    PortfolioValidationConfig,
)
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers import permutation_layer
from src.core.validation.layers.optimization_layer import OptimizationLayer
from src.core.validation.layers.permutation_layer import PermutationLayer
from src.core.validation.layers.wf_permutation_layer import derive_panel_l2_seed
from src.core.validation.orchestrator import ValidationOrchestrator
from src.core.validation.results.permutation_results import PortfolioPermutationLayerResult
from src.preprocessing import MultiMarketOHLC, OHLCData, create_ohlc_data
from src.simulation import MonteCarloEngine
from src.simulation.calibration.null_generators import n6_asset_panel
from src.simulation.calibration.panel_adapter import N6PanelOHLCAdapter
from src.simulation.gpu_backend import cp, gpu_device_available
from src.simulation.permutation_scheme import PermutationScheme
from src.simulation.resampling import Alternative, besag_clifford_p_value, resampling_p_value

ROOT_SEED = 20260929


def _market(symbol: str, n_bars: int, seed: int) -> OHLCData:
    """Price-space bars with a real (nonzero) open gap, so the joint
    permutation's gap and intrabar passes both move the replicate."""
    rng = np.random.default_rng(seed)
    closes = 100.0 * np.cumprod(1 + rng.normal(0.0, 0.01, n_bars))
    opens = closes * np.exp(rng.normal(0.0, 0.002, n_bars))
    highs = np.maximum(opens, closes) * 1.002
    lows = np.minimum(opens, closes) * 0.998
    dates = pd.date_range("2023-01-01", periods=n_bars, freq="D")
    frame = pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes}, index=dates)
    return create_ohlc_data(frame, symbol, "1d", log_space=False)


def _above_trailing_mean(close: np.ndarray, lookback: int) -> np.ndarray:
    """Causal trend rule: long while the close sits above the mean of the
    `lookback` closes BEFORE it (the current bar never enters its own mean)."""
    trailing_mean = pd.Series(close).rolling(lookback).mean().shift(1).to_numpy()
    return (close > trailing_mean).astype(int)


class _TrendStrategy(Strategy):
    """Test-only, data-dependent: its trade count and P&L move with the
    replicate's bar order, so the grid winner genuinely changes across
    replicates (a null that re-searches, not one that re-scores a fixed θ)."""

    ALLOW_LONG = True
    ALLOW_SHORT = False
    SIGNALS_ARE_EVENTS = False

    def _validate_parameters(self) -> None:
        if "lookback" not in self.parameters:
            raise ValueError("Missing required parameter: lookback")

    def generate_signals(self, data):
        return self.generate_holding_signals(data).iloc[:, 0]

    def generate_holding_signals(self, data):
        ohlc = self._ensure_ohlc_data(data)
        close = ohlc.data["Close"].to_numpy()
        return pd.DataFrame(
            {"position": _above_trailing_mean(close, self.parameters["lookback"])}, index=ohlc.data.index
        )


def _panel_context(
    strategy_class, param_grid, markets: List[OHLCData], scheme=PermutationScheme.TIME_ALIGNED_JOINT, justification=None
) -> LayerExecutionContext:
    n_bars = len(markets[0].data)
    return LayerExecutionContext(
        data=markets[0],
        strategy_class=strategy_class,
        optimizer=None,
        memory_cache={},
        random_state=ROOT_SEED,
        universe=MultiMarketOHLC(markets),
        portfolio_config=PortfolioValidationConfig(
            param_grid=param_grid, scheme=scheme, independent_per_asset_justification=justification
        ),
        data_boundaries={
            "total_rows": n_bars,
            "insample_start": 0,
            "insample_end": n_bars,
            "oos_start": n_bars,
            "oos_end": n_bars,
        },
    )


def _run_layer_1(context: LayerExecutionContext) -> PanelOptimizationLayerResult:
    layer_1 = OptimizationLayer()._execute_layer(context, OptimizationLayerConfig())
    context.memory_cache["layer_1_optimization"] = layer_1
    return layer_1


def _run_layer_2(context: LayerExecutionContext, n_permutations: int) -> PortfolioPermutationLayerResult:
    return PermutationLayer()._execute_layer(context, PermutationLayerConfig(n_permutations=n_permutations))


class _IndependentNull(NamedTuple):
    statistics: np.ndarray
    selected_indices: List[Optional[int]]
    digests: List[str]


def _independent_null(context: LayerExecutionContext, layer_1: PanelOptimizationLayerResult, n_permutations: int):
    """Regenerates every replicate from its own derived seed and scores the
    FULL grid on it — the layer's expected null, computed outside the layer."""
    insample = context.get_insample_universe()
    engine = MonteCarloEngine(use_gpu=False)
    statistics = np.full(n_permutations, np.nan)
    selected: List[Optional[int]] = []
    digests: List[str] = []
    for replicate_idx in range(n_permutations):
        batch = engine.generate_portfolio_permutation_batch(
            insample,
            n_permutations=1,
            scheme=PermutationScheme.TIME_ALIGNED_JOINT,
            seed=derive_panel_l2_seed(ROOT_SEED, replicate_idx),
        )
        digests.append(batch.evidence.shared_index_digest)
        markets = [
            replicate.to_price_space() if replicate.is_log_space and not observed.is_log_space else replicate
            for replicate, observed in zip(batch.replicates[0].markets, insample.markets)
        ]
        evaluation = PanelGridEvaluator(
            strategy_class=context.strategy_class,
            markets=markets,
            backtester=Backtester(commission_type="percentage"),
        ).evaluate(layer_1.grid)
        finite = np.isfinite(evaluation.objective_values)
        if finite.any():
            maximum = float(np.max(evaluation.objective_values[finite]))
            statistics[replicate_idx] = maximum
            selected.append(int(np.flatnonzero(evaluation.objective_values == maximum)[0]))
        else:
            selected.append(None)
    return _IndependentNull(statistics=statistics, selected_indices=selected, digests=digests)


def _assert_within_parity(actual: np.ndarray, expected: np.ndarray) -> None:
    """Exact on a CPU-only host; on a device host the null is scored on the device
    and GP2's `|x_gpu - x| <= 1e-12 * max(1, |x|)` is the contract (Slice E)."""
    assert np.array_equal(np.isfinite(actual), np.isfinite(expected))
    finite = np.isfinite(expected)
    bound = panel_kernel.PARITY_RELATIVE_TOLERANCE * np.maximum(1.0, np.abs(expected[finite]))
    assert np.all(np.abs(actual[finite] - expected[finite]) <= bound)


def _trend_panel_context():
    markets = [_market(f"SYM{i}", n_bars=120, seed=100 + i) for i in range(3)]
    return _panel_context(_TrendStrategy, {"lookback": [5, 10, 20]}, markets)


class TestPanelLayer2SharedDrawFullGrid:
    """C.3/C.4 (VDG1): one `generate_portfolio_permutation_batch` draw per
    replicate, seeded by `derive_panel_l2_seed(root, r)`, applied to every
    asset AND every grid column; the statistic is the max over the FULL
    grid's admissible columns."""

    N_PERMUTATIONS = 12

    def test_each_replicate_records_its_own_shared_joint_draw(self):
        context = _trend_panel_context()
        layer_1 = _run_layer_1(context)
        result = _run_layer_2(context, self.N_PERMUTATIONS)
        expected = _independent_null(context, layer_1, self.N_PERMUTATIONS)

        assert isinstance(result, PortfolioPermutationLayerResult)
        assert result.scheme is PermutationScheme.TIME_ALIGNED_JOINT
        assert list(result.shared_index_digests) == expected.digests
        assert len(set(result.shared_index_digests)) == self.N_PERMUTATIONS
        assert result.n_assets == 3

    def test_null_statistic_is_the_full_grid_max_on_that_replicate(self):
        context = _trend_panel_context()
        layer_1 = _run_layer_1(context)
        result = _run_layer_2(context, self.N_PERMUTATIONS)
        expected = _independent_null(context, layer_1, self.N_PERMUTATIONS)

        assert result.grid_size == len(layer_1.grid.combos) == 3
        _assert_within_parity(np.asarray(result.null_statistics), expected.statistics)

    def test_replicates_re_select_the_grid_winner(self):
        """A null that only re-scored Layer 1's θ would select one column
        everywhere; the full re-search picks different winners."""
        context = _trend_panel_context()
        layer_1 = _run_layer_1(context)
        result = _run_layer_2(context, self.N_PERMUTATIONS)
        expected = _independent_null(context, layer_1, self.N_PERMUTATIONS)

        assert list(result.selected_indices) == expected.selected_indices
        assert len({index for index in result.selected_indices if index is not None}) > 1

    def test_non_joint_scheme_is_refused(self):
        markets = [_market(f"SYM{i}", n_bars=120, seed=100 + i) for i in range(3)]
        context = _panel_context(
            _TrendStrategy,
            {"lookback": [5, 10]},
            markets,
            scheme=PermutationScheme.INDEPENDENT_PER_ASSET,
            justification="test: Layer 2 must refuse a non-joint scheme",
        )
        _run_layer_1(context)
        with pytest.raises(ValueError, match="TIME_ALIGNED_JOINT"):
            _run_layer_2(context, 3)

    def test_requires_the_panel_layer_1_result(self):
        context = _trend_panel_context()
        with pytest.raises(RuntimeError, match="panel Layer 1"):
            _run_layer_2(context, 3)

    def test_grid_must_match_the_one_layer_1_searched(self):
        context = _trend_panel_context()
        _run_layer_1(context)
        context.portfolio_config = PortfolioValidationConfig(param_grid={"lookback": [5, 10]})
        with pytest.raises(ValueError, match="param_grid"):
            _run_layer_2(context, 3)


class _LeadAssetTrendStrategy(Strategy):
    """Test-only: trades the `_TrendStrategy` rule on `SYM0` ONLY and stays
    flat on every other asset, so each column's portfolio-wide trade count —
    the quantity DG22 gates — is decided by that one asset's column. A long
    lookback trades rarely, so the gate invalidates some replicates."""

    ALLOW_LONG = True
    ALLOW_SHORT = False
    SIGNALS_ARE_EVENTS = False

    def _validate_parameters(self) -> None:
        if "lookback" not in self.parameters:
            raise ValueError("Missing required parameter: lookback")

    def generate_signals(self, data):
        return self.generate_holding_signals(data).iloc[:, 0]

    def generate_holding_signals(self, data):
        ohlc = self._ensure_ohlc_data(data)
        close = ohlc.data["Close"].to_numpy()
        positions = np.zeros(close.size, dtype=int)
        if ohlc.symbol == "SYM0":
            positions = _above_trailing_mean(close, self.parameters["lookback"])
        return pd.DataFrame({"position": positions}, index=ohlc.data.index)


def _lead_asset_context(lookbacks: List[int], market_seed: int) -> LayerExecutionContext:
    markets = [_market(f"SYM{i}", n_bars=120, seed=10 * market_seed + i) for i in range(3)]
    return _panel_context(_LeadAssetTrendStrategy, {"lookback": lookbacks}, markets)


class TestPanelLayer2GateInvalidatedReplicates:
    """C.5/C.6/C.7 (VDG1): a replicate the panel min-trades gate invalidates
    (no admissible column) is `NaN` — never `0` or `-inf` — and counts toward
    `MAX_INVALID_PERMUTATION_FRACTION` like any other invalid replicate."""

    N_PERMUTATIONS = 40

    def test_gate_invalidated_replicates_count_toward_attrition(self):
        context = _lead_asset_context([16, 20], market_seed=1)
        layer_1 = _run_layer_1(context)
        result = _run_layer_2(context, self.N_PERMUTATIONS)
        expected = _independent_null(context, layer_1, self.N_PERMUTATIONS)
        n_expected_invalid = int(np.sum(np.isnan(expected.statistics)))

        # Non-trivial by construction: some replicates gated, a minority.
        assert 0 < n_expected_invalid < self.N_PERMUTATIONS // 2
        assert result.n_invalid == n_expected_invalid
        assert result.n_valid == self.N_PERMUTATIONS - n_expected_invalid
        assert result.invalid_fraction == n_expected_invalid / self.N_PERMUTATIONS
        assert result.degenerate_null is False
        assert result.recommendation in {"PASS", "FAIL"}

    def test_zero_admissible_replicate_is_nan(self):
        context = _lead_asset_context([16, 20], market_seed=1)
        layer_1 = _run_layer_1(context)
        result = _run_layer_2(context, self.N_PERMUTATIONS)
        expected = _independent_null(context, layer_1, self.N_PERMUTATIONS)

        null = np.asarray(result.null_statistics)
        gated = np.isnan(expected.statistics)
        assert gated.any()
        assert np.all(np.isnan(null[gated]))
        assert np.all(np.isfinite(null[~gated]))
        assert [result.selected_indices[i] for i in np.flatnonzero(gated)] == [None] * int(gated.sum())

    def test_majority_gated_null_is_not_validatable(self):
        """The degenerate-null guard fires on attrition: p is NaN, never a
        confident-looking number from a null that lost most of its draws."""
        context = _lead_asset_context([30], market_seed=2)
        _run_layer_1(context)
        result = _run_layer_2(context, self.N_PERMUTATIONS)

        assert result.invalid_fraction > 0.5
        assert result.degenerate_null is True
        assert result.recommendation == "NOT_VALIDATABLE"
        assert np.isnan(result.p_value)
        assert result.is_significant is False


class TestPanelLayer2PValue:
    """C.8/C.9: `resampling_p_value(observed=L1.best_objective, null, GREATER,
    n_attempted=R)`, the existing primitive called unmodified — invalid
    (NaN) replicates leave the denominator, never count as "better"."""

    N_PERMUTATIONS = 40

    def test_p_value_is_the_unmodified_resampling_primitive(self):
        context = _lead_asset_context([16, 20], market_seed=1)
        layer_1 = _run_layer_1(context)
        result = _run_layer_2(context, self.N_PERMUTATIONS)
        expected = _independent_null(context, layer_1, self.N_PERMUTATIONS)

        primitive = resampling_p_value(
            layer_1.best_objective, expected.statistics, Alternative.GREATER, n_attempted=self.N_PERMUTATIONS
        )
        assert result.observed_statistic == layer_1.best_objective
        assert result.p_value == primitive.p_value
        assert result.p_min == primitive.p_min
        assert result.n_permutations_attempted == primitive.n_attempted == self.N_PERMUTATIONS

    def test_p_value_counts_only_valid_replicates(self):
        """Triangulation by hand: (n_better + 1) / (n_valid + 1) over the
        FINITE replicates only."""
        context = _lead_asset_context([16, 20], market_seed=1)
        layer_1 = _run_layer_1(context)
        result = _run_layer_2(context, self.N_PERMUTATIONS)

        null = np.asarray(result.null_statistics)
        finite = null[np.isfinite(null)]
        assert finite.size < self.N_PERMUTATIONS
        n_better = int(np.sum(finite >= layer_1.best_objective))
        assert result.p_value == (n_better + 1) / (finite.size + 1)
        assert result.is_significant is (result.p_value < 0.05)
        assert result.recommendation == ("PASS" if result.is_significant else "FAIL")

    def test_trend_panel_p_value_matches_the_primitive(self):
        context = _trend_panel_context()
        layer_1 = _run_layer_1(context)
        result = _run_layer_2(context, 12)
        expected = _independent_null(context, layer_1, 12)

        primitive = resampling_p_value(layer_1.best_objective, expected.statistics, Alternative.GREATER, n_attempted=12)
        assert result.n_invalid == 0
        assert result.p_value == primitive.p_value


class _TiedTrendStrategy(Strategy):
    """Test-only: `"a"` and `"b"` encode the IDENTICAL data-dependent trend
    rule (so they tie exactly on every replicate); `"flat"` never trades."""

    ALLOW_LONG = True
    ALLOW_SHORT = False
    SIGNALS_ARE_EVENTS = False

    def _validate_parameters(self) -> None:
        if self.parameters.get("variant") not in {"a", "b", "flat"}:
            raise ValueError("variant must be one of 'a', 'b', 'flat'")

    def generate_signals(self, data):
        return self.generate_holding_signals(data).iloc[:, 0]

    def generate_holding_signals(self, data):
        ohlc = self._ensure_ohlc_data(data)
        close = ohlc.data["Close"].to_numpy()
        positions = np.zeros(close.size, dtype=int)
        if self.parameters["variant"] != "flat":
            positions = _above_trailing_mean(close, 10)
        return pd.DataFrame({"position": positions}, index=ohlc.data.index)


def _evaluation_with(objective_values) -> PanelGridEvaluation:
    values = np.asarray(objective_values, dtype=np.float64)
    grid = PanelParameterGrid.from_param_grid(_TiedTrendStrategy, {"variant": ["a", "b", "flat"][: values.size]})
    return PanelGridEvaluation(
        grid=grid,
        objective_values=values,
        trade_counts=np.zeros(values.size, dtype=np.int64),
        per_asset_trade_counts=np.zeros((1, values.size), dtype=np.int64),
        bar_returns=np.zeros((2, values.size)),
        min_trades_threshold=2,
        n_admissible=int(np.isfinite(values).sum()),
        n_gated_out=int((~np.isfinite(values)).sum()),
    )


class TestGridTieRule:
    """C.10/C.11 (VDG1): ONE deterministic tie rule — lowest grid index among
    the maxima — shared by panel Layer 1 and every Layer 2 replicate."""

    def test_ties_resolve_to_the_lowest_grid_index(self):
        assert _evaluation_with([0.1, 0.3, 0.3]).best_index() == 1
        assert _evaluation_with([0.3, 0.3, -np.inf]).best_index() == 0

    def test_gated_out_columns_never_win(self):
        assert _evaluation_with([-np.inf, -0.2, -np.inf]).best_index() == 1

    def test_no_admissible_column_selects_nothing(self):
        assert _evaluation_with([-np.inf, -np.inf]).best_index() is None

    def test_nan_objective_is_a_defect_not_a_winner(self):
        """`np.argmax` treats NaN as the maximum; a NaN objective is a
        computation defect and must raise rather than be selected."""
        with pytest.raises(ValueError, match="NaN"):
            _evaluation_with([0.1, np.nan, 0.2]).best_index()

    @pytest.mark.parametrize("variants", [["a", "b", "flat"], ["b", "a", "flat"]])
    def test_layer_2_replicates_use_the_layer_1_rule(self, variants):
        markets = [_market(f"SYM{i}", n_bars=120, seed=100 + i) for i in range(3)]
        context = _panel_context(_TiedTrendStrategy, {"variant": variants}, markets)
        layer_1 = _run_layer_1(context)
        result = _run_layer_2(context, 8)

        assert layer_1.best_params == {"variant": variants[0]}
        valid = [index for index in result.selected_indices if index is not None]
        assert len(valid) == 8
        assert valid == [0] * 8

    def test_repeated_runs_select_the_same_winners(self):
        first = _run_layer_2_on_fresh_trend_context()
        second = _run_layer_2_on_fresh_trend_context()
        assert first.selected_indices == second.selected_indices
        assert first.null_statistics == second.null_statistics


def _run_layer_2_on_fresh_trend_context() -> PortfolioPermutationLayerResult:
    context = _trend_panel_context()
    _run_layer_1(context)
    return _run_layer_2(context, 8)


class _BuyAndHoldStrategy(Strategy):
    """Test-only: long on every bar, whatever the variant — the P&L of every
    column is each asset's own telescoping total return."""

    ALLOW_LONG = True
    ALLOW_SHORT = False
    SIGNALS_ARE_EVENTS = False

    def _validate_parameters(self) -> None:
        if "variant" not in self.parameters:
            raise ValueError("Missing required parameter: variant")

    def generate_signals(self, data):
        return self.generate_holding_signals(data).iloc[:, 0]

    def generate_holding_signals(self, data):
        ohlc = self._ensure_ohlc_data(data)
        return pd.DataFrame({"position": np.ones(len(ohlc.data), dtype=int)}, index=ohlc.data.index)


class TestBuyAndHoldTelescopingInvariance:
    """C.12 (regression, SC12 study): per-asset buy-and-hold total return
    telescopes to `Close[-1] - Close[0]` and is invariant under any bar
    permutation — it must stay so for every replicate panel Layer 2 draws
    (derived seed, one shared draw, conversion back to the observed space).

    MEASURED, not assumed: that invariance does NOT carry over to the panel
    Layer 2 grid statistic of a buy-and-hold column. Contract A holds bar 0
    flat, so the FIRST movement is never scored, and the entry cost lands on
    the first held bar; the permutation moves which movement falls there. The
    statistic is exactly the pooled telescoping total minus that unscored
    movement, and its null keeps real spread.
    """

    N_PERMUTATIONS = 12

    def _zero_gap_context(self) -> LayerExecutionContext:
        universe = N6PanelOHLCAdapter().build(n6_asset_panel(rho=0.5, n_assets=5, n_obs=40, seed=7))
        return _panel_context(_BuyAndHoldStrategy, {"variant": ["a", "b"]}, list(universe.markets))

    def _replicate_markets(self, context: LayerExecutionContext, replicate_idx: int) -> List[OHLCData]:
        insample = context.get_insample_universe()
        batch = MonteCarloEngine(use_gpu=False).generate_portfolio_permutation_batch(
            insample, n_permutations=1, seed=derive_panel_l2_seed(ROOT_SEED, replicate_idx)
        )
        return PermutationLayer._in_observed_space(batch.replicates[0], insample)

    @pytest.mark.parametrize("panel", ["price_space_with_gaps", "log_space_zero_gap"])
    def test_every_layer_2_replicate_preserves_per_asset_total_return(self, panel):
        context = _trend_panel_context() if panel == "price_space_with_gaps" else self._zero_gap_context()
        observed_totals = [float(np.sum(m.compute_log_returns())) for m in context.get_insample_universe().markets]
        for replicate_idx in range(self.N_PERMUTATIONS):
            replicate_totals = [
                float(np.sum(m.compute_log_returns())) for m in self._replicate_markets(context, replicate_idx)
            ]
            np.testing.assert_allclose(replicate_totals, observed_totals, rtol=0.0, atol=1e-12)

    def test_grid_statistic_is_the_total_minus_the_unscored_first_movement(self):
        context = self._zero_gap_context()
        _run_layer_1(context)
        result = _run_layer_2(context, self.N_PERMUTATIONS)
        backtester = Backtester(commission_type="percentage")
        transition_cost = backtester.slippage + backtester._calculate_commission_cost_percentage()

        for replicate_idx, null_value in enumerate(result.null_statistics):
            per_asset = np.stack(
                [m.compute_log_returns().to_numpy() for m in self._replicate_markets(context, replicate_idx)]
            )
            scored = per_asset[:, 1:].copy()
            scored[:, 0] -= transition_cost
            expected = float(np.sum(np.log1p(np.mean(np.expm1(scored), axis=0))))
            assert null_value == pytest.approx(expected, abs=1e-12)
        assert np.std(np.asarray(result.null_statistics)) > 1e-12
        assert result.degenerate_null is False


class TestZeroSpreadNullIsRefused:
    """C.7: the zero-variance half of the shared degenerate-null guard. On a
    constant-drift panel every permutation reproduces the same history, so
    every replicate scores the observed value and the null carries no
    information — NOT_VALIDATABLE with p = NaN."""

    def test_constant_drift_panel_null_is_degenerate(self):
        n_bars = 60
        dates = pd.date_range("2023-01-01", periods=n_bars, freq="D")
        markets = []
        for i in range(5):
            closes = 100.0 * np.exp(0.001 * (i + 1) * np.arange(n_bars))
            frame = pd.DataFrame(
                {"Open": closes, "High": closes * 1.001, "Low": closes * 0.999, "Close": closes}, index=dates
            )
            markets.append(create_ohlc_data(frame, f"SYM{i}", "1d", log_space=False))
        context = _panel_context(_TrendStrategy, {"lookback": [3, 5]}, markets)
        layer_1 = _run_layer_1(context)
        result = _run_layer_2(context, 10)

        np.testing.assert_allclose(np.asarray(result.null_statistics), layer_1.best_objective, rtol=0.0, atol=1e-12)
        assert result.n_invalid == 0
        assert result.degenerate_null is True
        assert result.recommendation == "NOT_VALIDATABLE"
        assert np.isnan(result.p_value)


class TestPanelLayer2ResultEvidence:
    """C.13: the result carries the evidence a reader needs to audit the null
    — scheme, one shared-draw digest per replicate, grid size, the
    degenerate-null flag, the replay root seed — and states the null."""

    def test_evidence_fields(self):
        context = _trend_panel_context()
        layer_1 = _run_layer_1(context)
        result = _run_layer_2(context, 6)

        assert result.scheme is PermutationScheme.TIME_ALIGNED_JOINT
        assert len(result.shared_index_digests) == result.n_permutations_attempted == 6
        assert result.grid_size == 3
        assert result.min_trades_threshold == layer_1.min_trades_threshold
        assert result.root_seed == ROOT_SEED
        assert isinstance(result.degenerate_null, bool)

    def test_block_evidence_follows_preserve_trend(self):
        context = _trend_panel_context()
        _run_layer_1(context)
        shuffled = _run_layer_2(context, 3)
        blocked = PermutationLayer()._execute_layer(
            context, PermutationLayerConfig(n_permutations=3, preserve_trend=True)
        )

        assert shuffled.preserve_trend is False
        assert shuffled.block_size is None
        assert blocked.preserve_trend is True
        assert isinstance(blocked.block_size, int) and blocked.block_size >= 1

    def test_compound_null_is_declared(self):
        context = _trend_panel_context()
        _run_layer_1(context)
        result = _run_layer_2(context, 6)

        declaration = result.compound_null_declaration
        assert "TIME_ALIGNED_JOINT" in declaration
        assert "3 grid combinations" in declaration
        assert "6 replicates" in declaration

    def test_result_survives_a_pickle_round_trip(self):
        """The persistent cache stores layer results as pickles. The result
        holds only plain typed fields (no engine-owned objects), so it
        pickles even after `test_cupy_optional` re-imports the engines."""
        context = _trend_panel_context()
        _run_layer_1(context)
        result = _run_layer_2(context, 4)
        restored = pickle.loads(pickle.dumps(result))
        assert restored.shared_index_digests == result.shared_index_digests
        assert restored.null_statistics == result.null_statistics


class TestPanelLayer2Orchestrator:
    """Panel dependencies `2: [1]` (B2.13): `run_layer(2)` runs panel Layer 1
    first, and the orchestrator resolves the result's own recommendation."""

    def test_run_layer_2_on_a_panel(self):
        markets = [m.slice_by_index(0, 300) for m in build_known_edge_universe()[:3]]
        orchestrator = ValidationOrchestrator(
            data=markets[0],
            strategy_class=ThresholdContinuationScanner,
            optimizer=None,
            enable_persistent_cache=False,
            random_state=ROOT_SEED,
            universe=MultiMarketOHLC(markets),
            portfolio_config=PortfolioValidationConfig(param_grid=SCANNER_STRATEGY_GRID),
        )
        orchestrator.configure_data_boundaries()
        result = orchestrator.run_layer(2, config=PermutationLayerConfig(n_permutations=9))

        layer_1 = orchestrator.context.memory_cache["layer_1_optimization"]
        assert isinstance(layer_1, PanelOptimizationLayerResult)
        assert isinstance(result, PortfolioPermutationLayerResult)
        assert result.observed_statistic == layer_1.best_objective
        assert orchestrator._resolve_layer_status(result) == result.recommendation


class TestPanelLayer2AlgoToken:
    """C.14 (PEC2): panel per-replicate re-optimization registers its own
    algorithm token, which `generate_config_hash` folds into every
    `config_hash` — a panel cache entry computed before this shipped misses."""

    def test_panel_l2_replicate_search_token_is_registered(self):
        tokens = {token.name: token.version for token in registered_tokens()}
        assert tokens.get("panel_l2_replicate_search") == "v1"


# Panel Layer 2 on `_trend_panel_context()` with 40 replicates, captured on the
# pre-Slice-E build (HEAD 6a248a5, pristine `git archive`): the CPU dispatch
# must reproduce its null to 1e-12, and every device the same p-value.
PINNED_TREND_P_VALUE = 0.926829268292683
# Compared by value, not by hash: a sha256 of float bytes changes with a 1-ulp difference in a
# math-library build (exp/log SIMD dispatch differs across CPUs), which is not a behaviour change.
PINNED_TREND_NULL = np.array(
    [
        -0.025065109983546753,
        -0.04535653512314574,
        0.013413762333777009,
        -0.01594575414554563,
        -0.05014528123736297,
        -0.012601973972842481,
        -0.011016703285255156,
        -0.02832837807974036,
        -0.010144948675597842,
        -0.015286866538767683,
        0.015301214261918028,
        -0.03662875567174429,
        -0.014656522591615383,
        -0.039003563307488956,
        -0.09226491207892995,
        -0.002499230988883313,
        -0.025504708303167704,
        0.027773105169457087,
        -0.06675639510796083,
        -0.025454010168255867,
        -0.06021829853583748,
        -0.03552929224377014,
        -0.09181625576509085,
        0.015315548463542682,
        0.007496014089825752,
        -0.03818631540787192,
        -0.05931897990866497,
        -0.0059042630603378535,
        -0.00946506284702546,
        -0.032077847622262914,
        -0.015872957964400643,
        -0.03293320213571374,
        -0.01134029301705941,
        -0.012526419372142281,
        -0.017101262699644817,
        0.005527585980427218,
        0.004098867326746291,
        -0.016975952117636247,
        0.02294762096234046,
        0.020081482732877493,
    ]
)
PINNED_TREND_NULL_ATOL = 1e-12
PINNED_TREND_REPLICATES = 40

requires_gpu = pytest.mark.skipif(not gpu_device_available(), reason="no usable CUDA device on this host")


class _ScoreRecorder:
    """Wraps `score_replicate_batch`: records each kernel pass's device, batch size
    and the grid it scored."""

    def __init__(self, score):
        self.score = score
        self.devices = []
        self.batch_sizes = []
        self.grids = []

    def __call__(self, grid, evaluators, positions, xp):
        self.devices.append(xp)
        self.batch_sizes.append(len(evaluators))
        self.grids.append(grid)
        return self.score(grid, evaluators, positions, xp)


def _assert_null_matches_pin(result: PortfolioPermutationLayerResult) -> None:
    null = np.array(result.null_statistics, dtype=np.float64)
    np.testing.assert_array_equal(np.isnan(null), np.isnan(PINNED_TREND_NULL))
    np.testing.assert_allclose(null, PINNED_TREND_NULL, rtol=0, atol=PINNED_TREND_NULL_ATOL, equal_nan=True)


def _record_scoring(monkeypatch) -> _ScoreRecorder:
    recorder = _ScoreRecorder(permutation_layer.score_replicate_batch)
    monkeypatch.setattr(permutation_layer, "score_replicate_batch", recorder)
    return recorder


class TestPanelLayer2Dispatch:
    """E.9 (GP1): the replicate loop picks the device through the kernel's probe;
    numpy scores one replicate per pass, a device scores VRAM-sized chunks."""

    def test_no_device_scores_one_replicate_per_pass_on_numpy(self, monkeypatch):
        monkeypatch.setattr(panel_kernel, "gpu_device_available", lambda: False)
        recorder = _record_scoring(monkeypatch)
        context = _trend_panel_context()
        _run_layer_1(context)
        result = _run_layer_2(context, n_permutations=6)
        assert recorder.devices == [np] * 6
        assert recorder.batch_sizes == [1] * 6
        assert result.n_permutations_attempted == 6

    def test_cpu_dispatch_reproduces_the_pre_slice_e_null_bit_for_bit(self, monkeypatch):
        monkeypatch.setattr(panel_kernel, "gpu_device_available", lambda: False)
        context = _trend_panel_context()
        _run_layer_1(context)
        result = _run_layer_2(context, n_permutations=PINNED_TREND_REPLICATES)
        _assert_null_matches_pin(result)
        assert result.p_value == PINNED_TREND_P_VALUE

    @requires_gpu
    def test_device_scores_replicate_chunks_on_cupy(self, monkeypatch):
        recorder = _record_scoring(monkeypatch)
        context = _trend_panel_context()
        _run_layer_1(context)
        _run_layer_2(context, n_permutations=6)
        assert recorder.devices and all(device is cp for device in recorder.devices)
        assert sum(recorder.batch_sizes) == 6 and max(recorder.batch_sizes) > 1


class TestGPUParity:
    """E.10/E.11 (GP2): the permanent CPU/GPU parity regression at the layer.
    Same host-side replicates, per replicate `|max_gpu - max_cpu| <= 1e-12 *
    max(1, |x|)`, identical validity and identical reported p-values."""

    @requires_gpu
    def test_gpu_run_matches_the_cpu_run(self, monkeypatch):
        cpu_context = _trend_panel_context()
        _run_layer_1(cpu_context)
        monkeypatch.setattr(panel_kernel, "gpu_device_available", lambda: False)
        cpu = _run_layer_2(cpu_context, n_permutations=PINNED_TREND_REPLICATES)
        monkeypatch.undo()

        gpu_context = _trend_panel_context()
        _run_layer_1(gpu_context)
        gpu = _run_layer_2(gpu_context, n_permutations=PINNED_TREND_REPLICATES)

        cpu_null = np.array(cpu.null_statistics)
        gpu_null = np.array(gpu.null_statistics)
        assert np.array_equal(np.isfinite(cpu_null), np.isfinite(gpu_null))
        finite = np.isfinite(cpu_null)
        bound = panel_kernel.PARITY_RELATIVE_TOLERANCE * np.maximum(1.0, np.abs(cpu_null[finite]))
        assert np.all(np.abs(gpu_null[finite] - cpu_null[finite]) <= bound)
        assert gpu.p_value == cpu.p_value == PINNED_TREND_P_VALUE
        assert gpu.n_valid == cpu.n_valid
        assert gpu.shared_index_digests == cpu.shared_index_digests

    def test_device_replicates_within_tolerance_of_the_observed_are_rescored_on_cpu(self):
        """A device max within GP2's tolerance of the observed statistic could flip
        `null >= observed`; such a replicate is re-scored on the CPU, so the
        exceedance decision is the CPU-only host's. Replicates far from the
        observed statistic keep their device evaluation."""
        context = _trend_panel_context()
        layer_1 = _run_layer_1(context)
        evaluators, positions, cpu = [], [], []
        for replicate_idx in range(2):
            batch = MonteCarloEngine(use_gpu=False).generate_portfolio_permutation_batch(
                context.get_insample_universe(),
                n_permutations=1,
                scheme=PermutationScheme.TIME_ALIGNED_JOINT,
                seed=derive_panel_l2_seed(ROOT_SEED, replicate_idx),
            )
            evaluator = PanelGridEvaluator(
                strategy_class=context.strategy_class,
                markets=PermutationLayer._in_observed_space(batch.replicates[0], context.get_insample_universe()),
                backtester=Backtester(commission_type="percentage"),
            )
            evaluators.append(evaluator)
            positions.append(evaluator.resolve_grid_positions(layer_1.grid))
            cpu.append(evaluator.evaluate(layer_1.grid))

        observed = float(cpu[0].objective_values[cpu[0].best_index()])
        device_like = [
            dataclasses.replace(evaluation, objective_values=evaluation.objective_values * (1 + 4e-16))
            for evaluation in cpu
        ]
        assert device_like[0].objective_values[device_like[0].best_index()] != observed

        rescored = PermutationLayer._cpu_rescored_near_observed(
            layer_1.grid, evaluators, positions, device_like, observed
        )
        assert np.array_equal(rescored[0].objective_values, cpu[0].objective_values)
        assert rescored[1] is device_like[1]


def _run_layer_2_sequential(context: LayerExecutionContext, n_permutations: int, stop_h: Optional[int]):
    return PermutationLayer()._execute_layer(
        context, PermutationLayerConfig(n_permutations=n_permutations, sequential_stop_h=stop_h)
    )


def _cpu_only(monkeypatch) -> None:
    monkeypatch.setattr(panel_kernel, "gpu_device_available", lambda: False)


class TestPanelLayer2SequentialStopping:
    """E.16/E.17 (GP4): opt-in Besag-Clifford stopping in the panel Layer 2 loop.
    Replicates run in seed order, every attempted replicate re-searches the FULL
    Layer 1 grid, attrition is counted on attempted replicates."""

    N_PERMUTATIONS = 40
    STOP_H = 2

    def test_every_attempted_replicate_scores_the_full_layer_1_grid(self, monkeypatch):
        _cpu_only(monkeypatch)
        recorder = _record_scoring(monkeypatch)
        context = _trend_panel_context()
        layer_1 = _run_layer_1(context)
        result = _run_layer_2_sequential(context, self.N_PERMUTATIONS, self.STOP_H)

        assert result.sequential_stop_reached is True
        assert result.n_permutations_attempted < self.N_PERMUTATIONS
        assert sum(recorder.batch_sizes) == result.n_permutations_attempted
        assert all(grid is layer_1.grid for grid in recorder.grids)
        assert result.grid_size == len(layer_1.grid.combos)

    def test_stopped_run_is_the_seed_order_prefix_of_the_fixed_run(self, monkeypatch):
        _cpu_only(monkeypatch)
        context = _trend_panel_context()
        layer_1 = _run_layer_1(context)
        fixed = _run_layer_2(context, self.N_PERMUTATIONS)
        sequential = _run_layer_2_sequential(context, self.N_PERMUTATIONS, self.STOP_H)

        n_attempted = sequential.n_permutations_attempted
        assert sequential.null_statistics == fixed.null_statistics[:n_attempted]
        assert sequential.shared_index_digests == fixed.shared_index_digests[:n_attempted]
        assert sequential.selected_indices == fixed.selected_indices[:n_attempted]
        expected = besag_clifford_p_value(
            float(layer_1.best_objective),
            np.asarray(fixed.null_statistics),
            Alternative.GREATER,
            stop_h=self.STOP_H,
            n_planned=self.N_PERMUTATIONS,
        )
        assert sequential.p_value == expected.p_value == self.STOP_H / sequential.n_valid
        assert sequential.sequential_stop_h == self.STOP_H
        assert sequential.n_permutations_planned == self.N_PERMUTATIONS

    def test_the_stop_point_does_not_depend_on_the_planned_count(self, monkeypatch):
        _cpu_only(monkeypatch)
        context = _trend_panel_context()
        _run_layer_1(context)
        short = _run_layer_2_sequential(context, self.N_PERMUTATIONS, self.STOP_H)
        long = _run_layer_2_sequential(context, 10 * self.N_PERMUTATIONS, self.STOP_H)
        assert long.null_statistics == short.null_statistics
        assert long.p_value == short.p_value
        assert long.n_permutations_attempted == short.n_permutations_attempted

    def test_a_rule_that_never_stops_reports_the_fixed_r_p_value(self, monkeypatch):
        _cpu_only(monkeypatch)
        context = _trend_panel_context()
        _run_layer_1(context)
        fixed = _run_layer_2(context, self.N_PERMUTATIONS)
        sequential = _run_layer_2_sequential(context, self.N_PERMUTATIONS, stop_h=self.N_PERMUTATIONS + 1)
        assert sequential.sequential_stop_reached is False
        assert sequential.n_permutations_attempted == self.N_PERMUTATIONS
        assert sequential.p_value == fixed.p_value
        assert sequential.null_statistics == fixed.null_statistics

    def test_attrition_is_counted_on_attempted_replicates(self, monkeypatch):
        _cpu_only(monkeypatch)
        # Measured: stops at replicate 7 of 40 with one gate-invalidated replicate.
        context = _lead_asset_context([16, 20], market_seed=2)
        _run_layer_1(context)
        result = _run_layer_2_sequential(context, self.N_PERMUTATIONS, stop_h=3)

        null = np.asarray(result.null_statistics)
        assert result.sequential_stop_reached is True
        assert len(null) == result.n_permutations_attempted < self.N_PERMUTATIONS
        assert result.n_invalid == int(np.sum(np.isnan(null))) > 0
        assert result.n_valid + result.n_invalid == result.n_permutations_attempted
        assert result.invalid_fraction == result.n_invalid / result.n_permutations_attempted
        assert result.p_value == 3 / result.n_valid

    def test_an_early_stop_on_the_first_replicate_is_not_a_degenerate_null(self, monkeypatch):
        """h=1 with replicate 1 above the observed statistic stops at L=1: the
        prefix holds one finite value (std 0), but the stop itself proves the
        null is not collapsed, so the verdict is FAIL with p = h / L = 1."""
        _cpu_only(monkeypatch)
        context = _trend_panel_context()
        layer_1 = _run_layer_1(context)
        context.memory_cache["layer_1_optimization"] = dataclasses.replace(layer_1, best_objective=-1e9)
        result = _run_layer_2_sequential(context, self.N_PERMUTATIONS, stop_h=1)

        assert result.sequential_stop_reached is True
        assert result.n_permutations_attempted == 1
        assert result.degenerate_null is False
        assert result.recommendation != "NOT_VALIDATABLE"
        assert np.isfinite(result.p_value)
        assert result.p_value == 1.0

    @requires_gpu
    def test_device_chunks_give_the_cpu_stopped_result(self, monkeypatch):
        """A device chunk scores replicates past the stop point; they are
        discarded, so the stopped result is the CPU run's."""
        cpu_context = _trend_panel_context()
        _run_layer_1(cpu_context)
        _cpu_only(monkeypatch)
        cpu = _run_layer_2_sequential(cpu_context, self.N_PERMUTATIONS, self.STOP_H)
        monkeypatch.undo()

        gpu_context = _trend_panel_context()
        _run_layer_1(gpu_context)
        gpu = _run_layer_2_sequential(gpu_context, self.N_PERMUTATIONS, self.STOP_H)
        assert gpu.n_permutations_attempted == cpu.n_permutations_attempted
        assert gpu.p_value == cpu.p_value
        assert gpu.shared_index_digests == cpu.shared_index_digests

    @pytest.mark.parametrize("stop_h", [0, -1])
    def test_stop_h_below_one_is_refused(self, stop_h):
        context = _trend_panel_context()
        _run_layer_1(context)
        with pytest.raises(ValueError, match="sequential_stop_h"):
            _run_layer_2_sequential(context, self.N_PERMUTATIONS, stop_h)

    def test_single_asset_layer_2_refuses_sequential_stopping(self):
        market = _market("SYM0", n_bars=120, seed=100)
        context = LayerExecutionContext(
            data=market, strategy_class=_TrendStrategy, optimizer=None, memory_cache={}, random_state=ROOT_SEED
        )
        with pytest.raises(ValueError, match="panel"):
            PermutationLayer()._execute_layer(context, PermutationLayerConfig(n_permutations=10, sequential_stop_h=2))


class TestFixedReplicateDefaultIsUnchanged:
    """E.18: `sequential_stop_h=None` (the default) is today's fixed-R loop."""

    def test_sequential_stopping_is_off_by_default(self):
        assert PermutationLayerConfig().sequential_stop_h is None

    def test_default_run_is_the_pinned_fixed_r_computation(self, monkeypatch):
        _cpu_only(monkeypatch)
        context = _trend_panel_context()
        layer_1 = _run_layer_1(context)
        result = _run_layer_2(context, n_permutations=PINNED_TREND_REPLICATES)

        assert result.sequential_stop_h is None
        assert result.sequential_stop_reached is False
        assert result.n_permutations_planned == result.n_permutations_attempted == PINNED_TREND_REPLICATES
        _assert_null_matches_pin(result)
        fixed = resampling_p_value(
            float(layer_1.best_objective),
            np.asarray(result.null_statistics),
            Alternative.GREATER,
            n_attempted=PINNED_TREND_REPLICATES,
        )
        assert result.p_value == fixed.p_value == PINNED_TREND_P_VALUE
