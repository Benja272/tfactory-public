"""Batched Panel L1 grid evaluator (design §1-2, Slice B1).

Ground truth: `specs/portfolio-validation-pipeline/spec.md` ("Batched panel
grid combination matches the reference aggregator"),
`specs/parameter-scope-declaration/spec.md` ("Per-asset scope rejection
applies to the batched grid path"), design.md §1-2.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.optimization import compute_portfolio_min_trades
from src.core.panel_grid_evaluator import (
    PanelGridEvaluation,
    PanelGridEvaluator,
    PanelParameterGrid,
    _host_panel,
)
from src.core.portfolio_objective import PanelObjective
from src.core.strategies import (
    BreakoutStrategy,
    MeanReversionStrategy,
    MovingAverageCrossStrategy,
    ParameterCombinationError,
    Strategy,
)
from src.preprocessing import create_ohlc_data
from strategies.cvx_rsi_range.strategy.rsi_range_strategy import RSIRangeStrategy
from strategies.simple_ma_crossover import SimpleMAStrategy


def _market(symbol, closes):
    dates = pd.date_range("2024-01-01", periods=len(closes), freq="D")
    df = pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes}, index=dates)
    return create_ohlc_data(df, symbol, "1d", log_space=False)


def _synthetic_universe(n_assets=3, n_bars=90, seed=0):
    rng = np.random.default_rng(seed)
    markets = []
    for i in range(n_assets):
        closes = 100.0 * np.cumprod(1 + rng.normal(0, 0.012, n_bars))
        markets.append(_market(f"SYM{i}", list(closes)))
    return markets


class _TestableSimpleMA(SimpleMAStrategy):
    """SimpleMAStrategy has no generate_holding_signals implementation, so
    the ABC forbids instantiating it directly (pre-existing, out of this
    slice's scope — see Slice A's identical workaround)."""

    def generate_holding_signals(self, data):
        raw = self.generate_signals(data)
        if isinstance(raw, pd.DataFrame):
            raw = raw.iloc[:, 0]
        return raw.to_frame("holding_signals")


class _NeverTradesStrategy(Strategy):
    """Test-only: always flat, regardless of parameters — a legitimate
    zero-trade combo (Contradiction C1), never a crash."""

    ALLOW_LONG = True
    SIGNALS_ARE_EVENTS = False

    def _validate_parameters(self) -> None:
        pass

    def generate_signals(self, data):
        return self.generate_holding_signals(data).iloc[:, 0]

    def generate_holding_signals(self, data):
        ohlc = self._ensure_ohlc_data(data)
        return pd.DataFrame({"position": np.zeros(len(ohlc), dtype=int)}, index=ohlc.index)


class _CrashesOnSymbolStrategy(Strategy):
    """Test-only: crashes generate_signals for ONE named asset — used to pin
    that a per-asset crash inside resolve_positions_batch propagates through
    PanelGridEvaluator (Contradiction C1's crash side, PEC1)."""

    ALLOW_LONG = True
    SIGNALS_ARE_EVENTS = True

    def _validate_parameters(self) -> None:
        if "trigger_symbol" not in self.parameters:
            raise ValueError("Missing required parameter: trigger_symbol")

    def generate_signals(self, data):
        ohlc = self._ensure_ohlc_data(data)
        if ohlc.symbol == self.parameters["trigger_symbol"]:
            raise RuntimeError(f"simulated crash for {ohlc.symbol}")
        return pd.Series(0, index=ohlc.index, dtype=int)

    def generate_holding_signals(self, data):
        ohlc = self._ensure_ohlc_data(data)
        return pd.DataFrame({"position": np.zeros(len(ohlc), dtype=int)}, index=ohlc.index)


BUILTIN_STRATEGIES_AND_GRIDS = [
    (MovingAverageCrossStrategy, {"fast_window": [3, 5], "slow_window": [10, 20]}),
    (BreakoutStrategy, {"lookback_window": [10, 20], "breakout_threshold": [0.5, 1.0]}),
    (MeanReversionStrategy, {"lookback_window": [10, 20], "entry_threshold": [1.5], "exit_threshold": [0.5]}),
    (
        RSIRangeStrategy,
        {
            "rsi_period": [10, 14],
            "openness": [0, 5],
            "frequency_lookback": [20],
            "min_frequency": [1],
        },
    ),
    (_TestableSimpleMA, {"fast_period": [3, 5], "slow_period": [10, 20], "min_holding_period": [1]}),
]


class TestExactEqualityWithPanelObjective:
    """B1.7/B1.8: for EVERY θ in the grid and every one of the 5 built-in
    strategies, the batched evaluator's objective value AND trade count are
    bit-identical (==, not np.isclose) to PanelObjective.evaluate(θ) called
    once per θ — design §2's exact-equality anchor.
    """

    @pytest.mark.parametrize("strategy_class,param_grid", BUILTIN_STRATEGIES_AND_GRIDS)
    def test_objective_and_trade_counts_match_panel_objective_per_theta(self, strategy_class, param_grid):
        markets = _synthetic_universe(n_assets=3, n_bars=90, seed=abs(hash(strategy_class.__name__)) % 1000)
        grid = PanelParameterGrid.from_param_grid(strategy_class, param_grid)
        threshold = compute_portfolio_min_trades(markets)

        evaluator = PanelGridEvaluator(strategy_class=strategy_class, markets=markets, backtester=Backtester())
        evaluation = evaluator.evaluate(grid)

        assert isinstance(evaluation, PanelGridEvaluation)
        assert evaluation.objective_values.shape == (len(grid.combos),)
        assert evaluation.min_trades_threshold == max(2, threshold)

        for i, combo in enumerate(grid.combos):
            oracle = PanelObjective(
                strategy_class=strategy_class,
                markets=markets,
                backtester=Backtester(),
                min_trades_for_metric=threshold,
            ).evaluate(combo)

            assert evaluation.objective_values[i] == oracle.portfolio_total_return
            assert int(evaluation.trade_counts[i]) == oracle.total_n_trades


class TestBarReturnsMatrixSumsToObjective:
    """B2 (design §3): `PanelGridEvaluation.bar_returns` is the (T, P) matrix
    `objective_values` sums over columns of — panel Layer 1's DSR/N_eff/MBL
    diagnostics need the per-bar series itself, not only its already-tested
    sum."""

    def test_bar_returns_shape_and_column_sums(self):
        markets = _synthetic_universe(n_assets=3, n_bars=90, seed=7)
        grid = PanelParameterGrid.from_param_grid(
            MovingAverageCrossStrategy, {"fast_window": [5, 10], "slow_window": [20]}
        )
        evaluator = PanelGridEvaluator(
            strategy_class=MovingAverageCrossStrategy, markets=markets, backtester=Backtester()
        )
        evaluation = evaluator.evaluate(grid)

        assert evaluation.bar_returns.shape == (89, len(grid.combos))  # 90 bars -> 89 log returns
        admissible = np.isfinite(evaluation.objective_values)
        np.testing.assert_allclose(
            evaluation.bar_returns[:, admissible].sum(axis=0), evaluation.objective_values[admissible]
        )


class TestCrashPropagatesThroughEvaluator:
    """B1.9: a combo that crashes inside resolve_positions_batch for one
    asset propagates ParameterCombinationError through PanelGridEvaluator —
    distinct from a legitimate zero-trade combo (B1.13)."""

    def test_per_asset_crash_propagates(self):
        markets = [_market("AAA", [100.0, 101.0, 102.0, 103.0, 104.0]), _market("BBB", [50.0, 49.0, 51.0, 52.0, 53.0])]
        grid = PanelParameterGrid.from_param_grid(_CrashesOnSymbolStrategy, {"trigger_symbol": ["BBB"]})
        evaluator = PanelGridEvaluator(
            strategy_class=_CrashesOnSymbolStrategy, markets=markets, backtester=Backtester()
        )

        with pytest.raises(ParameterCombinationError):
            evaluator.evaluate(grid)


class TestZeroTradeComboIsGatedNeverRaised:
    """B1.13 (Contradiction C1, negative case complementing B1.9): gating a
    combo to -inf for having zero trades never raises — only reduces the
    column's objective and increments n_gated_out."""

    def test_never_trading_combo_is_gated_not_raised(self):
        markets = _synthetic_universe(n_assets=2, n_bars=40, seed=1)
        grid = PanelParameterGrid.from_param_grid(_NeverTradesStrategy, {"dummy": [1, 2]})
        evaluator = PanelGridEvaluator(strategy_class=_NeverTradesStrategy, markets=markets, backtester=Backtester())

        evaluation = evaluator.evaluate(grid)

        assert evaluation.n_gated_out == len(grid.combos)
        assert evaluation.n_admissible == 0
        assert np.all(evaluation.trade_counts == 0)
        assert np.all(np.isneginf(evaluation.objective_values))


class TestPerAssetScopeRejectedAtConstruction:
    """B1.10 (PS1): a grid containing a per-asset-scoped parameter override
    is rejected at PanelParameterGrid.from_param_grid construction, before
    any compute."""

    def test_nested_override_rejected_before_compute(self):
        with pytest.raises(ParameterCombinationError) as exc_info:
            PanelParameterGrid.from_param_grid(
                MovingAverageCrossStrategy,
                {"fast_window": [{"AAA": 3, "BBB": 5}], "slow_window": [20]},
            )

        invalid = exc_info.value.params["invalid_combos"]
        assert len(invalid) == 1
        assert "flat, global parameters" in invalid[0]["error"]


class TestGridIterationOrderPinned:
    """B1.12: grid iteration order is itertools.product over the param
    dict's insertion order (matches optimization.py:248-252) — pinned with a
    fixture whose insertion order differs from sorted order."""

    def test_insertion_order_not_sorted_order(self):
        grid = PanelParameterGrid.from_param_grid(
            MovingAverageCrossStrategy,
            {"slow_window": [30, 20], "fast_window": [5, 3]},
        )

        assert grid.combos == [
            {"slow_window": 30, "fast_window": 5},
            {"slow_window": 30, "fast_window": 3},
            {"slow_window": 20, "fast_window": 5},
            {"slow_window": 20, "fast_window": 3},
        ]


class TestPositionValidationPrecedesCast:
    """JD-07: the {-1, 0, 1} check runs on the original values, before the int8 cast."""

    def test_nan_position_raises_value_error_without_a_cast_warning(self):
        markets = _synthetic_universe(n_assets=1, n_bars=30)
        evaluator = PanelGridEvaluator(
            strategy_class=MovingAverageCrossStrategy, markets=markets, backtester=Backtester()
        )
        positions = pd.DataFrame(np.zeros((30, 1)), index=markets[0].data.index)
        positions.iloc[5, 0] = np.nan

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="outside"):
                _host_panel(evaluator, 1, [positions])


class TestPerAssetTradeCountsRetained:
    """Panel visibility: the per-asset trade counts the evaluator already computes are
    retained as an (N, P) matrix whose column sums ARE `trade_counts`, bit-identical."""

    def test_per_asset_counts_sum_to_pooled_trade_counts(self):
        markets = _synthetic_universe(n_assets=3, n_bars=90, seed=11)
        grid = PanelParameterGrid.from_param_grid(
            MovingAverageCrossStrategy, {"fast_window": [3, 5], "slow_window": [10, 20]}
        )
        evaluator = PanelGridEvaluator(
            strategy_class=MovingAverageCrossStrategy, markets=markets, backtester=Backtester()
        )
        evaluation = evaluator.evaluate(grid)

        assert evaluation.per_asset_trade_counts.shape == (3, len(grid.combos))
        assert evaluation.per_asset_trade_counts.dtype == np.int64
        np.testing.assert_array_equal(evaluation.per_asset_trade_counts.sum(axis=0), evaluation.trade_counts)
        assert evaluation.trade_counts.sum() > 0
