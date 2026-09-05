"""SE2 non-regression guard (design §1 lock 3).

Scoping decision (tasks.md 2.27): a full 5-LAYER orchestrator run does not
exist until Slice 3 (panel dispatch is `LayerExecutionContext.universe`,
threaded by `orchestrator.py` -- out of this slice's ownership manifest).
Scoped instead to the two layers Slice 2 actually touches: the matrix
backtest engine (`Backtester.run_backtest`) and the vectorized optimizer
(`StrategyOptimizer.optimize`). Both are compared FIELD-BY-FIELD against
values captured from this build. `_matrix_backtest_core` and the existing
`StrategyOptimizer` vectorized batch loop are UNTOUCHED by this slice --
only new, additive methods/functions (`run_portfolio_backtest`,
`compute_portfolio_min_trades`, `PanelObjective`, `PortfolioReturnSeriesProducer`)
were added alongside them -- so these captured values are valid as the
pre-change baseline too.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.optimization import StrategyOptimizer
from src.core.strategies import MovingAverageCrossStrategy
from src.preprocessing import MetricType, create_ohlc_data


def _build_fixed_seed_asset(n_bars: int = 250, seed: int = 42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_bars, freq="D")
    returns = rng.normal(0.0003, 0.012, n_bars)
    closes = 100.0 * np.cumprod(1 + returns)
    opens = closes * np.exp(rng.normal(0, 0.001, n_bars))
    highs = np.maximum(opens, closes) * np.exp(rng.exponential(0.002, n_bars))
    lows = np.minimum(opens, closes) * np.exp(-rng.exponential(0.002, n_bars))
    df = pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes}, index=dates)
    return create_ohlc_data(df, "REGRESSION_ASSET", "1d", log_space=False)


class TestSingleAssetBacktestRegression:
    def test_run_backtest_field_by_field(self):
        asset = _build_fixed_seed_asset()
        strategy = MovingAverageCrossStrategy({"fast_window": 5, "slow_window": 20})
        positions = strategy.resolve_positions(asset, allow_long=True, allow_short=False)
        log_returns = asset.compute_log_returns()

        backtester = Backtester(slippage=0.001, commission=0.001, commission_type="percentage")
        [result] = backtester.run_backtest(
            positions.to_frame(name="REGRESSION_ASSET"),
            log_returns,
            signals_are_events=False,
            allow_long=True,
            allow_short=False,
        )

        assert result.total_return == pytest.approx(-0.19182299471517128, abs=1e-10)
        assert result.total_commission_costs == pytest.approx(0.028, abs=1e-10)
        assert result.total_slippage_costs == pytest.approx(0.014, abs=1e-10)


class TestSingleAssetOptimizationRegression:
    def test_optimize_field_by_field(self):
        asset = _build_fixed_seed_asset()
        backtester = Backtester(slippage=0.001, commission=0.001, commission_type="percentage")
        optimizer = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid={"fast_window": [5, 10], "slow_window": [20, 30]},
            backtester=backtester,
            objective_metric=MetricType.SHARPE_RATIO,
        )
        result = optimizer.optimize(asset, metrics_to_calculate=[MetricType.SHARPE_RATIO])

        assert result.optimization_success is True
        assert result.n_evaluations == 4
        assert result.best_params == {"fast_window": 10, "slow_window": 20}
        assert result.best_metric_value == pytest.approx(-0.8499438361538431, abs=1e-9)
