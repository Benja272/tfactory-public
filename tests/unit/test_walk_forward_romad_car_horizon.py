"""
WS.F7c fix (a) — Layer 3 must supply the real OOS window horizon to
``calculate_performance_metrics`` when ``config.metric == MetricType.ROMAD_CAR``.

Without a horizon, ``calculate_romad_car_from_returns`` cannot annualize CAGR,
the rrr becomes NaN, and ``metrics.py`` maps that NaN rrr to ``-inf`` for
EVERY OOS period. ``ROMAD_CAR`` is a legal ``WalkForwardLayerConfig.metric``
(no guard rejects it), so this silently poisons every valid period's
``oos_performance``.
"""

import numpy as np
import pandas as pd

from src.core.strategies import MovingAverageCrossStrategy


def _synthetic_prices(n: int = 800, seed: int = 11) -> pd.DataFrame:
    """Trend + sine + noise — guarantees MA crossovers in any subwindow."""
    np.random.seed(seed)
    t = np.arange(n)
    prices = 100 + 0.05 * t + 8 * np.sin(t / 12.0) + np.random.normal(0, 0.5, n)
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.005,
            "Low": prices * 0.995,
            "Close": prices,
            "Volume": np.random.randint(1000, 10000, n),
        },
        index=pd.date_range("2020-01-01", periods=n, freq="D"),
    )


class TestWalkForwardRomadCarHorizon:
    """Layer 3 with metric=ROMAD_CAR must produce finite oos_performance."""

    def _build_orchestrator(self):
        from src.core.backtest import Backtester
        from src.core.optimization import StrategyOptimizer
        from src.core.validation.orchestrator import ValidationOrchestrator
        from src.preprocessing import MetricType, create_ohlc_data

        df = _synthetic_prices(n=800, seed=11)
        ohlc = create_ohlc_data(dataframe=df, symbol="TEST", timeframe="1d", log_space=True)

        backtester = Backtester(initial_capital=10000.0, slippage=0.0, commission=0.0, commission_type="percentage")
        param_grid = {"fast_window": [5, 10], "slow_window": [20, 30]}
        optimizer = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid,
            backtester=backtester,
            objective_metric=MetricType.SHARPE_RATIO,
            random_state=42,
        )
        orchestrator = ValidationOrchestrator(
            data=ohlc,
            strategy_class=MovingAverageCrossStrategy,
            optimizer=optimizer,
            enable_persistent_cache=False,
            random_state=42,
        )
        orchestrator.configure_data_boundaries(insample_ratio=0.50)
        return orchestrator

    def test_layer3_romad_car_produces_finite_oos_performance(self):
        from src.core.validation.base.config_classes import WalkForwardLayerConfig, WindowType
        from src.preprocessing import MetricType

        orchestrator = self._build_orchestrator()
        config = WalkForwardLayerConfig(
            train_size=150,
            step_size=80,
            window_type=WindowType.INCREMENTAL,
            metric=MetricType.ROMAD_CAR,
            # >= 2 trades is required for calculate_romad_car_from_returns to report
            # anything other than the documented -inf "cannot be computed" sentinel
            # (see its docstring). Periods with fewer trades are legitimately marked
            # not-validatable by the min-trades filter; this test only asserts
            # finiteness on periods the layer itself considers validatable.
            min_trades_per_oos_period=2,
        )
        result = orchestrator.run_layer(3, config=config)

        valid_results = [r for r in result.oos_results if r.validatable is True]
        assert len(valid_results) > 0, "Expected at least one validatable OOS period to assert finiteness on"
        for r in valid_results:
            assert np.isfinite(r.oos_performance), (
                f"oos_performance={r.oos_performance} is not finite for a valid ROMAD_CAR period — "
                "Layer 3 is not passing the OOS window horizon to calculate_performance_metrics"
            )
