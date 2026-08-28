"""Regression test: Layer 3 handles a degenerate strategy gracefully.

When a strategy generates zero tradeable signals for EVERY parameter combination,
the per-window optimizer (walk_forward_layer.py) leaves ``best_signals = None``.
Feeding that None into the training backtester crashed opaquely deep in
``_matrix_backtest_core`` with ``'NoneType' object has no attribute 'index'``.

Layer 3 must instead treat such a window as not-validatable — mirroring the
existing min-trades graceful path — and ultimately report NOT_VALIDATABLE without
raising. This is the same contract exercised by TestMinTradesNotValidatable, but
for the harder "no signals at all" case (the real-world cvx_rsi_range symptom).
"""

import warnings
from typing import Union

import numpy as np
import pandas as pd

from src.core.signal_conversion import SignalCode
from src.core.strategies import Strategy
from src.core.validation.results.walk_forward_results import L3_PANEL_STATUS
from src.preprocessing import OHLCData


class _NeverTradesStrategy(Strategy):
    """Degenerate: emits NO_ACTION on every bar -> zero trades for any parameters."""

    ALLOW_LONG = True
    ALLOW_SHORT = False

    def _validate_parameters(self) -> None:
        self.parameters.setdefault("window", 10)

    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        ohlc_data = self._ensure_ohlc_data(data)
        close = ohlc_data["Close"]
        return pd.Series(SignalCode.NO_ACTION, index=close.index, dtype=int)

    def generate_holding_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        ohlc_data = self._ensure_ohlc_data(data)
        close = ohlc_data["Close"]
        positions = pd.DataFrame(index=close.index)
        positions["position"] = 0
        return positions


def _synthetic_prices(n: int = 800, seed: int = 11) -> pd.DataFrame:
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


def _build_orchestrator():
    from src.core.backtest import Backtester
    from src.core.optimization import StrategyOptimizer
    from src.core.validation.orchestrator import ValidationOrchestrator
    from src.preprocessing import MetricType, create_ohlc_data

    ohlc = create_ohlc_data(dataframe=_synthetic_prices(), symbol="TEST", timeframe="1d", log_space=True)
    backtester = Backtester(initial_capital=10000.0, slippage=0.0, commission=0.0, commission_type="percentage")
    optimizer = StrategyOptimizer(
        strategy_class=_NeverTradesStrategy,
        param_grid={"window": [5, 10, 20]},
        backtester=backtester,
        objective_metric=MetricType.SHARPE_RATIO,
        random_state=42,
    )
    orchestrator = ValidationOrchestrator(
        data=ohlc,
        strategy_class=_NeverTradesStrategy,
        optimizer=optimizer,
        enable_persistent_cache=False,
        random_state=42,
    )
    orchestrator.configure_data_boundaries(insample_ratio=0.50)
    return orchestrator


def test_layer3_degenerate_strategy_not_validatable_no_raise():
    """A never-trades strategy must yield NOT_VALIDATABLE, not a NoneType crash."""
    from src.core.validation.base.config_classes import WalkForwardLayerConfig, WindowType

    orchestrator = _build_orchestrator()
    config = WalkForwardLayerConfig(
        train_size=150,
        step_size=80,
        window_type=WindowType.INCREMENTAL,
        min_oos_size=60,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = orchestrator.run_layer(3, config=config)  # must NOT raise

    assert result.summary_stats.valid_periods == 0
    # P4b: Layer 3 carries no verdict at all (`DG7`), so it cannot report
    # NOT_VALIDATABLE either. The degenerate case shows up in the panel, which
    # counts zero windows rather than inventing a status for them.
    assert result.recommendation == L3_PANEL_STATUS
    assert result.consistency_panel.n_windows == 0
    # Every period must be marked not validatable, none crashed.
    assert len(result.oos_results) > 0
    assert all(not p.validatable for p in result.oos_results)


def test_layer4_after_degenerate_layer3_no_raise():
    """Layer 4 (WF permutation) over a fully-degenerate Layer 3 must not raise either."""
    from src.core.validation.base.config_classes import WalkForwardLayerConfig, WindowType

    orchestrator = _build_orchestrator()
    layer3_config = WalkForwardLayerConfig(
        train_size=150,
        step_size=80,
        window_type=WindowType.INCREMENTAL,
        min_oos_size=60,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        orchestrator.run_layer(3, config=layer3_config)
        result = orchestrator.run_layer(4)

    from src.core.validation.results.wf_permutation_results import PooledRefusalReason, PooledVerdict

    assert result.aggregate_analysis is None
    assert result.pooled_verdict.verdict is PooledVerdict.NOT_VALIDATABLE
    assert result.pooled_verdict.refusal_reason is PooledRefusalReason.NO_TESTABLE_WINDOWS
