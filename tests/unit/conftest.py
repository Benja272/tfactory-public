"""Shared Layer 3 / Layer 4 fixtures for the P4b unit tests.

The fixtures run the REAL `WalkForwardLayer`, so the caches Layer 4 consumes
(`_optimization_cache`, `_oos_bar_returns_cache`, `_oos_trade_returns_cache`)
are exactly what production writes. A hand-built stand-in would be free to
drift away from its producer, and every P4b claim is about what the two layers
agree on.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.optimization import StrategyOptimizer
from src.core.return_series import ReturnSeriesKind
from src.core.strategies import MovingAverageCrossStrategy
from src.core.validation.base.config_classes import WalkForwardLayerConfig, WindowType
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.walk_forward_layer import WalkForwardLayer
from src.core.validation.results.wf_permutation_results import (
    COMPOSITE_NULL_DECLARATION,
    NARROW_NULL_SCOPE,
    POOLED_STATISTIC,
    PooledOOSVerdict,
    PooledVerdict,
)
from src.preprocessing import MetricType, create_ohlc_data
from src.simulation.autocorr_detection import AutocorrLadderDecision, AutocorrTier
from src.simulation.calibration.report_types import GranularityResult

P4B_LOOKBACK = 20
"""Slow moving-average window — the strategy's indicator lookback in bars."""

P4B_OOS_WINDOW_BARS = 60
"""`min_oos_size`; every fold in these fixtures is exactly this long, which is
the bottom of the project's real 60-150 bar walk-forward range."""


def make_p4b_ohlc(n: int, seed: int = 0):
    """Deterministic price-space OHLC. No network."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    close = np.cumprod(1 + rng.normal(0.0002, 0.01, n)) * 100.0
    frame = pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.001, n)),
            "High": close * (1 + np.abs(rng.normal(0, 0.002, n))),
            "Low": close * (1 - np.abs(rng.normal(0, 0.002, n))),
            "Close": close,
            "Volume": rng.integers(1000, 10000, n),
        },
        index=dates,
    )
    return create_ohlc_data(frame, symbol="TEST", timeframe="1d", log_space=False)


def run_p4b_layer3(n_data: int = 600, seed: int = 0, random_state: int = 7) -> LayerExecutionContext:
    """Run the real `WalkForwardLayer` and return its populated context."""
    ohlc = make_p4b_ohlc(n_data, seed)
    backtester_is = Backtester(commission_type="percentage")
    backtester_oos = Backtester(commission_type="percentage")
    optimizer = StrategyOptimizer(
        strategy_class=MovingAverageCrossStrategy,
        param_grid={"fast_window": [5], "slow_window": [P4B_LOOKBACK]},
        backtester=backtester_is,
        objective_metric=MetricType.TOTAL_RETURN,
        random_state=42,
    )
    wf_config = WalkForwardLayerConfig(
        train_size=90,
        step_size=P4B_OOS_WINDOW_BARS,
        min_oos_size=P4B_OOS_WINDOW_BARS,
        window_type=WindowType.INCREMENTAL,
        warmup_bars=P4B_LOOKBACK,
        min_trades_per_oos_period=1,
        cache_oos_bar_returns=True,
        enable_bootstrap_test=False,
        enable_cache=False,
    )
    context = LayerExecutionContext(
        data=ohlc,
        strategy_class=MovingAverageCrossStrategy,
        optimizer=optimizer,
        backtester_insample=backtester_is,
        backtester_oos=backtester_oos,
        strategy_name="MovingAverageCrossStrategy",
        enable_logging=False,
        random_state=random_state,
        walk_forward_config=wf_config,
    )
    total_rows = len(ohlc.data)
    oos_start = total_rows // 2
    context.data_boundaries = {
        "total_rows": total_rows,
        "insample_start": 0,
        "insample_end": oos_start,
        "oos_start": oos_start,
        "oos_end": total_rows,
    }
    WalkForwardLayer().execute(context=context, config=wf_config)
    return context


@pytest.fixture(scope="module")
def p4b_context():
    """Three 60-bar folds. Module-scoped: Layer 3 costs ~0.5s."""
    return run_p4b_layer3(n_data=600)


@pytest.fixture(scope="module")
def p4b_context_many_folds():
    """>= 10 folds of 60 OOS bars, for the multi-window pooled assertions."""
    return run_p4b_layer3(n_data=1600, seed=3)


P4B_TEST_ALPHA = 0.05
P4B_TEST_B = 20


def make_ladder_decision(tier: AutocorrTier = AutocorrTier.PROCEED) -> AutocorrLadderDecision:
    """A ladder decision in the shape `AutocorrelationGate.evaluate` returns."""
    return AutocorrLadderDecision(
        tier=tier,
        ljung_box_statistic=3.2,
        ljung_box_p_value=0.7,
        ljung_box_lag=10,
        is_significant=False,
        significance_level=P4B_TEST_ALPHA,
        series_length=60,
        block_length=None,
        n_usable_blocks=None,
        min_usable_blocks_required=2,
        warning=None,
        evidence="test fixture",
    )


def make_pooled_verdict(
    verdict: PooledVerdict = PooledVerdict.PASS,
    p_value=0.0476,
    n_windows_pooled: int = 2,
    n_windows_refused: int = 0,
    refusal_reason=None,
) -> PooledOOSVerdict:
    """A `PooledOOSVerdict` with production-shaped fields, for report tests.

    Shared here rather than duplicated: two report test modules need the same
    object, and a second hand-built copy would be free to drift away from the
    dataclass it is standing in for.
    """
    return PooledOOSVerdict(
        observed_statistic=0.1234,
        p_value=p_value,
        p_min=1.0 / (P4B_TEST_B + 1),
        n_valid_replicates=P4B_TEST_B,
        n_attempted_replicates=P4B_TEST_B,
        alpha=P4B_TEST_ALPHA,
        verdict=verdict,
        series_kind=ReturnSeriesKind.ALL_BARS,
        granularity=GranularityResult(
            window_bars=120,
            b=P4B_TEST_B,
            distinct_count=P4B_TEST_B,
            alpha=P4B_TEST_ALPHA,
            resolves_alpha=True,
            generator_id="layer4_pooled_oos",
            seed=0,
        ),
        autocorr_decisions=tuple(make_ladder_decision() for _ in range(n_windows_pooled)),
        composite_null_declaration=COMPOSITE_NULL_DECLARATION,
        null_scope=NARROW_NULL_SCOPE,
        statistic_name=POOLED_STATISTIC.value,
        n_windows_pooled=n_windows_pooled,
        n_windows_refused=n_windows_refused,
        pooled_bars=120,
        descriptive_sharpe=0.8123,
        descriptive_profit_factor=1.4567,
        refusal_reason=refusal_reason,
    )


@pytest.fixture(scope="module")
def p4b_walk_forward_result():
    """The `WalkForwardResults` the real Layer 3 produced on `p4b_context`."""
    context = run_p4b_layer3(n_data=600)
    return context.get_memory_cache()["layer_3_walk_forward"]
