"""ComparisonReportGenerator builds its reports end to end from synthetic OHLC data."""

from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.core.data_fetcher import DataFetcher
from src.core.strategies import MeanReversionStrategy, MovingAverageCrossStrategy
from src.preprocessing import OHLCData
from src.visualization.generators.comparison_generator import (
    ComparisonReportGenerator,
    StrategyComparisonConfig,
)

N_BARS = 400


@pytest.fixture
def ohlc() -> OHLCData:
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, N_BARS)))
    prices = pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close},
        index=pd.bdate_range("2022-01-03", periods=N_BARS),
    )
    log_data = np.log(prices)
    log_data["Volume"] = 1e6
    return OHLCData(data=log_data, symbol="SYN", timeframe="1d", is_log_space=True)


@pytest.fixture
def strategies():
    return [
        {"name": "MA Fast", "class": MovingAverageCrossStrategy, "parameters": {"fast_window": 5, "slow_window": 20}},
        {"name": "MA Slow", "class": MovingAverageCrossStrategy, "parameters": {"fast_window": 10, "slow_window": 40}},
        {
            "name": "Mean Rev",
            "class": MeanReversionStrategy,
            "parameters": {"lookback_window": 20, "entry_threshold": 1.5, "exit_threshold": 0.5},
        },
    ]


def test_comparison_reports_are_written_with_display_converted_returns(ohlc, strategies, tmp_path):
    config = StrategyComparisonConfig(symbol="SYN", start_date=date(2022, 1, 3), end_date=date(2023, 7, 31))
    with patch.object(DataFetcher, "get_historical", return_value=ohlc):
        result = ComparisonReportGenerator().analyze_strategies(config, strategies, tmp_path)

    assert [r.name for r in result.strategy_results] == ["MA Fast", "MA Slow", "Mean Rev"]
    paths = result.report_paths
    assert paths.dashboard.is_file() and paths.detailed.is_file()
    assert set(paths.individual) == {"MA Fast", "MA Slow", "Mean Rev"}

    dashboard = paths.dashboard.read_text()
    detailed = paths.detailed.read_text()
    for strategy_result in result.strategy_results:
        assert strategy_result.name in dashboard
        assert strategy_result.name in detailed
        assert paths.individual[strategy_result.name].is_file()
        # Displayed return is exp(log_total) - 1, never log_total * 100.
        log_total = strategy_result.backtest_result.total_return
        assert f"{(np.exp(log_total) - 1) * 100:.2f}%" in detailed
        assert f"{log_total * 100:.2f}%" not in detailed
