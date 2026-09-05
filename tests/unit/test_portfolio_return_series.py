"""Single portfolio-level aggregator over the three named return series (RS7, C2).

Ground truth is `specs/return-series-conventions/spec.md` (RS7) and design.md
§4's cross-sectional aggregation formula, never the embedded implementation.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.portfolio_return_series import PortfolioReturnSeries, PortfolioReturnSeriesProducer
from src.core.return_series import ReturnSeriesKind
from src.preprocessing import create_ohlc_data


def _build_asset(symbol, closes):
    dates = pd.date_range("2024-01-01", periods=len(closes), freq="D")
    df = pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes}, index=dates)
    return create_ohlc_data(df, symbol, "1d", log_space=False)


def _backtest_single_asset(symbol, closes, positions, slippage=0.0, commission=0.0):
    """Run one asset through the existing single-asset run_backtest() and
    return its own Backtester (holding the _matrix_cache the producer reads).
    """
    asset = _build_asset(symbol, closes)
    dates = asset.index
    log_returns = asset.compute_log_returns()
    backtester = Backtester(slippage=slippage, commission=commission)
    positions_series = pd.Series(positions, index=dates, dtype=int)
    backtester.run_backtest(
        positions_series.to_frame(name=symbol),
        log_returns,
        signals_are_events=False,
        allow_long=True,
        allow_short=True,
    )
    return backtester


class TestPortfolioEquityCurveIsAllBars:
    """RS7: the portfolio equity curve is declared ALL_BARS, from the single producer."""

    def test_all_bars_kind_and_producer(self):
        bt_a = _backtest_single_asset("AAA", [100.0, 110.0, 121.0], [0, 1, 1])
        bt_b = _backtest_single_asset("BBB", [50.0, 55.0, 60.5], [0, 1, 1])

        series = PortfolioReturnSeriesProducer.from_panel({"AAA": bt_a, "BBB": bt_b}, kind=ReturnSeriesKind.ALL_BARS)

        assert isinstance(series, PortfolioReturnSeries)
        assert series.kind is ReturnSeriesKind.ALL_BARS


class TestEqualWeightBarAggregatesExactly:
    """C2, load-bearing: log returns are NOT additive across assets.

    Equal-weight bar: asset A returns log(1.1) (+10%), asset B returns
    log(0.9) (-10%). The CORRECT simple-space aggregation
    r_p = log(1 + sum(w_i * (exp(r_i) - 1))) gives EXACTLY 0.0 at that bar.
    A weighted-log-SUM implementation of the same bar (0.5*log(1.1) +
    0.5*log(0.9)) does NOT — it must never be what this producer emits.
    """

    def test_plus_ten_minus_ten_equal_weight_bar_is_exactly_zero(self):
        # bar0: position 0 (dropped by Contract A shift, contributes 0 return
        # regardless). bar1: held position 1 on both assets, executing
        # exactly the log(1.1)/log(0.9) bar1->bar0 return with zero cost.
        bt_a = _backtest_single_asset("AAA", [100.0, 110.0], [1, 1])
        bt_b = _backtest_single_asset("BBB", [100.0, 90.0], [1, 1])

        series = PortfolioReturnSeriesProducer.from_panel({"AAA": bt_a, "BBB": bt_b}, kind=ReturnSeriesKind.ALL_BARS)

        assert series.values[-1] == pytest.approx(0.0, abs=1e-15)

        # The WRONG statistic (weighted log-sum) must clearly differ.
        wrong_weighted_log_sum = 0.5 * np.log(1.1) + 0.5 * np.log(0.9)
        assert series.values[-1] != pytest.approx(wrong_weighted_log_sum, abs=1e-6)
        assert abs(wrong_weighted_log_sum) > 1e-3  # sanity: the wrong value is not itself ~0


class TestInMarketBarsUnionMask:
    """RS7: IN_MARKET_BARS is the union mask of ANY asset holding a position."""

    def test_union_mask_and_separate_time_in_market(self):
        # AAA: positions [0,1,0,0] -> held (shifted) at bar index 1 only.
        # BBB: positions [0,0,1,0] -> held (shifted) at bar index 2 only.
        # Union of held bars = {1, 2} -> 2 of 3 executable bars in market.
        bt_a = _backtest_single_asset("AAA", [100.0, 101.0, 102.0, 103.0], [0, 1, 0, 0])
        bt_b = _backtest_single_asset("BBB", [50.0, 51.0, 52.0, 53.0], [0, 0, 1, 0])

        all_bars = PortfolioReturnSeriesProducer.from_panel({"AAA": bt_a, "BBB": bt_b}, kind=ReturnSeriesKind.ALL_BARS)
        in_market = PortfolioReturnSeriesProducer.from_panel(
            {"AAA": bt_a, "BBB": bt_b}, kind=ReturnSeriesKind.IN_MARKET_BARS
        )

        assert len(in_market.values) == 2
        assert len(in_market.values) < len(all_bars.values)
        # Portfolio time_in_market recorded SEPARATELY from per-asset values.
        assert in_market.time_in_market == pytest.approx(2.0 / 3.0)
        assert in_market.per_asset_time_in_market["AAA"] != in_market.time_in_market
        assert in_market.per_asset_time_in_market["BBB"] != in_market.time_in_market


class TestPerTradeMultisetUnion:
    """RS7: PER_TRADE is the multiset union of every asset's closed trades,
    ordered by exit date."""

    def test_ordered_by_exit_date_across_assets(self):
        # AAA: one closed trade exiting on bar index 2 (positions 0,1,1,0,0).
        # BBB: one closed trade exiting on bar index 1 (positions 0,1,0,0,0).
        # BBB's trade must precede AAA's in the merged PER_TRADE order.
        bt_a = _backtest_single_asset("AAA", [100.0, 101.0, 103.0, 104.0, 105.0], [0, 1, 1, 0, 0])
        bt_b = _backtest_single_asset("BBB", [50.0, 52.0, 51.0, 53.0, 54.0], [0, 1, 0, 0, 0])

        per_trade = PortfolioReturnSeriesProducer.from_panel(
            {"AAA": bt_a, "BBB": bt_b}, kind=ReturnSeriesKind.PER_TRADE
        )

        assert len(per_trade.values) == 2
        assert list(per_trade.index) == sorted(per_trade.index)
        # BBB's earlier exit comes first.
        first_exit_date = per_trade.index[0]
        bbb_trades = bt_b.extract_trades([0])[0].trades
        assert first_exit_date == bbb_trades[0].exit_date
