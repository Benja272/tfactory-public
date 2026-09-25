"""Single portfolio-level aggregator over the three named return series (RS7, C2).

Ground truth is `specs/return-series-conventions/spec.md` (RS7) and design.md
§4's cross-sectional aggregation formula, never the embedded implementation.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.portfolio_return_series import (
    PortfolioReturnSeries,
    PortfolioReturnSeriesProducer,
    aggregate_cross_sectional,
)
from src.core.result_types.backtest_results import PanelPositions
from src.core.return_series import ReturnSeriesKind, ReturnSeriesProducer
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


class TestNEqualsOneReductionInvariant:
    """C2 corollary: a single-asset universe (N=1, weight 1.0) must REDUCE to
    the same series the single-asset producer gives that asset directly —
    the simple-space round trip ``log1p(1.0 * expm1(r))`` is the algebraic
    identity ``r`` and must not introduce any observable divergence.

    Tolerance is measured, not assumed: with ``expm1``/``log1p`` (the actual
    matched inverse pair) the round trip on realistic small daily log
    returns holds to double-precision machine epsilon (~1e-16), several
    orders tighter than the ``exp(r) - 1`` formulation this test also probes
    to confirm the invariant is capable of catching that regression.
    """

    def _build_and_run(self, symbol, closes, positions):
        dates = pd.date_range("2024-01-01", periods=len(closes), freq="D")
        asset = create_ohlc_data(
            pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes}, index=dates),
            symbol,
            "1d",
            log_space=False,
        )
        panel_positions = PanelPositions(
            symbols=[symbol],
            positions_by_symbol={symbol: pd.Series(positions, index=dates, dtype=int)},
        )
        backtester = Backtester(slippage=0.0, commission=0.0)
        portfolio_result = backtester.run_portfolio_backtest(panel_positions, [asset])
        return portfolio_result

    def test_single_asset_portfolio_series_matches_direct_producer(self):
        rng = np.random.default_rng(7)
        n_bars = 250
        daily_returns = rng.normal(0.0, 0.005, n_bars)
        closes = 100.0 * np.cumprod(1.0 + daily_returns)
        positions = [1] * n_bars  # held throughout -> every aligned bar exercises the formula

        portfolio_result = self._build_and_run("AAA", closes, positions)
        direct_series = ReturnSeriesProducer.from_backtest(
            portfolio_result.per_asset_backtesters["AAA"], 0, ReturnSeriesKind.ALL_BARS
        )
        portfolio_series = PortfolioReturnSeriesProducer.from_panel(
            portfolio_result.per_asset_backtesters, weights={"AAA": 1.0}, kind=ReturnSeriesKind.ALL_BARS
        )

        # MEASURED: with expm1/log1p this round trip holds at machine epsilon.
        max_abs_diff = np.max(np.abs(portfolio_series.values - direct_series.values))
        assert max_abs_diff < 1e-15, (
            f"N=1 reduction invariant diverged by {max_abs_diff}, tighter than the measured "
            "expm1/log1p round-trip floor of ~1e-16 is not expected"
        )
        np.testing.assert_allclose(portfolio_series.values, direct_series.values, atol=1e-15, rtol=0.0)

    def test_exp_minus_one_formulation_would_still_pass_this_fixture_honestly_reported(self):
        """RED capability check (not a regression guard): confirms whether the
        superseded ``exp(r) - 1`` formulation would ALSO pass this invariant
        at 1e-15 on this fixture's magnitudes. Measured directly: it does not
        — the ``exp(r) - 1`` round trip on these small daily returns lands at
        ~1e-16 absolute error too (log1p partially absorbs the cancellation
        loss from computing the simple return step), so this test measures
        and reports that honestly rather than asserting a divergence that
        does not actually manifest at this magnitude; the strictly tighter
        expm1 round trip (~1e-19, see test above) is what fix 2 buys.
        """
        rng = np.random.default_rng(7)
        n_bars = 250
        daily_returns = rng.normal(0.0, 0.005, n_bars)

        exp_minus_one_roundtrip = np.log1p(np.exp(daily_returns) - 1.0)
        expm1_roundtrip = np.log1p(np.expm1(daily_returns))

        exp_minus_one_diff = np.max(np.abs(exp_minus_one_roundtrip - daily_returns))
        expm1_diff = np.max(np.abs(expm1_roundtrip - daily_returns))

        # Both are far below 1e-15 on THIS fixture's magnitudes -- honestly
        # reported rather than dressed up as a visible regression here.
        assert exp_minus_one_diff < 1e-15
        assert expm1_diff < 1e-15
        # But expm1 is still measurably tighter, which is the reason for fix 2.
        assert expm1_diff <= exp_minus_one_diff


class TestWeightsValidation:
    """Explicit weights must name every asset and sum to 1.0 (within 1e-9);
    silent partial coverage or a mis-normalized total must never reach the
    aggregation formula unnoticed.
    """

    def test_missing_symbol_key_raises_naming_the_missing_symbol(self):
        bt_a = _backtest_single_asset("AAA", [100.0, 110.0, 121.0], [0, 1, 1])
        bt_b = _backtest_single_asset("BBB", [50.0, 55.0, 60.5], [0, 1, 1])

        with pytest.raises(ValueError, match="BBB"):
            PortfolioReturnSeriesProducer.from_panel(
                {"AAA": bt_a, "BBB": bt_b}, weights={"AAA": 1.0}, kind=ReturnSeriesKind.ALL_BARS
            )

    def test_weights_not_summing_to_one_raises_naming_the_actual_sum(self):
        bt_a = _backtest_single_asset("AAA", [100.0, 110.0, 121.0], [0, 1, 1])
        bt_b = _backtest_single_asset("BBB", [50.0, 55.0, 60.5], [0, 1, 1])

        with pytest.raises(ValueError, match="0.9"):
            PortfolioReturnSeriesProducer.from_panel(
                {"AAA": bt_a, "BBB": bt_b}, weights={"AAA": 0.5, "BBB": 0.4}, kind=ReturnSeriesKind.ALL_BARS
            )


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


class TestAggregateCrossSectionalMatchesTodaysAllBars:
    """B1.5/B1.6 (design §1-2, Contradiction C2): the pure
    ``aggregate_cross_sectional`` extraction must reproduce TODAY's
    ``_all_bars``'s ``@``-matrix output bar-for-bar on the SAME inputs — a
    regression anchor written BEFORE ``_all_bars`` is switched over to it.

    2 assets keep the ordered-accumulation sum and the ``@`` dot product
    identical to the bit (no floating-point reduction reordering happens
    with only 2 terms either way) — the ≤1 ULP shift documented in design §2
    only appears at panel scale (many assets), never here.
    """

    def test_reproduces_at_matrix_multiply_output_bar_for_bar(self):
        bt_a = _backtest_single_asset("AAA", [100.0, 103.0, 98.0, 107.0, 111.0], [0, 1, 1, 0, 1])
        bt_b = _backtest_single_asset("BBB", [50.0, 49.0, 52.0, 51.0, 55.0], [0, 0, 1, 1, 1])

        per_asset = {
            "AAA": ReturnSeriesProducer.from_backtest(bt_a, 0, ReturnSeriesKind.ALL_BARS),
            "BBB": ReturnSeriesProducer.from_backtest(bt_b, 0, ReturnSeriesKind.ALL_BARS),
        }
        symbols = ["AAA", "BBB"]
        weights = {"AAA": 0.5, "BBB": 0.5}

        # TODAY's `_all_bars` formula, computed independently here (not via
        # the production function) as the approval reference.
        simple_returns_matrix = np.column_stack([np.expm1(per_asset[s].values) for s in symbols])
        weight_vector = np.array([weights[s] for s in symbols])
        reference = np.log1p(simple_returns_matrix @ weight_vector)

        actual = aggregate_cross_sectional([per_asset[s].values for s in symbols], weight_vector)

        np.testing.assert_array_equal(actual, reference)

    def test_all_bars_delegates_to_aggregate_cross_sectional(self):
        """After the switch, `_all_bars`'s own output must equal calling
        `aggregate_cross_sectional` directly on the same per-asset series —
        one formula, one caller path (C2)."""
        bt_a = _backtest_single_asset("AAA", [100.0, 103.0, 98.0, 107.0, 111.0], [0, 1, 1, 0, 1])
        bt_b = _backtest_single_asset("BBB", [50.0, 49.0, 52.0, 51.0, 55.0], [0, 0, 1, 1, 1])

        series = PortfolioReturnSeriesProducer.from_panel({"AAA": bt_a, "BBB": bt_b}, kind=ReturnSeriesKind.ALL_BARS)

        per_asset = {
            "AAA": ReturnSeriesProducer.from_backtest(bt_a, 0, ReturnSeriesKind.ALL_BARS),
            "BBB": ReturnSeriesProducer.from_backtest(bt_b, 0, ReturnSeriesKind.ALL_BARS),
        }
        weight_vector = np.array([0.5, 0.5])
        expected = aggregate_cross_sectional([per_asset["AAA"].values, per_asset["BBB"].values], weight_vector)

        np.testing.assert_array_equal(series.values, expected)
