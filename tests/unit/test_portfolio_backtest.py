"""Execution seam: universe hook, run_portfolio_backtest, universe declaration.

Ground truth for every RED here is a spec scenario
(`specs/scanner-strategy-execution/spec.md`, `specs/portfolio-validation-pipeline/spec.md`)
or a design decision (`design.md` §1), never the embedded implementation.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.portfolio_return_series import PortfolioReturnSeriesProducer
from src.core.result_types.backtest_results import PanelPositions
from src.core.return_series import ReturnSeriesKind
from src.core.strategies import MovingAverageCrossStrategy, Strategy
from src.preprocessing import MultiMarketOHLC, create_ohlc_data


class _FixedPositionStrategy(Strategy):
    """Test-only strategy: emits a pre-set dense holding-position series so a
    test can control exposure exactly without depending on signal generation.
    """

    SIGNALS_ARE_EVENTS = False
    ALLOW_LONG = True
    ALLOW_SHORT = False

    def _validate_parameters(self) -> None:
        if "positions" not in self.parameters:
            raise ValueError("Missing required parameter: positions")

    def generate_signals(self, data):
        return self.generate_holding_signals(data).iloc[:, 0]

    def generate_holding_signals(self, data):
        ohlc = self._ensure_ohlc_data(data)
        positions = pd.Series(self.parameters["positions"], index=ohlc.index, dtype=int)
        return positions.to_frame(name="position")


def _build_asset(symbol, closes):
    dates = pd.date_range("2024-01-01", periods=len(closes), freq="D")
    df = pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes}, index=dates)
    return create_ohlc_data(df, symbol, "1d", log_space=False)


class TestUniverseHookNonRegression:
    """SE1: the universe hook is additive; existing subclasses are unaffected."""

    def test_existing_strategy_resolve_universe_positions_matches_direct_call(self):
        asset = _build_asset("AAA", [100.0, 101.0, 99.0, 103.0, 104.0, 102.0, 106.0, 108.0])
        strategy = MovingAverageCrossStrategy({"fast_window": 2, "slow_window": 4})

        direct_positions = strategy.resolve_positions(asset, allow_long=True, allow_short=False)

        universe = MultiMarketOHLC([asset])
        panel_positions = strategy.resolve_universe_positions(universe, allow_long=True, allow_short=False)

        assert isinstance(panel_positions, PanelPositions)
        pd.testing.assert_series_equal(panel_positions["AAA"], direct_positions, check_names=False)

    def test_existing_strategy_still_backtests_via_original_single_asset_path(self):
        """SE2 non-regression anchor: the original single-asset call path
        (resolve_positions -> run_backtest) is untouched by adding the
        universe hook / run_portfolio_backtest sibling.
        """
        asset = _build_asset("AAA", [100.0, 101.0, 99.0, 103.0, 104.0, 102.0, 106.0, 108.0])
        strategy = MovingAverageCrossStrategy({"fast_window": 2, "slow_window": 4})
        positions = strategy.resolve_positions(asset, allow_long=True, allow_short=False)
        log_returns = asset.compute_log_returns()

        backtester = Backtester(slippage=0.0, commission=0.0)
        [result] = backtester.run_backtest(
            positions.to_frame(name="AAA"),
            log_returns,
            signals_are_events=False,
            allow_long=True,
            allow_short=False,
        )
        assert np.isfinite(result.total_return)


class TestSingleAssetPathByteIdentical:
    """SE2: run_backtest's own core arithmetic is untouched by this slice.

    Fixed 3-bar hand-computed example: closes=[100, 110, 99], positions
    decided at bar1=1 (flat before, irrelevant/dropped by alignment), bar2=0.
    After the Contract A shift, only the aligned-row-1 bar (original bar2,
    log return = log(99/110) = log(0.9)) is held, at zero cost. Expected
    total_return is therefore EXACTLY log(0.9).
    """

    def test_hand_computed_total_return(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        closes = [100.0, 110.0, 99.0]
        asset = _build_asset("AAA", closes)
        positions = pd.Series([0, 1, 0], index=dates, dtype=int)
        log_returns = asset.compute_log_returns()

        backtester = Backtester(slippage=0.0, commission=0.0)
        [result] = backtester.run_backtest(
            positions.to_frame(name="AAA"),
            log_returns,
            signals_are_events=False,
            allow_long=True,
            allow_short=False,
        )
        assert result.total_return == pytest.approx(np.log(0.9), abs=1e-12)


class TestUniverseAlignmentAndDeclaration:
    """SE3/C4: explicit alignment error, plus universe declaration on the result."""

    def test_misaligned_calendars_raise_explicit_error(self):
        dates_a = pd.date_range("2024-01-01", periods=5, freq="D")
        dates_b = pd.date_range("2024-01-02", periods=5, freq="D")  # shifted by 1 day
        asset_a = create_ohlc_data(
            pd.DataFrame(
                {"Open": [100.0] * 5, "High": [100.0] * 5, "Low": [100.0] * 5, "Close": [100.0] * 5}, index=dates_a
            ),
            "AAA",
            "1d",
            log_space=False,
        )
        asset_b = create_ohlc_data(
            pd.DataFrame(
                {"Open": [50.0] * 5, "High": [50.0] * 5, "Low": [50.0] * 5, "Close": [50.0] * 5}, index=dates_b
            ),
            "BBB",
            "1d",
            log_space=False,
        )
        dummy_positions = PanelPositions(
            symbols=["AAA", "BBB"],
            positions_by_symbol={
                "AAA": pd.Series(0, index=dates_a, dtype=int),
                "BBB": pd.Series(0, index=dates_b, dtype=int),
            },
        )
        backtester = Backtester()
        with pytest.raises(ValueError, match="not aligned"):
            backtester.run_portfolio_backtest(dummy_positions, [asset_a, asset_b])

    def test_completed_backtest_records_symbols_and_as_of_date(self):
        dates = pd.date_range("2024-01-01", periods=6, freq="D")
        asset_a = _build_asset("AAA", [100.0, 101.0, 102.0, 101.0, 103.0, 104.0])
        asset_b = _build_asset("BBB", [50.0, 49.0, 51.0, 52.0, 50.0, 53.0])
        markets = [asset_a, asset_b]

        strategy = _FixedPositionStrategy({"positions": [0, 1, 1, 0, 1, 0]})
        universe = MultiMarketOHLC(markets)
        panel_positions = strategy.resolve_universe_positions(universe, allow_long=True, allow_short=False)

        backtester = Backtester(slippage=0.0, commission=0.0)
        result = backtester.run_portfolio_backtest(panel_positions, markets)

        assert set(result.symbols) == {"AAA", "BBB"}
        assert result.as_of_date == dates[-1]


class TestPanelPositionsMissingSymbolLookup:
    """A market declared in the universe but absent from panel_positions must
    raise a descriptive error naming the missing symbol and the available
    keys — never a bare KeyError.
    """

    def test_run_portfolio_backtest_raises_descriptive_error_for_missing_symbol(self):
        dates = pd.date_range("2024-01-01", periods=6, freq="D")
        asset_a = _build_asset("AAA", [100.0, 101.0, 99.0, 103.0, 104.0, 102.0])
        asset_b = _build_asset("BBB", [50.0, 50.5, 49.5, 51.0, 50.0, 52.0])
        markets = [asset_a, asset_b]

        # panel_positions only covers AAA -- BBB is declared in `markets` but
        # missing from the positions panel.
        panel_positions = PanelPositions(
            symbols=["AAA"],
            positions_by_symbol={"AAA": pd.Series([0, 1, 1, 0, 1, 0], index=dates, dtype=int)},
        )
        backtester = Backtester(slippage=0.0, commission=0.0)

        with pytest.raises(KeyError) as excinfo:
            backtester.run_portfolio_backtest(panel_positions, markets)
        message = str(excinfo.value)
        assert "BBB" in message
        assert "AAA" in message  # the available key(s) must also be named

    def test_panel_positions_getitem_names_missing_symbol_and_available_keys(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        panel_positions = PanelPositions(
            symbols=["AAA"],
            positions_by_symbol={"AAA": pd.Series([0, 1, 0], index=dates, dtype=int)},
        )

        with pytest.raises(KeyError) as excinfo:
            panel_positions["BBB"]
        message = str(excinfo.value)
        assert "BBB" in message
        assert "AAA" in message


class TestPortfolioNaNSafety:
    """PV1: a zero-trade asset never propagates NaN into the aggregated stream."""

    def test_zero_trade_asset_does_not_propagate_nan(self):
        dates = pd.date_range("2024-01-01", periods=6, freq="D")
        asset_a = _build_asset("AAA", [100.0, 101.0, 99.0, 103.0, 104.0, 102.0])
        asset_b = _build_asset("BBB", [50.0, 50.5, 49.5, 51.0, 50.0, 52.0])
        markets = [asset_a, asset_b]

        panel_positions = PanelPositions(
            symbols=["AAA", "BBB"],
            positions_by_symbol={
                "AAA": pd.Series([0, 1, 1, 0, 1, 0], index=dates, dtype=int),
                "BBB": pd.Series(0, index=dates, dtype=int),  # never trades
            },
        )
        backtester = Backtester(slippage=0.0, commission=0.0)
        result = backtester.run_portfolio_backtest(panel_positions, markets)

        assert result.per_asset_results["BBB"].total_return == 0.0
        assert result.per_asset_backtesters["BBB"].extract_trades([0])[0].num_trades == 0

        all_bars = PortfolioReturnSeriesProducer.from_panel(
            result.per_asset_backtesters, kind=ReturnSeriesKind.ALL_BARS
        )
        assert not np.isnan(all_bars.values).any()

        per_trade = PortfolioReturnSeriesProducer.from_panel(
            result.per_asset_backtesters, kind=ReturnSeriesKind.PER_TRADE
        )
        assert not np.isnan(per_trade.values).any()
