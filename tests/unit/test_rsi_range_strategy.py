"""RSI Range redesign for panel trade frequency (decision D-004).

Pins the redesigned rule:
- entry: RSI crosses UP through the oversold threshold (30 - openness) while the
  range filter holds (at least ``min_frequency`` extreme-threshold crosses in the
  previous ``frequency_lookback`` bars);
- exit: the first LATER bar where RSI has reverted to the midline (RSI >= 50 for
  a long), NOT gated by the range filter;
- the short side mirrors the long side and is only taken when ``ALLOW_SHORT``;
- the single, batch and holding paths share one state machine (bit-for-bit).
"""

import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.signal_conversion import SignalCode, events_to_positions
from src.core.strategies import ParameterCombinationError
from src.preprocessing import create_ohlc_data
from strategies.cvx_rsi_range.strategy.rsi_range_strategy import RSIRangeStrategy, rolling_mean_rsi

CONFIG_PATH = Path("strategies/cvx_rsi_range/config/strategy_config.json")
MIDLINE = 50.0


class _LongShortRSIRange(RSIRangeStrategy):
    ALLOW_SHORT = True


def _ohlc(closes: np.ndarray):
    dates = pd.date_range("2016-01-04", periods=len(closes), freq="B")
    frame = pd.DataFrame(
        {"Open": closes, "High": closes * 1.005, "Low": closes * 0.995, "Close": closes, "Volume": 1_000_000},
        index=dates,
    )
    return create_ohlc_data(frame, "SYN", "1d", log_space=False)


def _mean_reverting_closes(n: int, seed: int, half_life: float = 10.0, daily_vol: float = 0.015) -> np.ndarray:
    """Ornstein-Uhlenbeck log price: a ranging market by construction."""
    rng = np.random.default_rng(seed)
    theta = np.log(2.0) / half_life
    log_price = np.zeros(n)
    for t in range(1, n):
        log_price[t] = log_price[t - 1] - theta * log_price[t - 1] + daily_vol * rng.standard_normal()
    return 100.0 * np.exp(log_price)


def _random_walk_closes(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, n)))


def _rsi(strategy: RSIRangeStrategy, ohlc) -> np.ndarray:
    return strategy._calculate_rsi(ohlc.to_price_space()["Close"], strategy.parameters["rsi_period"]).values


def _reference_events(rsi: np.ndarray, params: dict, allow_long: bool, allow_short: bool) -> np.ndarray:
    """Naive bar-by-bar statement of the documented rule (independent of the
    production implementation's caching and sparse iteration)."""
    oversold = 30 - params["openness"]
    overbought = 70 + params["openness"]
    lookback = params["frequency_lookback"]
    n = len(rsi)
    up = np.zeros(n, dtype=bool)
    down = np.zeros(n, dtype=bool)
    for i in range(1, n):
        up[i] = rsi[i - 1] <= oversold and rsi[i] > oversold
        down[i] = rsi[i - 1] >= overbought and rsi[i] < overbought
    events = np.zeros(n, dtype=int)
    position = 0
    for i in range(1, n):
        crosses = int(up[i - lookback : i].sum() + down[i - lookback : i].sum()) if i >= lookback else 0
        in_range = crosses >= params["min_frequency"]
        if position == 0:
            if allow_long and up[i] and in_range:
                events[i], position = SignalCode.GO_LONG, 1
            elif allow_short and down[i] and in_range:
                events[i], position = SignalCode.GO_SHORT, -1
        elif position == 1 and rsi[i] >= MIDLINE:
            events[i], position = SignalCode.CLOSE, 0
        elif position == -1 and rsi[i] <= MIDLINE:
            events[i], position = SignalCode.CLOSE, 0
    return events


def _declared_grid_combos():
    grid = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["optimization_grid"]
    return [dict(zip(grid.keys(), values)) for values in product(*grid.values())]


REFERENCE_COMBOS = [
    {"rsi_period": 10, "openness": 3, "frequency_lookback": 60, "min_frequency": 2},
    {"rsi_period": 14, "openness": 5, "frequency_lookback": 60, "min_frequency": 2},
    {"rsi_period": 8, "openness": 1, "frequency_lookback": 40, "min_frequency": 1},
    {"rsi_period": 10, "openness": 0, "frequency_lookback": 20, "min_frequency": 0},
    {"rsi_period": 12, "openness": 3, "frequency_lookback": 40, "min_frequency": 6},
]


class TestMidlineExitRule:
    def test_long_enters_on_oversold_up_cross_and_exits_at_first_bar_rsi_reaches_midline(self):
        warmup = 100.0 + np.tile([0.4, -0.4], 20)
        sell_off = warmup[-1] * np.cumprod(np.full(10, 0.97))
        recovery = sell_off[-1] * np.cumprod(np.full(25, 1.01))
        ohlc = _ohlc(np.concatenate([warmup, sell_off, recovery]))
        params = {"rsi_period": 5, "openness": 0, "frequency_lookback": 20, "min_frequency": 0}
        strategy = RSIRangeStrategy(params)

        events = strategy.generate_signals(ohlc).values
        rsi = _rsi(strategy, ohlc)

        entry = int(np.flatnonzero(events == SignalCode.GO_LONG)[0])
        exit_bar = int(np.flatnonzero(events == SignalCode.CLOSE)[0])
        assert rsi[entry - 1] <= 30 < rsi[entry]
        assert exit_bar > entry
        assert rsi[exit_bar] >= MIDLINE
        assert (rsi[entry + 1 : exit_bar] < MIDLINE).all()
        assert rsi[exit_bar] < 70, "the long must close at the midline, before RSI reaches overbought"

    def test_long_only_strategy_never_emits_go_short(self):
        ohlc = _ohlc(_mean_reverting_closes(1500, seed=3))
        signals = RSIRangeStrategy(REFERENCE_COMBOS[0]).generate_signals(ohlc)
        assert set(np.unique(signals.values)) <= {SignalCode.NO_ACTION, SignalCode.GO_LONG, SignalCode.CLOSE}
        assert (signals.values == SignalCode.GO_LONG).sum() > 0

    @pytest.mark.parametrize("seed", [1, 2])
    @pytest.mark.parametrize("params", REFERENCE_COMBOS, ids=lambda p: f"p{p['rsi_period']}-mf{p['min_frequency']}")
    @pytest.mark.parametrize("strategy_class", [RSIRangeStrategy, _LongShortRSIRange], ids=["long", "long_short"])
    def test_signals_match_the_naive_reference_rule(self, strategy_class, params, seed):
        ohlc = _ohlc(_random_walk_closes(900, seed) if seed == 1 else _mean_reverting_closes(900, seed))
        strategy = strategy_class(params)

        expected = _reference_events(_rsi(strategy, ohlc), params, strategy.ALLOW_LONG, strategy.ALLOW_SHORT)

        np.testing.assert_array_equal(strategy.generate_signals(ohlc).values, expected)

    def test_exit_is_not_gated_by_the_range_filter(self):
        """With a demanding filter, every open trade still closes at the first
        bar RSI reaches the midline, whatever the cross count is on that bar."""
        ohlc = _ohlc(_mean_reverting_closes(2500, seed=11))
        params = {"rsi_period": 8, "openness": 1, "frequency_lookback": 40, "min_frequency": 4}
        strategy = RSIRangeStrategy(params)
        events = strategy.generate_signals(ohlc).values
        rsi = _rsi(strategy, ohlc)

        entries = np.flatnonzero(events == SignalCode.GO_LONG)
        exits = np.flatnonzero(events == SignalCode.CLOSE)
        assert len(entries) > 0
        for entry in entries:
            later = np.flatnonzero(rsi[entry + 1 :] >= MIDLINE)
            expected_exit = entry + 1 + later[0]
            assert expected_exit in exits

    def test_short_side_mirrors_the_long_side_when_allowed(self):
        ohlc = _ohlc(_mean_reverting_closes(1500, seed=5))
        params = REFERENCE_COMBOS[2]
        overbought = 70 + params["openness"]
        strategy = _LongShortRSIRange(params)
        events = strategy.generate_signals(ohlc).values
        rsi = _rsi(strategy, ohlc)

        shorts = np.flatnonzero(events == SignalCode.GO_SHORT)
        assert len(shorts) > 0
        for entry in shorts:
            assert rsi[entry - 1] >= overbought > rsi[entry]
            exit_bar = entry + 1 + np.flatnonzero(rsi[entry + 1 :] <= MIDLINE)[0]
            assert events[exit_bar] == SignalCode.CLOSE


class TestSinglePathsAgree:
    @pytest.mark.parametrize("strategy_class", [RSIRangeStrategy, _LongShortRSIRange], ids=["long", "long_short"])
    def test_holding_signals_equal_the_resolved_event_positions(self, strategy_class):
        ohlc = _ohlc(_mean_reverting_closes(1200, seed=8))
        for params in REFERENCE_COMBOS:
            strategy = strategy_class(params)
            held = strategy.generate_holding_signals(ohlc).iloc[:, 0]
            resolved = events_to_positions(
                strategy.generate_signals(ohlc), allow_long=strategy.ALLOW_LONG, allow_short=strategy.ALLOW_SHORT
            )
            np.testing.assert_array_equal(held.values, resolved.values)
            assert held.index.equals(ohlc.index)

    def test_batch_columns_equal_the_single_path_bit_for_bit_on_the_declared_grid(self):
        ohlc = _ohlc(_mean_reverting_closes(800, seed=21))
        combos = _declared_grid_combos()
        batch = RSIRangeStrategy(combos[0]).generate_signals_batch(ohlc, combos)

        assert list(batch.columns) == [f"strategy_{i}" for i in range(len(combos))]
        assert batch.index.equals(ohlc.index)
        for i, params in enumerate(combos):
            single = RSIRangeStrategy(params).generate_signals(ohlc)
            assert single.dtype == batch.iloc[:, i].dtype
            np.testing.assert_array_equal(batch.iloc[:, i].values, single.values, err_msg=f"combo {i} {params}")


class TestParameterValidation:
    @pytest.mark.parametrize(
        "override,message",
        [
            ({"max_frequency": 10}, "Unknown RSIRangeStrategy parameter"),
            ({"rsi_period": 1}, "rsi_period must be an integer >= 2"),
            ({"rsi_period": 14.0}, "rsi_period must be an integer >= 2"),
            ({"openness": -1}, "openness must be a non-negative number"),
            ({"openness": 30}, "openness too large"),
            ({"frequency_lookback": 0}, "frequency_lookback must be a positive integer"),
            ({"min_frequency": -1}, "min_frequency must be a non-negative integer"),
        ],
    )
    def test_invalid_parameters_raise(self, override, message):
        with pytest.raises(ValueError, match=message):
            RSIRangeStrategy({**REFERENCE_COMBOS[0], **override})

    @pytest.mark.parametrize("bad", [{"max_frequency": 10}, {"rsi_period": 1}, {"openness": 60}])
    def test_batch_raises_parameter_combination_error_naming_the_bad_combo(self, bad):
        ohlc = _ohlc(_mean_reverting_closes(300, seed=4))
        combos = [REFERENCE_COMBOS[0], {**REFERENCE_COMBOS[0], **bad}]
        with pytest.raises(ParameterCombinationError) as exc_info:
            RSIRangeStrategy(combos[0]).generate_signals_batch(ohlc, combos)
        assert exc_info.value.index == 1
        assert exc_info.value.params == combos[1]

    def test_declared_grid_is_a_flat_scalar_grid_without_max_frequency(self):
        grid = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["optimization_grid"]
        assert set(grid) == {"rsi_period", "openness", "frequency_lookback", "min_frequency"}
        assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for values in grid.values() for v in values)
        assert len(_declared_grid_combos()) >= 48


class TestFrequencySanity:
    @pytest.mark.parametrize("seed", [42, 7])
    def test_declared_grid_trades_a_ranging_series_often_but_not_every_week(self, seed):
        """A 10-year mean-reverting synthetic series: the MEDIAN declared-grid combo
        must clear the D-004 per-asset rate (2.5 trades/year) and no combo may
        degenerate into a weekly-churn signal."""
        ohlc = _ohlc(_mean_reverting_closes(2520, seed=seed))
        combos = _declared_grid_combos()
        held = RSIRangeStrategy(combos[0]).resolve_positions_batch(ohlc, combos, allow_long=True, allow_short=False)
        values = held.to_numpy()
        previous = np.vstack([np.zeros((1, values.shape[1]), dtype=values.dtype), values[:-1]])
        trades_per_year = ((values != previous) & (values != 0)).sum(axis=0) / 10.0
        assert np.median(trades_per_year) >= 2.5, np.median(trades_per_year)
        assert trades_per_year.max() <= 26.0, trades_per_year.max()


# Positions digest of the declared 72-combo grid on _digest_series(), captured with the
# vectorbt-backed RSI before it was replaced by rolling_mean_rsi. Pins the behaviour of the
# strategy whose held-out verdict was recorded.
PINNED_GRID_POSITIONS_SHA256 = "f14636aca5aa5efd8a293dc2ac447038b24c6473a08ecd8549129934c1f9faac"


def _digest_series() -> pd.DataFrame:
    rng = np.random.default_rng(20240101)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, 1500)))
    return pd.DataFrame(
        {"Open": closes, "High": closes * 1.005, "Low": closes * 0.995, "Close": closes, "Volume": 1_000_000},
        index=pd.date_range("2016-01-04", periods=1500, freq="B"),
    )


def _grid_positions(closes: pd.Series) -> np.ndarray:
    frame = pd.DataFrame(
        {"Open": closes, "High": closes * 1.005, "Low": closes * 0.995, "Close": closes, "Volume": 1_000_000}
    )
    combos = _declared_grid_combos()
    events = RSIRangeStrategy(dict(combos[0])).generate_signals_batch(
        create_ohlc_data(frame, "SYN", "1d", log_space=False), combos
    )
    return events_to_positions(events, allow_long=True, allow_short=False).to_numpy(dtype=np.int8)


class TestLocalRSI:
    def test_grid_positions_match_the_pinned_digest(self):
        closes = _digest_series()["Close"]
        positions = _grid_positions(closes)
        assert hashlib.sha256(np.ascontiguousarray(positions).tobytes()).hexdigest() == PINNED_GRID_POSITIONS_SHA256

    @pytest.mark.parametrize("length", [50, 500, 2500])
    @pytest.mark.parametrize("period", [8, 10, 12, 14])
    def test_local_rsi_matches_vectorbt(self, length, period):
        vbt = pytest.importorskip("vectorbt")
        index = pd.date_range("2010-01-01", periods=length, freq="B")
        walk = _random_walk_closes(length, seed=length + period)
        flat = walk.copy()
        flat[length // 3 : length // 3 + 2 * period] = flat[length // 3]
        monotone = np.linspace(100.0, 160.0, length)
        down = np.linspace(160.0, 100.0, length)
        for values in (walk, flat, monotone, down):
            prices = pd.Series(values, index=index)
            reference = vbt.RSI.run(prices, window=period).rsi
            local = rolling_mean_rsi(prices, period)
            assert local.index.equals(reference.index)
            assert np.array_equal(local.to_numpy(), reference.to_numpy(), equal_nan=True)

    def test_zero_loss_window_is_100_and_flat_window_is_nan(self):
        prices = pd.Series(np.concatenate([np.full(5, 10.0), np.arange(10.0, 30.0)]))
        rsi = rolling_mean_rsi(prices, 4)
        assert rsi.iloc[:4].isna().all()
        assert np.isnan(rsi.iloc[4])
        assert rsi.iloc[-1] == 100.0
