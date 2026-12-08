"""Trend-filtered RSI reversal strategy (long-only).

Pins the rule:
- entry: while flat, at bar t with Close_t > SMA200_t (no entry while the SMA is NaN) and an
  RSI(p) up-cross of the oversold level L: RSI_{t-1} < L <= RSI_t;
- exit: the first LATER bar with RSI(p) >= 50, NOT gated by the trend filter;
- RSI is the simple-mean RSI shared with RSIRangeStrategy (``rolling_mean_rsi``), imported, not copied;
- the single, holding and batch paths share one state machine (bit for bit).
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
from src.scripts.strategy_validation_analysis import load_custom_strategies
from strategies.cvx_rsi_range.strategy import rsi_range_strategy
from strategies.trend_rsi_reversal.strategy import trend_rsi_reversal_strategy
from strategies.trend_rsi_reversal.strategy.trend_rsi_reversal_strategy import (
    TREND_SMA_LENGTH,
    TrendRSIReversalStrategy,
)

CONFIG_PATH = Path("strategies/trend_rsi_reversal/config/strategy_config.json")
MIDLINE = 50.0


def _ohlc(closes: np.ndarray):
    dates = pd.date_range("2016-01-04", periods=len(closes), freq="B")
    frame = pd.DataFrame(
        {"Open": closes, "High": closes * 1.005, "Low": closes * 0.995, "Close": closes, "Volume": 1_000_000},
        index=dates,
    )
    return create_ohlc_data(frame, "SYN", "1d", log_space=False)


def _closes_from_deltas(start: float, deltas: list) -> np.ndarray:
    return start + np.concatenate(([0.0], np.cumsum(deltas)))


def _trending_walk(n: int, seed: int, drift: float = 0.0004, vol: float = 0.015) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100.0 * np.exp(np.cumsum(rng.normal(drift, vol, n)))


def _declared_grid_combos():
    grid = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["optimization_grid"]
    return [dict(zip(grid.keys(), values)) for values in product(*grid.values())]


def _reference_events(closes: np.ndarray, params: dict) -> np.ndarray:
    """Naive bar-by-bar statement of the documented rule, independent of the production
    implementation's caching and sparse iteration."""
    prices = pd.Series(closes)
    rsi = rsi_range_strategy.rolling_mean_rsi(prices, params["rsi_period"]).to_numpy()
    sma = prices.rolling(TREND_SMA_LENGTH).mean().to_numpy()
    level = params["oversold_level"]
    events = np.zeros(len(closes), dtype=int)
    holding = False
    for t in range(1, len(closes)):
        if not holding:
            if closes[t] > sma[t] and rsi[t - 1] < level <= rsi[t]:
                events[t], holding = SignalCode.GO_LONG, True
        elif rsi[t] >= MIDLINE:
            events[t], holding = SignalCode.CLOSE, False
    return events


# Hand-built p=2 scenarios. An uptrend of +1 per bar keeps RSI(2) at 100; two -1 bars take it
# to 0; a +0.5 bar lifts it to 100 * 0.5 / 1.5 = 33.33, an up-cross of L = 25.
DIP_AND_RECOVER = [-1.0, -1.0, 0.5, 0.5]
EXACT_PARAMS = {"rsi_period": 2, "oversold_level": 25}


class TestEntryAndExitRule:
    def test_enters_on_the_up_cross_above_the_sma_and_exits_at_the_first_bar_rsi_reaches_50(self):
        closes = _closes_from_deltas(100.0, [1.0] * 219 + DIP_AND_RECOVER)
        strategy = TrendRSIReversalStrategy(EXACT_PARAMS)
        rsi = strategy._calculate_rsi(pd.Series(closes), 2).to_numpy()
        assert rsi[221] == 0.0 and rsi[222] == pytest.approx(100 / 3)
        signals = strategy.generate_signals(_ohlc(closes)).to_numpy()

        assert np.flatnonzero(signals).tolist() == [222, 223]
        assert signals[222] == SignalCode.GO_LONG
        assert signals[223] == SignalCode.CLOSE

    def test_a_level_exactly_reached_is_a_cross_and_one_ulp_above_is_not(self):
        closes = _closes_from_deltas(100.0, [1.0] * 219 + DIP_AND_RECOVER)
        reached = TrendRSIReversalStrategy(EXACT_PARAMS)._calculate_rsi(pd.Series(closes), 2).to_numpy()[222]

        at_level = TrendRSIReversalStrategy({"rsi_period": 2, "oversold_level": float(reached)})
        assert at_level.generate_signals(_ohlc(closes)).to_numpy()[222] == SignalCode.GO_LONG
        # One ulp above, bar 222 is no cross; bar 223 (33.33 -> 100) is, since RSI_222 < L <= RSI_223.
        just_above = TrendRSIReversalStrategy({"rsi_period": 2, "oversold_level": float(np.nextafter(reached, 100))})
        signals = just_above.generate_signals(_ohlc(closes)).to_numpy()
        assert np.flatnonzero(signals).tolist() == [223]
        assert signals[223] == SignalCode.GO_LONG

    def test_trend_gate_blocks_an_entry_below_the_sma(self):
        closes = _closes_from_deltas(400.0, [-1.0] * 219 + [0.5, 0.5])
        strategy = TrendRSIReversalStrategy(EXACT_PARAMS)
        rsi = strategy._calculate_rsi(pd.Series(closes), 2).to_numpy()
        assert rsi[219] < 25 <= rsi[220], "the scenario must contain an RSI up-cross"
        assert (strategy.generate_signals(_ohlc(closes)).to_numpy() == 0).all()

    def test_trend_gate_blocks_entries_while_the_sma_is_still_warming_up(self):
        warmup_dip = [1.0] * 49 + DIP_AND_RECOVER
        later_dip = [1.0] * (TREND_SMA_LENGTH + 20) + DIP_AND_RECOVER
        closes = _closes_from_deltas(100.0, warmup_dip + later_dip)
        signals = TrendRSIReversalStrategy(EXACT_PARAMS).generate_signals(_ohlc(closes)).to_numpy()

        warmup_cross = 52
        later_cross = len(warmup_dip) + TREND_SMA_LENGTH + 20 + 3
        assert warmup_cross < TREND_SMA_LENGTH - 1
        assert np.flatnonzero(signals == SignalCode.GO_LONG).tolist() == [later_cross]

    def test_exit_is_not_gated_by_the_trend_filter(self):
        # Enter at 222, then a crash puts Close far below the SMA while RSI stays below 50;
        # two +1 bars bring RSI(2) back to 100 with Close still below the SMA.
        closes = _closes_from_deltas(100.0, [1.0] * 219 + [-1.0, -1.0, 0.5, -200.0, 1.0, 1.0])
        signals = TrendRSIReversalStrategy(EXACT_PARAMS).generate_signals(_ohlc(closes)).to_numpy()
        sma = pd.Series(closes).rolling(TREND_SMA_LENGTH).mean().to_numpy()

        assert signals[222] == SignalCode.GO_LONG
        assert np.flatnonzero(signals == SignalCode.CLOSE).tolist() == [225]
        assert closes[225] < sma[225]

    def test_no_entry_is_evaluated_while_holding_or_on_the_exit_bar(self):
        closes = _trending_walk(2500, seed=3)
        for params in _declared_grid_combos():
            signals = TrendRSIReversalStrategy(params).generate_signals(_ohlc(closes)).to_numpy()
            nonzero = signals[signals != 0]
            assert set(nonzero.tolist()) <= {SignalCode.GO_LONG, SignalCode.CLOSE}
            assert (nonzero[0::2] == SignalCode.GO_LONG).all() and (nonzero[1::2] == SignalCode.CLOSE).all()

    @pytest.mark.parametrize("seed", [1, 2, 5])
    def test_signals_match_the_naive_reference_rule_on_the_declared_grid(self, seed):
        closes = _trending_walk(1500, seed=seed)
        for params in _declared_grid_combos():
            signals = TrendRSIReversalStrategy(params).generate_signals(_ohlc(closes)).to_numpy()
            np.testing.assert_array_equal(signals, _reference_events(closes, params), err_msg=str(params))

    def test_midline_exit_is_close_at_or_above_close_p_bars_ago(self):
        closes = pd.Series(_trending_walk(2000, seed=11))
        for period in (2, 3, 4, 5):
            rsi = rsi_range_strategy.rolling_mean_rsi(closes, period).to_numpy()
            valid = ~np.isnan(rsi)
            expected = (closes >= closes.shift(period)).to_numpy()
            np.testing.assert_array_equal((rsi >= MIDLINE)[valid], expected[valid])

    def test_long_only_never_emits_go_short(self):
        closes = _trending_walk(2000, seed=9)
        for params in _declared_grid_combos():
            assert SignalCode.GO_SHORT not in TrendRSIReversalStrategy(params).generate_signals(_ohlc(closes)).values


class TestPathsAgree:
    def test_holding_signals_equal_the_resolved_event_positions(self):
        ohlc = _ohlc(_trending_walk(1500, seed=8))
        for params in _declared_grid_combos():
            strategy = TrendRSIReversalStrategy(params)
            held = strategy.generate_holding_signals(ohlc).iloc[:, 0]
            resolved = events_to_positions(strategy.generate_signals(ohlc), allow_long=True, allow_short=False)
            np.testing.assert_array_equal(held.values, resolved.values)
            assert held.index.equals(ohlc.index)

    def test_batch_columns_equal_the_single_path_bit_for_bit_for_all_16_combos(self):
        ohlc = _ohlc(_trending_walk(2500, seed=21))
        combos = _declared_grid_combos()
        assert len(combos) == 16
        batch = TrendRSIReversalStrategy(combos[0]).generate_signals_batch(ohlc, combos)

        assert list(batch.columns) == [f"strategy_{i}" for i in range(len(combos))]
        assert batch.index.equals(ohlc.index)
        for i, params in enumerate(combos):
            single = TrendRSIReversalStrategy(params).generate_signals(ohlc)
            assert single.dtype == batch.iloc[:, i].dtype
            np.testing.assert_array_equal(batch.iloc[:, i].values, single.values, err_msg=f"combo {i} {params}")
            assert (batch.iloc[:, i] != 0).any(), f"combo {i} never trades on a 10-year drifting walk"


class TestCausality:
    @pytest.mark.parametrize("cut", [150, 199, 200, 201, 650, 1333, 1999])
    def test_signals_up_to_t_do_not_change_when_later_bars_are_removed(self, cut):
        closes = _trending_walk(2000, seed=17)
        combos = _declared_grid_combos()
        strategy = TrendRSIReversalStrategy(combos[0])
        full = strategy.generate_signals_batch(_ohlc(closes), combos)
        truncated = strategy.generate_signals_batch(_ohlc(closes[:cut]), combos)
        np.testing.assert_array_equal(truncated.to_numpy(), full.to_numpy()[:cut])


class TestParameterValidation:
    @pytest.mark.parametrize(
        "override,message",
        [
            ({"sma_length": 100}, "Unknown TrendRSIReversalStrategy parameter"),
            ({"openness": 3}, "Unknown TrendRSIReversalStrategy parameter"),
            ({"rsi_period": 1}, "rsi_period must be an integer >= 2"),
            ({"rsi_period": 3.0}, "rsi_period must be an integer >= 2"),
            ({"rsi_period": True}, "rsi_period must be an integer >= 2"),
            ({"oversold_level": 0}, "oversold_level must be a number in"),
            ({"oversold_level": 50}, "oversold_level must be a number in"),
            ({"oversold_level": float("nan")}, "oversold_level must be a number in"),
            ({"oversold_level": "15"}, "oversold_level must be a number in"),
        ],
    )
    def test_invalid_parameters_raise(self, override, message):
        with pytest.raises(ValueError, match=message):
            TrendRSIReversalStrategy({"rsi_period": 3, "oversold_level": 15, **override})

    def test_defaults_are_the_documented_mid_grid_combo(self):
        assert TrendRSIReversalStrategy({}).parameters == {"rsi_period": 3, "oversold_level": 15}
        assert json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["parameters"] == {
            "rsi_period": 3,
            "oversold_level": 15,
        }

    @pytest.mark.parametrize("bad", [{"sma_length": 100}, {"rsi_period": 1}, {"oversold_level": 60}])
    def test_batch_raises_parameter_combination_error_naming_the_bad_combo(self, bad):
        ohlc = _ohlc(_trending_walk(300, seed=4))
        combos = [{"rsi_period": 3, "oversold_level": 15}, {"rsi_period": 3, "oversold_level": 15, **bad}]
        with pytest.raises(ParameterCombinationError) as exc_info:
            TrendRSIReversalStrategy(combos[0]).generate_signals_batch(ohlc, combos)
        assert exc_info.value.index == 1
        assert exc_info.value.params == combos[1]

    def test_declared_grid_is_the_approved_16_combo_grid(self):
        grid = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["optimization_grid"]
        assert grid == {"rsi_period": [2, 3, 4, 5], "oversold_level": [10, 15, 20, 25]}

    def test_sma_length_is_a_fixed_class_constant(self):
        assert TREND_SMA_LENGTH == 200
        assert TrendRSIReversalStrategy.TREND_SMA_LENGTH == 200


# int8 positions of the declared 16-combo grid on _digest_closes(), captured when the strategy
# was introduced (its rule is cross-checked against _reference_events above). Integer digests
# are portable (D-014); this pins the strategy's behaviour, including the shared RSI.
PINNED_GRID_POSITIONS_SHA256 = "25337ee2e9cd626c3532027259fc1ff9b06dcd236fe3df1ce8aeb3645bf81e8a"


def _digest_closes() -> np.ndarray:
    return _trending_walk(1500, seed=20240101)


class TestSharedRSI:
    def test_rsi_is_the_rsi_range_module_function_not_a_copy(self):
        assert trend_rsi_reversal_strategy.rolling_mean_rsi is rsi_range_strategy.rolling_mean_rsi
        assert not hasattr(trend_rsi_reversal_strategy, "_rolling_mean")

    @pytest.mark.parametrize("period", [2, 3, 4, 5])
    def test_strategy_rsi_equals_rolling_mean_rsi_exactly(self, period):
        prices = pd.Series(_trending_walk(800, seed=period), index=pd.date_range("2016-01-04", periods=800, freq="B"))
        local = TrendRSIReversalStrategy({"rsi_period": period})._calculate_rsi(prices, period)
        reference = rsi_range_strategy.rolling_mean_rsi(prices, period)
        assert local.index.equals(reference.index)
        assert np.array_equal(local.to_numpy(), reference.to_numpy(), equal_nan=True)

    def test_grid_positions_match_the_pinned_digest(self):
        combos = _declared_grid_combos()
        events = TrendRSIReversalStrategy(combos[0]).generate_signals_batch(_ohlc(_digest_closes()), combos)
        positions = events_to_positions(events, allow_long=True, allow_short=False).to_numpy(dtype=np.int8)
        assert hashlib.sha256(np.ascontiguousarray(positions).tobytes()).hexdigest() == PINNED_GRID_POSITIONS_SHA256


class TestPipelineDiscovery:
    def test_custom_strategy_loader_finds_the_strategy_with_its_config(self):
        loaded = [s for s in load_custom_strategies() if s["folder"].name == "trend_rsi_reversal"]
        assert len(loaded) == 1
        config = loaded[0]
        assert config["strategy_class"].__name__ == "TrendRSIReversalStrategy"
        assert config["optimization_grid"] == {"rsi_period": [2, 3, 4, 5], "oversold_level": [10, 15, 20, 25]}
        assert config["validation_config"]["symbol"] == "XOM"
        config["strategy_class"](config["parameters"])
