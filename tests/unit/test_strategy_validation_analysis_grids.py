"""
A.12/A.13: every optimization_grid declared for a strategy — the built-ins in
strategy_validation_analysis.py::get_default_strategies() and every custom
strategy under strategies/*/config/strategy_config.json — must run
generate_signals_batch for EVERY combo in its grid without raising, now that
Slice A (PEC1) makes per-combo failures loud instead of printing and
returning a zero column.

This is a pure regression guard: if it ever fails, the offending strategy's
grid contains a combo that is invalid for that strategy (fix the grid, per
task A.13), NOT a reason to reintroduce swallowing in the strategy code.
"""

from itertools import product
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import create_ohlc_data
from src.scripts.strategy_validation_analysis import (
    StrategyConfig,
    get_default_strategies,
    load_custom_strategies,
    resolve_param_grid,
)


def _make_price_ohlc(n: int = 400):
    """Long enough for every grid's largest window (RSI's 60-bar frequency
    lookback, MA's 75-bar slow window) with real up/down movement so every
    strategy's indicators compute cleanly."""
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    rng = np.random.RandomState(7)
    steps = rng.normal(0, 1.0, n)
    closes = 100.0 + np.cumsum(steps)
    closes = np.maximum(closes, 1.0)  # keep strictly positive for RSI/log-space safety
    frame = pd.DataFrame(
        {
            "Open": closes * 0.999,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": rng.randint(10000, 100000, n),
        },
        index=dates,
    )
    return create_ohlc_data(frame, "TEST", "1d", log_space=False)


def _param_combinations(param_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """Mirrors optimization.py::_generate_param_combinations's itertools.product
    over the grid dict's insertion order."""
    keys = param_grid.keys()
    values = param_grid.values()
    return [dict(zip(keys, v)) for v in product(*values)]


def _all_strategy_configs() -> List[StrategyConfig]:
    return get_default_strategies() + load_custom_strategies()


@pytest.fixture(scope="module")
def ohlc_data():
    return _make_price_ohlc()


@pytest.mark.parametrize("strategy_config", _all_strategy_configs(), ids=lambda c: c.name)
def test_every_declared_grid_combo_runs_without_raising(strategy_config, ohlc_data):
    strategy_class = strategy_config.strategy_class
    param_grid = resolve_param_grid(strategy_config)
    combos = _param_combinations(param_grid)
    assert len(combos) > 0, f"{strategy_config.name}'s grid produced zero combinations"

    seed_params = {**strategy_config.parameters, **combos[0]}
    strategy = strategy_class(seed_params)

    # Must not raise ParameterCombinationError (or anything else) for any combo.
    strategy.generate_signals_batch(ohlc_data, combos)
