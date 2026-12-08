"""monkey_test seeds every random strategy from random_state, seed 0 included.

``random_state + i if random_state else None`` treated seed 0 as "no seed", so seed 0 drew the
per-strategy signals from the global stream while every other seed derived one seed per strategy.
"""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.core.tester import _generate_advanced_random_signals, monkey_test
from src.preprocessing import MetricType

N_STRATEGIES = 4


def _prices(n: int = 120) -> pd.DataFrame:
    close = 100.0 * np.exp(np.cumsum(np.random.default_rng(5).normal(0.0, 0.01, n)))
    return pd.DataFrame(
        {"Open": close, "High": close * 1.002, "Low": close * 0.998, "Close": close, "Volume": 1e6},
        index=pd.bdate_range("2024-01-01", periods=n),
    )


@pytest.mark.parametrize("seed", [0, 7])
def test_each_random_strategy_gets_seed_plus_index(seed):
    with patch("src.core.tester._generate_advanced_random_signals", wraps=_generate_advanced_random_signals) as spy:
        monkey_test(
            strategy_func=lambda data: 0.1,
            data=_prices(),
            n_random_strategies=N_STRATEGIES,
            metric=MetricType.SHARPE_RATIO,
            random_state=seed,
        )
    seeds = [call.kwargs["random_state"] for call in spy.call_args_list]
    assert seeds == [seed + i for i in range(N_STRATEGIES)]
