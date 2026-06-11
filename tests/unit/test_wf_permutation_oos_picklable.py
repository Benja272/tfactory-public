"""Regression tests for Layer 4 (WF permutation) OOS-result construction.

Layer 4 rebuilds per-period OOS results from the in-memory cache before running
its permutation analysis. These objects end up inside ``WalkForwardResults`` which
is pickled by the persistent cache (``serialization.py`` -> ``pickle.dump``).

Historically the construction used an anonymous ``type("OOSResult", (), {...})()``
class. Pickle serializes instances *by reference* to their class' module/qualname,
so an anonymous class defined in a local scope is NOT importable on load and the
whole cache write/read crashes. These tests pin the invariant: the rebuilt OOS
results are real, importable ``OOSPeriodResult`` instances and the containing
``WalkForwardResults`` survives a pickle round-trip.
"""

import pickle

import numpy as np
import pytest

from src.core.result_types.tester_results import OOSPeriodResult
from src.core.validation.base.config_classes import WFPermutationLayerConfig
from src.core.validation.layers.wf_permutation_layer import WFPermutationLayer


@pytest.fixture
def cache_inputs():
    """Two-period optimization + OOS-returns cache as Layer 3 would leave it."""
    optimization_cache = {
        0: {
            "train_start": 0,
            "train_end": 100,
            "oos_start": 100,
            "oos_end": 130,
            "best_params": {"fast": 10, "slow": 30},
            "best_metric_value": 1.42,
        },
        1: {
            "train_start": 0,
            "train_end": 130,
            "oos_start": 130,
            "oos_end": 160,
            "best_params": {"fast": 12, "slow": 26},
            "best_metric_value": 0.91,
        },
    }
    oos_trade_returns_cache = {
        0: [0.01, -0.004, 0.006, 0.002],
        1: [],  # degenerate period: no trades -> oos_performance must be NaN
    }
    return optimization_cache, oos_trade_returns_cache


def test_build_oos_results_returns_real_dataclass(cache_inputs):
    optimization_cache, oos_trade_returns_cache = cache_inputs
    layer = WFPermutationLayer()
    config = WFPermutationLayerConfig()

    results = layer._build_oos_results_from_cache(optimization_cache, oos_trade_returns_cache, config)

    assert len(results) == 2
    for r in results:
        # Must be the real, importable dataclass, NOT an anonymous type() impostor.
        assert isinstance(r, OOSPeriodResult)
        assert type(r).__qualname__ == "OOSPeriodResult"


def test_build_oos_results_field_mapping(cache_inputs):
    optimization_cache, oos_trade_returns_cache = cache_inputs
    layer = WFPermutationLayer()
    config = WFPermutationLayerConfig()

    results = layer._build_oos_results_from_cache(optimization_cache, oos_trade_returns_cache, config)

    first = results[0]
    assert first.period == 1  # period_idx + 1
    assert first.train_start == 0
    assert first.train_end == 100
    assert first.oos_start == 100
    assert first.oos_end == 130
    assert first.train_size == 100  # train_end - train_start
    assert first.oos_size == 30  # oos_end - oos_start
    assert first.best_params == {"fast": 10, "slow": 30}
    assert first.train_performance == 1.42

    # Degenerate period with no cached trades -> NaN performance, not a crash.
    assert np.isnan(results[1].oos_performance)


def test_oos_results_survive_pickle_round_trip(cache_inputs):
    optimization_cache, oos_trade_returns_cache = cache_inputs
    layer = WFPermutationLayer()
    config = WFPermutationLayerConfig()

    results = layer._build_oos_results_from_cache(optimization_cache, oos_trade_returns_cache, config)

    # The actual regression guard: this is exactly what the persistent cache does
    # (serialization.py -> pickle.dump). The old anonymous type() class crashed here.
    restored = pickle.loads(pickle.dumps(results))

    assert len(restored) == 2
    assert isinstance(restored[0], OOSPeriodResult)
    assert restored[0].period == 1
