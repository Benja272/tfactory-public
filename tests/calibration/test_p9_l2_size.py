"""P9 calibration study: empirical size of Layer 2 (in-sample permutation
test) under an honest N1 (IID Gaussian log returns) null, with the DG17
search-procedure/budget mirroring fix in place.

Ground truth lives OUTSIDE the implementation being judged: N1 log returns
carry no genuine tradeable structure, so any positive in-sample result Layer
2 reports "significant" is, by construction, a false positive. Under N1, the
permutation null is exact by exchangeability regardless of which search a
replicate mirrors, so a raised size assertion is licensed (SC8/SC2).

The optimizer plugged into `context.optimizer` deliberately does NOT go
through the production `StrategyOptimizer` (real vectorized backtester +
`ProcessPoolExecutor`). `_AlternatingWindowOptimizer` below runs a small,
genuinely DATA-DEPENDENT grid search directly on the run's own log returns —
same search-induced selection-bias phenomenon DG17 exists to mirror
correctly, at a cost of microseconds per call instead of the
multiprocessing-dispatch overhead a 99-replicate x 200-simulation study would
otherwise pay (measured ~0.3s/simulation with `StrategyOptimizer`, i.e. ~60s
total — at the CALIBRATION_FAST wall-clock ceiling before accounting for CI
variance). What P9 owns and this study calibrates is `permutation_layer.py`'s
statistical logic, not any particular `BaseOptimizer` subclass's — the layer
must be correct for ANY optimizer plugged into `context.optimizer`, which is
exactly DG17's point. `_AlternatingWindowOptimizer.optimize(self, data)` also
takes no `min_trades_for_metric` kwarg, the same Bayesian-shaped signature
`tests/unit/test_l2_replicate_fidelity.py` exercises directly — so this study
additionally re-proves DG17's crash-avoidance fix under 200 independent
real runs of the production layer, not just one controlled unit test.

See openspec/changes/statistical-calibration-audit/tasks.md 9.3.
"""

import math
from typing import NamedTuple, Tuple

import numpy as np
import pandas as pd
import pytest

from src.core.optimization import BaseOptimizer
from src.core.result_types.optimization_results import OptimizationResult
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import PermutationLayerConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.permutation_layer import PermutationLayer
from src.core.validation.results.permutation_results import PermutationFidelityResults
from src.preprocessing import MetricType, OHLCData
from src.simulation.calibration.assertions import assert_size_contains_alpha
from src.simulation.calibration.null_generators import N1IIDGaussian
from src.simulation.calibration.report_types import Verdict, is_asserting_generator
from src.simulation.calibration.tiers import CALIBRATION_FAST

pytestmark = pytest.mark.calibration_fast

_SEED = 20260901
_WINDOW_BARS = 120
"""Inside the project's real in-sample window range (P5 used 60-150)."""
_SIGMA = 0.01
_GENERATOR_ID = "N1"
_METHOD = "l2_mirrored_search_permutation_null"
_WINDOWS: Tuple[int, ...] = (3, 5, 8, 12)

_N_SIM = CALIBRATION_FAST.n_sim

# One SeedSequence, two DISJOINT children (F4 convention, see
# tests/calibration/test_p5_monkey_size.py): the price path and the
# permutation-null randomness must not share a stream. Spawned ONCE, at
# module scope — `SeedSequence.spawn` mutates its parent's counter, so
# spawning lazily would make the sample depend on execution/collection order.
_DATA_ROOT, _PERMUTATION_ROOT = np.random.SeedSequence(_SEED).spawn(2)


def _spawn_seeds(root: np.random.SeedSequence, n_replicates: int) -> Tuple[int, ...]:
    return tuple(int(child.generate_state(1)[0]) for child in root.spawn(n_replicates))


_DATA_SEEDS = _spawn_seeds(_DATA_ROOT, _N_SIM)
_PERMUTATION_SEEDS = _spawn_seeds(_PERMUTATION_ROOT, _N_SIM)


class _DummyStrategy(Strategy):
    """Never actually invoked — `_AlternatingWindowOptimizer` searches
    directly over log returns; only the class object is needed to satisfy
    `BaseOptimizer.__init__`'s `issubclass` check."""

    def _validate_parameters(self) -> None:
        return None

    def generate_signals(self, data):
        raise NotImplementedError


class _AlternatingWindowOptimizer(BaseOptimizer):
    """See the module docstring for why this replaces `StrategyOptimizer`
    here. `optimize(self, data)` takes no extra kwargs (mirrors the
    Bayesian-shaped signature DG17's fix must not crash on)."""

    def __init__(self, backtester, random_state: int = 0):
        super().__init__(_DummyStrategy, backtester, MetricType.SHARPE_RATIO, random_state)

    def get_id(self) -> str:
        return "alternating_window_calibration_v1"

    def optimize(self, data: OHLCData) -> OptimizationResult:
        log_returns = data.compute_log_returns().to_numpy(dtype=float)
        n = log_returns.size
        index = np.arange(n)

        best_value = -np.inf
        best_positions = None
        for window in _WINDOWS:
            positions = np.where((index // window) % 2 == 0, 1.0, 0.0)
            in_market_returns = (positions * log_returns)[positions > 0]
            if in_market_returns.size < 2:
                continue
            std = float(np.std(in_market_returns, ddof=1))
            if std <= 0:
                continue
            value = float(np.mean(in_market_returns) / std)
            if value > best_value:
                best_value = value
                best_positions = positions

        if best_positions is None:
            return OptimizationResult(
                best_params={},
                best_metric_value=-np.inf,
                best_signals=None,
                best_backtest_result=None,
                best_strategy_returns=None,
                optimization_success=False,
                n_evaluations=len(_WINDOWS),
                objective_metric="sharpe_ratio",
                error="every window produced a degenerate (std<=0 or <2 in-market bars) score",
            )
        return OptimizationResult(
            best_params={},
            best_metric_value=best_value,
            best_signals=pd.Series(best_positions, index=data.data.index[-n:]),
            best_backtest_result=None,
            best_strategy_returns=None,
            optimization_success=True,
            n_evaluations=len(_WINDOWS),
            objective_metric="sharpe_ratio",
        )


def _frame_from_log_returns(log_returns: np.ndarray) -> pd.DataFrame:
    """Price frame whose close-to-close log returns ARE `log_returns`."""
    n = len(log_returns)
    prices = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(log_returns)]))
    dates = pd.date_range("2022-01-01", periods=n + 1, freq="D")
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.005,
            "Low": prices * 0.995,
            "Close": prices,
            "Volume": np.full(n + 1, 1000.0),
        },
        index=dates,
    )


class _FakeLayer1Result(NamedTuple):
    """The two attributes `permutation_layer.py` reads off Layer 1's cached
    result, built directly from `_AlternatingWindowOptimizer.optimize()`
    rather than through `OptimizationLayer` (out of P9's manifest this wave,
    and it unconditionally passes `min_trades_for_metric` to `optimize()` —
    the SAME DG17-shaped gap Layer 2 had, just not this phase's file to fix).
    """

    best_performance: float
    best_n_trades: int
    optimization_result: OptimizationResult


def _context_for(log_returns: np.ndarray, permutation_seed: int) -> LayerExecutionContext:
    frame = _frame_from_log_returns(log_returns)
    ohlc = OHLCData(frame, symbol="N1", timeframe="1d", is_log_space=False)
    optimizer = _AlternatingWindowOptimizer(backtester=None, random_state=permutation_seed)
    return LayerExecutionContext(
        data=ohlc,
        strategy_class=_DummyStrategy,
        optimizer=optimizer,
        memory_cache={},
        random_state=permutation_seed,
        data_boundaries={
            "insample_start": 0,
            "insample_end": len(frame),
            "oos_start": 0,
            "oos_end": len(frame),
        },
    )


def _run_study() -> list:
    """Run the PRODUCTION Layer 2 (`PermutationLayer._execute_layer`) over
    n_sim fresh N1 windows, each seeded with its own original run."""
    generator = N1IIDGaussian(sigma=_SIGMA)
    perm_layer = PermutationLayer()
    perm_config = PermutationLayerConfig(n_permutations=CALIBRATION_FAST.b, alpha=CALIBRATION_FAST.alpha)

    results = []
    for replicate in range(_N_SIM):
        sample = generator.generate(n_obs=_WINDOW_BARS, n_series=1, seed=_DATA_SEEDS[replicate])
        context = _context_for(sample.values[:, 0], _PERMUTATION_SEEDS[replicate])
        original_result = context.optimizer.optimize(context.get_insample_data())
        original_long_bars = (
            int((original_result.best_signals > 0).sum()) if original_result.best_signals is not None else 0
        )
        context.memory_cache["layer_1_optimization"] = _FakeLayer1Result(
            best_performance=original_result.best_metric_value,
            best_n_trades=original_long_bars,
            optimization_result=original_result,
        )
        results.append(perm_layer._execute_layer(context, config=perm_config))
    return results


@pytest.fixture(scope="module")
def replicates() -> list:
    return _run_study()


def test_the_data_and_permutation_streams_are_disjoint():
    assert len(_DATA_SEEDS) == _N_SIM
    assert len(_PERMUTATION_SEEDS) == _N_SIM
    assert len(set(_DATA_SEEDS)) == _N_SIM
    assert len(set(_PERMUTATION_SEEDS)) == _N_SIM
    assert not set(_DATA_SEEDS) & set(_PERMUTATION_SEEDS)


def test_l2_permutation_size_contains_alpha(replicates):
    """SC2: nominal alpha lies inside the Clopper-Pearson interval of the
    measured rejection rate, at level 0.001, under an honest N1 null, with
    the DG17-fixed replicate search actually mirroring the original run."""
    alpha = CALIBRATION_FAST.alpha
    n_reject = sum(1 for result in replicates if result.recommendation == "PASS")

    assert is_asserting_generator(_GENERATOR_ID), "N1 is exchangeable by construction and must license SC8"

    study = assert_size_contains_alpha(
        n_reject=n_reject,
        n_sim=_N_SIM,
        alpha=alpha,
        generator_id=_GENERATOR_ID,
        method=_METHOD,
        seed=_SEED,
        b=CALIBRATION_FAST.b,
    )

    assert study.verdict is Verdict.PASS
    assert study.asserted is True
    assert study.n_reject == n_reject
    assert study.measured_size == pytest.approx(n_reject / _N_SIM)
    assert study.ci_lower <= alpha <= study.ci_upper


def test_replicates_are_graded_not_silently_swallowed(replicates):
    """Before DG17's fix, a Bayesian-shaped optimizer's replicates all
    crashed silently and the layer reported NOT_VALIDATABLE. Under the fix,
    an honest N1 null with a real (if minimal) data-dependent search must
    mostly resolve to PASS/FAIL, not degrade."""
    verdicts = {result.recommendation for result in replicates}
    assert verdicts <= {"PASS", "FAIL", "NOT_VALIDATABLE"}
    not_validatable = sum(1 for result in replicates if result.recommendation == "NOT_VALIDATABLE")
    assert not_validatable / _N_SIM < 0.05, (
        f"{not_validatable}/{_N_SIM} replicates were NOT_VALIDATABLE — the search may not be running"
    )


def test_search_procedure_and_budget_are_mirrored_on_every_replicate(replicates):
    """DG17: every result reports the SAME optimizer class and the SAME
    evaluation budget the original run used — the fixed grid size, not a
    value invented by Layer 2."""
    for result in replicates:
        assert isinstance(result, PermutationFidelityResults)
        assert result.search_procedure == "_AlternatingWindowOptimizer"
        assert result.search_budget == len(_WINDOWS)
        assert result.compound_null_declaration != ""


def test_m5_decomposition_sums_to_total_when_computed(replicates):
    """DG18/M5: whenever the decomposition was computed (non-degenerate
    null, original signals available), it sums back to the observed
    statistic exactly, by construction."""
    computed = 0
    for result in replicates:
        if math.isnan(result.trend):
            continue
        computed += 1
        assert result.trend + result.training_bias + result.skill == pytest.approx(result.test_statistic, abs=1e-9)
        assert result.decomposition_definition != ""
    assert computed > 0, "no replicate computed a decomposition — the fixture may be too degenerate to be informative"


def test_p_values_respect_the_exact_floor_of_the_tier(replicates):
    """DG1: a graded verdict's p-value is never 0.0 and never below 1/(B+1)."""
    floor = 1.0 / (CALIBRATION_FAST.b + 1)
    for result in replicates:
        if result.recommendation == "NOT_VALIDATABLE":
            assert math.isnan(result.p_value)
            continue
        assert np.isfinite(result.p_value)
        assert result.p_value >= floor - 1e-12
        assert result.p_value <= 1.0
