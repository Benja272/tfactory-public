"""P5 calibration study: empirical size of the block-re-placement monkey test.

Ground truth lives OUTSIDE the implementation being judged. Here it is N1 (IID
Gaussian log returns) combined with a strategy whose position layout is fixed
up front and never looks at the data: under that pairing the observed layout is
independent of the returns, the returns are exchangeable by construction, and
re-placing the layout's own blocks is therefore an EXACT permutation null. The
test must reject at its nominal level and no more (SC2).

Two further properties make the exactness argument airtight for this fixture:

* every gap is at least 2 bars, so no block ever touches either end of the
  window and the Contract A execution shift can never truncate an in-market
  bar out of one replicate but not another;
* every re-placement keeps the transition count identical, so the entry costs
  that `IN_MARKET_BARS` includes are the same constant in every column and
  cancel out of the comparison.

Granularity is measured on every replicate and asserted to be RECORDED on the
result object — and never to change a verdict. The escalation ladder that once
turned coarse granularity into NOT_VALIDATABLE was deleted with the D4 revision
of 2026-08-21 (SC9); this study is the standing evidence that it stayed deleted.

See openspec/changes/statistical-calibration-audit/tasks.md 5.3.
"""

from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from src.core.backtest import Backtester
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import MonkeyTestLayerConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.monkey_test_layer import MonkeyTestLayer
from src.core.validation.results.monkey_test_results import MonkeyPlacementResults, PlacementAlgorithm
from src.preprocessing import MetricType, OHLCData
from src.simulation.calibration.assertions import assert_size_contains_alpha
from src.simulation.calibration.granularity import measure_granularity
from src.simulation.calibration.null_generators import N1IIDGaussian
from src.simulation.calibration.report_types import GranularityResult, Verdict, is_asserting_generator
from src.simulation.calibration.tiers import CALIBRATION_FAST

pytestmark = pytest.mark.calibration_fast

_SEED = 20260823
_WINDOW_BARS = 150
"""Inside the project's real OOS window range (60-150 bars)."""
_WARMUP_BARS = 50
_N_BLOCKS = 10
_MIN_GAP = 2
_SIGMA = 0.01
_GENERATOR_ID = "N1"
_METHOD = "monkey_block_replacement_placement_null"


def _fixed_layout(n_bars: int, n_blocks: int, seed: int) -> NDArray[np.float64]:
    """A seeded random-entry position layout that never reads a price.

    Durations are drawn once; the leftover bars are spread across the
    ``n_blocks + 1`` gaps after every gap is given ``_MIN_GAP`` bars, so the
    window always starts and ends flat.
    """
    rng = np.random.default_rng(seed)
    durations = rng.integers(4, 12, size=n_blocks)
    directions = rng.choice([-1, 1], size=n_blocks)

    n_gaps = n_blocks + 1
    slack = n_bars - int(durations.sum()) - _MIN_GAP * n_gaps
    if slack < 0:
        raise ValueError(f"{n_blocks} blocks do not fit in {n_bars} bars with a {_MIN_GAP}-bar minimum gap")
    gaps = np.full(n_gaps, _MIN_GAP, dtype=int) + rng.multinomial(slack, np.full(n_gaps, 1.0 / n_gaps))

    positions = np.zeros(n_bars, dtype=float)
    cursor = int(gaps[0])
    for duration, direction, gap in zip(durations, directions, gaps[1:]):
        positions[cursor : cursor + int(duration)] = float(direction)
        cursor += int(duration) + int(gap)
    assert cursor == n_bars
    return positions


_LAYOUT = _fixed_layout(_WINDOW_BARS, _N_BLOCKS, _SEED)


class _FixedLayoutStrategy(Strategy):
    """Emits `_LAYOUT` verbatim — positions independent of the price path."""

    SIGNALS_ARE_EVENTS = False
    ALLOW_LONG = True
    ALLOW_SHORT = True

    def _validate_parameters(self) -> None:
        return None

    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        return self.generate_holding_signals(data).iloc[:, 0]

    def generate_holding_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        frame = data.data if isinstance(data, OHLCData) else data
        if len(frame) != _WINDOW_BARS:
            raise ValueError(f"fixed layout covers {_WINDOW_BARS} bars but got {len(frame)}")
        return pd.DataFrame({"strategy_0": _LAYOUT}, index=frame.index)


def _frame_from_log_returns(log_returns: NDArray[np.float64]) -> pd.DataFrame:
    """Price frame whose close-to-close log returns ARE ``log_returns``."""
    n = len(log_returns)
    prices = 100.0 * np.exp(np.cumsum(log_returns))
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.005,
            "Low": prices * 0.995,
            "Close": prices,
            "Volume": np.full(n, 1000),
        },
        index=dates,
    )


def _context_for(log_returns: NDArray[np.float64], seed: int) -> LayerExecutionContext:
    frame = _frame_from_log_returns(log_returns)
    ohlc = OHLCData(frame, symbol="N1", timeframe="1d", is_log_space=False)
    memory_cache: Dict[str, Any] = {"_optimization_cache": {0: {"best_params": {}}}}
    return LayerExecutionContext(
        data=ohlc,
        strategy_class=_FixedLayoutStrategy,
        optimizer=None,
        memory_cache=memory_cache,
        random_state=seed,
        data_boundaries={
            "insample_start": 0,
            "insample_end": _WARMUP_BARS,
            "oos_start": _WARMUP_BARS,
            "oos_end": _WARMUP_BARS + _WINDOW_BARS,
        },
        backtester_oos=Backtester(slippage=0.001, commission=0.001, commission_type="percentage"),
        backtester_insample=Backtester(slippage=0.001, commission=0.001, commission_type="percentage"),
    )


@pytest.fixture(scope="module")
def replicates() -> List[MonkeyPlacementResults]:
    """Run the PRODUCTION monkey layer over n_sim fresh N1 windows."""
    generator = N1IIDGaussian(sigma=_SIGMA)
    config = MonkeyTestLayerConfig(
        n_monkey_strategies=CALIBRATION_FAST.b,
        metric=MetricType.TOTAL_RETURN,
        alpha=CALIBRATION_FAST.alpha,
        use_oos_only=True,
        placement=PlacementAlgorithm.BLOCK_REPLACEMENT,
    )
    layer = MonkeyTestLayer()

    results: List[MonkeyPlacementResults] = []
    for replicate in range(CALIBRATION_FAST.n_sim):
        seed = _SEED + replicate
        sample = generator.generate(n_obs=_WARMUP_BARS + _WINDOW_BARS, n_series=1, seed=seed)
        results.append(layer._execute_layer(_context_for(sample.values[:, 0], seed), config))
    return results


def test_monkey_placement_null_size_contains_alpha(replicates):
    """SC2: nominal alpha lies inside the Clopper-Pearson interval of the
    measured rejection rate, at level 0.001, under an honest N1 null."""
    alpha = CALIBRATION_FAST.alpha
    n_sim = CALIBRATION_FAST.n_sim
    n_reject = sum(1 for result in replicates if result.recommendation == "PASS")

    assert is_asserting_generator(_GENERATOR_ID), (
        "N1 is exchangeable by construction and must license a raised size assertion (SC8)"
    )

    study = assert_size_contains_alpha(
        n_reject=n_reject,
        n_sim=n_sim,
        alpha=alpha,
        generator_id=_GENERATOR_ID,
        method=_METHOD,
        seed=_SEED,
        b=CALIBRATION_FAST.b,
    )

    assert study.verdict is Verdict.PASS
    assert study.asserted is True
    assert study.n_reject == n_reject
    assert study.measured_size == pytest.approx(n_reject / n_sim)
    assert study.ci_lower <= alpha <= study.ci_upper


def test_every_replicate_is_graded_never_degraded(replicates):
    """D4 revised: with 10 blocks, NOT_VALIDATABLE must never appear."""
    verdicts = {result.recommendation for result in replicates}
    assert verdicts <= {"PASS", "FAIL"}, f"unexpected verdicts under an honest null: {verdicts}"
    assert "FAIL" in verdicts, "every replicate rejected — the non-significant branch was never exercised"

    for result in replicates:
        assert result.n_blocks == _N_BLOCKS
        assert result.placement_algorithm is PlacementAlgorithm.BLOCK_REPLACEMENT


def test_granularity_is_measured_and_recorded_but_never_escalates(replicates):
    """SC9: the number is on the result object, and it changes no verdict."""
    for index, result in enumerate(replicates):
        assert isinstance(result.granularity, GranularityResult)
        assert result.granularity.b == CALIBRATION_FAST.b
        assert result.granularity.window_bars == _WINDOW_BARS - 1
        assert result.granularity.alpha == CALIBRATION_FAST.alpha

        # Recomputed independently from the recorded null: the field carries the
        # MEASURED granularity of this replicate's own null, not a canned value.
        recomputed = measure_granularity(
            criterion_values=np.asarray(result.null_statistics, dtype=float),
            window_bars=result.granularity.window_bars,
            b=CALIBRATION_FAST.b,
            alpha=CALIBRATION_FAST.alpha,
            generator_id=result.granularity.generator_id,
            seed=result.granularity.seed,
        )
        assert recomputed == result.granularity, f"replicate {index} recorded a granularity it did not measure"

    # No escalation path exists: the verdict is a pure function of p vs alpha,
    # whatever the measured granularity says.
    for result in replicates:
        expected = "PASS" if result.p_value < CALIBRATION_FAST.alpha else "FAIL"
        assert result.recommendation == expected, (
            f"verdict {result.recommendation} does not follow from p={result.p_value} at alpha="
            f"{CALIBRATION_FAST.alpha}; granularity resolves_alpha={result.granularity.resolves_alpha}"
        )


def test_p_values_respect_the_exact_floor_of_the_tier(replicates):
    """DG1: p is never 0.0 and never below 1/(B+1) at this tier."""
    floor = 1.0 / (CALIBRATION_FAST.b + 1)
    p_values = np.array([result.p_value for result in replicates])

    assert np.all(np.isfinite(p_values))
    assert p_values.min() >= floor
    assert p_values.max() <= 1.0
    for result in replicates:
        assert result.p_min == pytest.approx(floor)
        assert result.n_valid == CALIBRATION_FAST.b
        assert result.n_attempted == CALIBRATION_FAST.b
