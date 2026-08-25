"""P5 calibration study: empirical size of the exposure-segment monkey test.

Ground truth lives OUTSIDE the implementation being judged. Here it is N1 (IID
Gaussian log returns) combined with a strategy whose position layout is fixed
up front and never looks at the data: under that pairing the observed layout is
independent of the returns, the returns are exchangeable by construction, and
re-placing the layout's own exposure segments is therefore an EXACT permutation
null. The test must reject at its nominal level and no more (SC2).

The fixture is deliberately chosen to sit ON the failure class the 2026-08-21
block formulation could not survive, rather than safely away from it:

* the layout STARTS in-market — a leading gap of 0, which the block
  formulation could permute into the middle of the window and use to merge two
  same-direction blocks;
* the pooled end budget is re-split every replicate, so replicates reaching a
  TRAILING gap of 0 are drawn routinely — the case where Contract A used to
  cost a replicate one in-market bar and one exit charge;
* one segment carries a DIRECT REVERSAL, so the fixture exercises the 2-unit
  junction whose cost the block formulation moved around between replicates.

Two properties keep the exactness argument airtight for this fixture, and both
now hold BY CONSTRUCTION rather than by fixture design:

* interior gaps are >= 1 by definition, so no re-placement can merge segments
  and every replicate carries the observed n_trades and duration multiset;
* every transition cost travels with its segment and the held series always
  ends flat, so total cost is `2 * n_trades` in every column and cancels out of
  the comparison.

The data stream and the placement stream are drawn from DISJOINT children of
one `SeedSequence`, so the null's randomness cannot be correlated with the
sample it is testing. Every child is spawned ONCE, at module scope, into a
fixed tuple the study indexes: `SeedSequence.spawn` MUTATES its parent's
`n_children_spawned`, so deriving seeds lazily made the sample a function of
how pytest happened to order the calls (full file vs `-k` selection vs xdist),
and the disjointness test then certified 200 seeds no study had ever used.

Two studies run at the same tier: one on TOTAL_RETURN (`IN_MARKET_BARS`) and
one on the PRODUCTION default ROMAD (`ALL_BARS`). A size study that only ever
exercises the criterion nobody configures certifies the wrong path.

Granularity is measured on every replicate and asserted to be RECORDED on the
result object — and never to change a verdict. The escalation ladder that once
turned coarse granularity into NOT_VALIDATABLE was deleted with the D4 revision
of 2026-08-21 (SC9); this study is the standing evidence that it stayed deleted.

See openspec/changes/statistical-calibration-audit/tasks.md 5.3.
"""

from typing import Any, Dict, List, Tuple, Union

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from src.core.backtest import Backtester
from src.core.return_series import ReturnSeriesKind
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import MonkeyTestLayerConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.monkey_test_layer import (
    RESERVED_TRAILING_FLAT_BARS,
    MonkeyTestLayer,
    extract_exposure_segments,
)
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
_N_SEGMENTS = 8
_SIGMA = 0.01
_GENERATOR_ID = "N1"
_METHOD = "monkey_segment_replacement_placement_null"

# `compute_log_returns()` drops the window's first bar; the layer then reserves
# the trailing decided bars that carry no layout in ANY column.
_LAYOUT_BARS = _WINDOW_BARS - 1 - RESERVED_TRAILING_FLAT_BARS

_N_SIM = CALIBRATION_FAST.n_sim

# One SeedSequence, two DISJOINT children (F4): the price paths and the
# placement null must not share a stream, or the null could inherit structure
# from the very sample it is testing.
_DATA_ROOT, _PLACEMENT_ROOT = np.random.SeedSequence(_SEED).spawn(2)


def _spawn_seeds(root: np.random.SeedSequence, n_replicates: int) -> Tuple[int, ...]:
    """Derive every child seed of one stream in a SINGLE spawn call.

    `SeedSequence.spawn` is a MUTATION: it advances the parent's
    `n_children_spawned` counter, so the k-th child depends on how many
    children were requested before it. Calling this function twice on the same
    root therefore yields two DIFFERENT tuples — which is exactly why it is
    called once, here, at module scope, and never from a test or a fixture.
    """
    return tuple(int(child.generate_state(1)[0]) for child in root.spawn(n_replicates))


# Spawned exactly once. Every consumer indexes these fixed tuples, so the seed
# a replicate uses does not depend on which tests ran, or in what order.
_DATA_SEEDS = _spawn_seeds(_DATA_ROOT, _N_SIM)
_PLACEMENT_SEEDS = _spawn_seeds(_PLACEMENT_ROOT, _N_SIM)


def _seed_for(seeds: Tuple[int, ...], replicate: int) -> int:
    """The seed one replicate of one stream uses. A pure lookup, by design."""
    return seeds[replicate]


def _fixed_layout(layout_bars: int, n_segments: int, seed: int) -> NDArray[np.float64]:
    """A seeded exposure layout that never reads a price.

    Starts IN-MARKET (leading gap 0), gives every interior gap at least one
    bar, puts a DIRECT REVERSAL inside one segment, and leaves the remaining
    slack as a trailing flat run — which becomes the pooled end budget the null
    re-splits between both ends.
    """
    rng = np.random.default_rng(seed)
    durations = rng.integers(6, 14, size=n_segments)
    directions = rng.choice([-1, 1], size=n_segments)

    n_interior = n_segments - 1
    interior_gaps = np.full(n_interior, 1, dtype=int) + rng.integers(0, 4, size=n_interior)
    # Pin one gap to the structural lower bound of 1: that is the tightest
    # spacing the null can ever produce, and the one a merge would consume.
    interior_gaps[0] = 1

    segments: List[NDArray[np.float64]] = []
    for index, (duration, direction) in enumerate(zip(durations, directions)):
        values = np.full(int(duration), float(direction))
        if index == 1:
            # A direct reversal INSIDE the segment: one unit, two trades, one
            # 2-cost junction that must travel with the unit.
            values[int(duration) // 2 :] = -float(direction)
        segments.append(values)

    body = int(sum(len(segment) for segment in segments)) + int(interior_gaps.sum())
    end_budget = layout_bars - body
    if end_budget < 1:
        raise ValueError(f"{n_segments} segments do not fit in {layout_bars} bars (need {body})")

    pieces: List[NDArray[np.float64]] = []
    for index, segment in enumerate(segments):
        pieces.append(segment)
        if index < n_interior:
            pieces.append(np.zeros(int(interior_gaps[index])))
    pieces.append(np.zeros(end_budget))
    layout = np.concatenate(pieces)
    assert layout.size == layout_bars
    return layout


_LAYOUT = _fixed_layout(_LAYOUT_BARS, _N_SEGMENTS, _SEED)
_DECOMPOSITION = extract_exposure_segments(_LAYOUT)

# The strategy emits positions over the whole OOS frame. Bar 0 is consumed by
# `compute_log_returns()` and the last RESERVED_TRAILING_FLAT_BARS decided bars
# carry no layout in any column, so the designed layout occupies bars 1.._LAYOUT_BARS.
_POSITIONS = np.zeros(_WINDOW_BARS, dtype=float)
_POSITIONS[1 : 1 + _LAYOUT_BARS] = _LAYOUT


class _FixedLayoutStrategy(Strategy):
    """Emits `_POSITIONS` verbatim — positions independent of the price path."""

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
        return pd.DataFrame({"strategy_0": _POSITIONS}, index=frame.index)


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


def _context_for(log_returns: NDArray[np.float64], placement_seed: int) -> LayerExecutionContext:
    frame = _frame_from_log_returns(log_returns)
    ohlc = OHLCData(frame, symbol="N1", timeframe="1d", is_log_space=False)
    memory_cache: Dict[str, Any] = {"_optimization_cache": {0: {"best_params": {}}}}
    return LayerExecutionContext(
        data=ohlc,
        strategy_class=_FixedLayoutStrategy,
        optimizer=None,
        memory_cache=memory_cache,
        random_state=placement_seed,
        data_boundaries={
            "insample_start": 0,
            "insample_end": _WARMUP_BARS,
            "oos_start": _WARMUP_BARS,
            "oos_end": _WARMUP_BARS + _WINDOW_BARS,
        },
        backtester_oos=Backtester(slippage=0.001, commission=0.001, commission_type="percentage"),
        backtester_insample=Backtester(slippage=0.001, commission=0.001, commission_type="percentage"),
    )


def _run_study(metric: MetricType) -> List[MonkeyPlacementResults]:
    """Run the PRODUCTION monkey layer over n_sim fresh N1 windows.

    Both studies consume the SAME fixed seed tuples, so they are two criteria
    measured on one set of N1 samples rather than two unrelated experiments.
    """
    generator = N1IIDGaussian(sigma=_SIGMA)
    config = MonkeyTestLayerConfig(
        n_monkey_strategies=CALIBRATION_FAST.b,
        metric=metric,
        alpha=CALIBRATION_FAST.alpha,
        use_oos_only=True,
        placement=PlacementAlgorithm.SEGMENT_REPLACEMENT,
    )
    layer = MonkeyTestLayer()

    results: List[MonkeyPlacementResults] = []
    for replicate in range(_N_SIM):
        sample = generator.generate(
            n_obs=_WARMUP_BARS + _WINDOW_BARS, n_series=1, seed=_seed_for(_DATA_SEEDS, replicate)
        )
        context = _context_for(sample.values[:, 0], _seed_for(_PLACEMENT_SEEDS, replicate))
        results.append(layer._execute_layer(context, config))
    return results


@pytest.fixture(scope="module")
def replicates() -> List[MonkeyPlacementResults]:
    """TOTAL_RETURN criterion — the `IN_MARKET_BARS` (exposure-time) family."""
    return _run_study(MetricType.TOTAL_RETURN)


@pytest.fixture(scope="module")
def romad_replicates() -> List[MonkeyPlacementResults]:
    """ROMAD criterion — the PRODUCTION default, on the `ALL_BARS` family.

    `MonkeyTestLayerConfig.metric` defaults to ROMAD, so this is the criterion
    real runs are graded on. It sits in a different RS4 family (calendar time,
    not exposure time) and is a RATIO whose denominator is a max drawdown, so
    its null distribution is nothing like TOTAL_RETURN's — the size claim has
    to be measured on it, not inherited.
    """
    return _run_study(MetricType.ROMAD)


def test_the_fixture_sits_on_the_failure_class_it_is_meant_to_exercise():
    """F4: leading gap 0, a reachable trailing gap of 0, and a direct reversal.

    A calibration study whose fixture avoids the failure class certifies
    nothing. The pre-fix study used a 2-bar minimum on EVERY gap, so the
    merge, the cost asymmetry and the Contract A truncation were all
    structurally out of reach of its 200 replicates.
    """
    assert _DECOMPOSITION.n_segments == _N_SEGMENTS
    assert _LAYOUT[0] != 0.0, "the layout must start in-market (leading gap 0)"
    assert _DECOMPOSITION.end_budget > 0, "a zero end budget would pin every replicate to the same two ends"
    assert min(_DECOMPOSITION.interior_gaps) == 1, "at least one interior gap must sit on its lower bound of 1"
    assert _DECOMPOSITION.n_reversals >= 1, "the fixture must carry at least one direct reversal"
    assert _DECOMPOSITION.n_trades > _DECOMPOSITION.n_segments, "a reversal must make trades outnumber segments"


def test_the_data_and_placement_streams_are_disjoint():
    """F4: the null's randomness is independent of the sample it tests.

    Asserted on the EXACT tuples `_run_study` indexes, not on a freshly
    derived pair — a disjointness proof about seeds the study never uses
    proves nothing about the study.
    """
    assert len(_DATA_SEEDS) == _N_SIM
    assert len(_PLACEMENT_SEEDS) == _N_SIM
    assert len(set(_DATA_SEEDS)) == _N_SIM
    assert len(set(_PLACEMENT_SEEDS)) == _N_SIM
    assert not set(_DATA_SEEDS) & set(_PLACEMENT_SEEDS)


def test_the_study_seeds_do_not_depend_on_execution_order():
    """The CRITICAL the round-2 judges found: `spawn` is a mutation.

    Reading the seed list twice must give the same list, and the accessor must
    be pure — otherwise running this file under `-k`, under xdist, or after a
    different test would silently draw a DIFFERENT sample than the one the
    size verdict was computed on.
    """
    first = [_seed_for(_DATA_SEEDS, replicate) for replicate in range(_N_SIM)]
    second = [_seed_for(_DATA_SEEDS, replicate) for replicate in range(_N_SIM)]
    assert first == second
    assert first == list(_DATA_SEEDS)
    assert _seed_for(_PLACEMENT_SEEDS, 7) == _seed_for(_PLACEMENT_SEEDS, 7)

    # ... and the reason the derivation had to move to module scope: spawning
    # twice from one root really does hand back different children.
    probe = np.random.SeedSequence(_SEED)
    assert _spawn_seeds(probe, 4) != _spawn_seeds(probe, 4), (
        "SeedSequence.spawn is expected to advance its parent; if it stopped doing so this test is obsolete"
    )


def test_monkey_placement_null_size_contains_alpha(replicates):
    """SC2: nominal alpha lies inside the Clopper-Pearson interval of the
    measured rejection rate, at level 0.001, under an honest N1 null."""
    alpha = CALIBRATION_FAST.alpha
    n_sim = _N_SIM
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


def test_default_romad_criterion_size_contains_alpha(romad_replicates):
    """SC2 on the PRODUCTION default criterion (round-2 finding 4).

    `MonkeyTestLayerConfig.metric` defaults to ROMAD, so this is the path real
    runs take. It is a different RS4 family (`ALL_BARS`) and a ratio statistic,
    so its size has to be measured rather than inherited from the
    TOTAL_RETURN study above.
    """
    alpha = CALIBRATION_FAST.alpha
    n_reject = sum(1 for result in romad_replicates if result.recommendation == "PASS")

    study = assert_size_contains_alpha(
        n_reject=n_reject,
        n_sim=_N_SIM,
        alpha=alpha,
        generator_id=_GENERATOR_ID,
        method=f"{_METHOD}_romad",
        seed=_SEED,
        b=CALIBRATION_FAST.b,
    )

    assert study.verdict is Verdict.PASS
    assert study.asserted is True
    assert study.ci_lower <= alpha <= study.ci_upper
    # The criterion really did run on the calendar-time series, and really did
    # stay deterministic (`use_permutations=False`) at 200 x 100 scored columns.
    for result in romad_replicates:
        assert result.series_kind is ReturnSeriesKind.ALL_BARS
        assert result.recommendation in ("PASS", "FAIL")
        assert np.isfinite(result.p_value)
        assert result.p_value >= 1.0 / (CALIBRATION_FAST.b + 1)


def test_every_replicate_is_graded_never_degraded(replicates):
    """D4 revised: with 8 segments, NOT_VALIDATABLE must never appear."""
    verdicts = {result.recommendation for result in replicates}
    assert verdicts <= {"PASS", "FAIL"}, f"unexpected verdicts under an honest null: {verdicts}"
    assert "FAIL" in verdicts, "every replicate rejected — the non-significant branch was never exercised"

    for result in replicates:
        assert result.n_segments == _N_SEGMENTS
        assert result.placement_algorithm is PlacementAlgorithm.SEGMENT_REPLACEMENT


def test_every_replicate_reports_the_observed_structure(replicates):
    """DG11 through the PRODUCTION path: the recorded structure never moves.

    `generate_placement_null` raises if any generated column re-extracts to a
    different structure, so 200 replicates x B=99 columns completing at all is
    itself the round-trip guard's evidence; these assertions pin the values it
    guarded.
    """
    for result in replicates:
        assert result.n_trades == _DECOMPOSITION.n_trades
        assert result.n_reversals == _DECOMPOSITION.n_reversals
        assert result.duration_multiset == _DECOMPOSITION.duration_multiset
        assert result.segment_multiset == _DECOMPOSITION.segment_multiset
        assert result.interior_gap_multiset == tuple(sorted(_DECOMPOSITION.interior_gaps))
        assert result.end_budget == _DECOMPOSITION.end_budget
        assert result.long_short_mix == _DECOMPOSITION.long_short_mix
        assert result.time_in_market_layout == pytest.approx(_DECOMPOSITION.time_in_market_layout)
        assert result.transition_cost_units == 2 * _DECOMPOSITION.n_trades
        assert result.layout_bars == _LAYOUT_BARS


def test_granularity_is_measured_and_recorded_but_never_escalates(replicates):
    """SC9: the number is on the result object, and it changes no verdict."""
    for index, result in enumerate(replicates):
        assert isinstance(result.granularity, GranularityResult)
        assert result.granularity.b == CALIBRATION_FAST.b
        assert result.granularity.window_bars == _LAYOUT_BARS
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
