"""Empirical size of the bar permutation test for a volume-conditioned rule,
MEASURED through the real engine (`MonteCarloEngine.generate_permutation_batch`).

The histories have no edge by construction (`coupled_volume_frame`: every bar's
gap and close move are independent mean-zero draws), but a bar's volume is
coupled to that bar's own range, as on real equities. The rule goes long for
the bar after a big-bodied bar on high relative volume, so its entry count
depends on the JOINT law of (bar, volume).

- With volume left in calendar order (the engine before this study existed)
  the conjunction is rarer in a replicate than in the observed series: the null
  holds fewer entries, is narrower than the observed statistic's own sampling
  distribution, and the test over-rejects. Measured with the engine as it
  stood before it carried the columns: 41/200 rejections at alpha = 0.05 on
  the full coupled study (2.2 null entries against 9.3 observed) and 14/80 on
  the reduced one; both intervals exclude alpha.
- With every non-OHLC column travelling under the intrabar index each replicate
  holds exactly the observed bars with their own feature values, the entry
  count is preserved, and the test holds its level.

Rejection rule and interval follow the calibration conventions: reject when
`p <= alpha` with an exact-level replicate count, and a size claim is "alpha
lies inside the Clopper-Pearson interval at level 0.001", never a tolerance on
the point estimate. The full study is marked `slow` + `calibration_fast`
(200 histories, B = 99); a reduced one (80 histories, B = 19) runs in the
default suite.
"""

import contextlib
import io
from typing import NamedTuple

import numpy as np
import pytest
from fixtures.volume_bars import VolumeBreakStrategy, featured_market, relative_volume

from src.core.strategies import Strategy
from src.preprocessing import OHLCData
from src.simulation.calibration.assertions import clopper_pearson_interval
from src.simulation.calibration.tiers import CALIBRATION_FAST
from src.simulation.monte_carlo_engine import MonteCarloEngine
from src.simulation.resampling import Alternative, resampling_p_value

_SEED = 20261010
_ALPHA = CALIBRATION_FAST.alpha
_INTERVAL_LEVEL = 0.001

_COUPLED_RULE = {"min_body": 0.02, "min_volume": 2.0, "volume_column": "rel_volume"}
"""On the strongly coupled histories below this fires on about 9 of 250 bars."""

_DRIFT_RULE = {"min_body": 0.008, "min_volume": 1.5, "volume_column": "rel_volume"}


class RecomputedVolumeBreakStrategy(VolumeBreakStrategy):
    """The same rule with the relative volume recomputed from raw `Volume`
    inside the strategy, on whatever frame it is handed (observed or
    permuted) instead of read from the precomputed column."""

    def generate_holding_signals(self, data):
        frame = self._ensure_ohlc_data(data).data.copy()
        frame["rel_volume"] = relative_volume(frame["Volume"])
        return super().generate_holding_signals(frame)


class SizeMeasurement(NamedTuple):
    n_reject: int
    n_sim: int
    mean_observed_entries: float
    mean_null_entries: float


class RuleOutcome(NamedTuple):
    total_return: float
    n_entries: int


def _rule_outcome(strategy: Strategy, market: OHLCData) -> RuleOutcome:
    """Total log return under Contract A (the position decided on bar t earns
    bar t+1's close-to-close return), at zero cost, and the number of held bars."""
    held = strategy.resolve_positions(market, allow_long=True, allow_short=False).to_numpy()
    log_close = market.to_log_space().data["Close"].to_numpy()
    return RuleOutcome(float(np.sum(held[:-1] * np.diff(log_close))), int(held.sum()))


def measure_volume_rule_size(
    strategy: Strategy,
    n_sim: int,
    n_permutations: int,
    n_bars: int,
    level_volatility: float,
    activity_volatility: float,
) -> SizeMeasurement:
    """One permutation test per no-edge history; counts rejections at `_ALPHA`."""
    engine = MonteCarloEngine(use_gpu=False)
    seeds = np.random.SeedSequence(_SEED).generate_state(2 * n_sim)
    n_reject = 0
    observed_entries = []
    null_entries = []
    for history in range(n_sim):
        observed = featured_market(
            n_bars,
            seed=int(seeds[2 * history]),
            level_volatility=level_volatility,
            activity_volatility=activity_volatility,
        )
        observed_outcome = _rule_outcome(strategy, observed)
        with contextlib.redirect_stdout(io.StringIO()):
            replicates = engine.generate_permutation_batch(
                observed, n_permutations=n_permutations, seed=int(seeds[2 * history + 1])
            )
        null_outcomes = [_rule_outcome(strategy, replicate) for replicate in replicates]
        p_value = resampling_p_value(
            observed_outcome.total_return,
            np.array([outcome.total_return for outcome in null_outcomes]),
            Alternative.GREATER,
        ).p_value
        n_reject += int(p_value <= _ALPHA)
        observed_entries.append(observed_outcome.n_entries)
        null_entries.extend(outcome.n_entries for outcome in null_outcomes)
    return SizeMeasurement(n_reject, n_sim, float(np.mean(observed_entries)), float(np.mean(null_entries)))


def _assert_interval_contains_alpha(measurement: SizeMeasurement, label: str) -> None:
    lower, upper = clopper_pearson_interval(measurement.n_reject, measurement.n_sim, confidence=1.0 - _INTERVAL_LEVEL)
    print(
        f"\n{label}: {measurement.n_reject}/{measurement.n_sim} rejected "
        f"(size {measurement.n_reject / measurement.n_sim:.4f}), Clopper-Pearson[{_INTERVAL_LEVEL}]="
        f"({lower:.4f}, {upper:.4f}), mean entries observed={measurement.mean_observed_entries:.2f} "
        f"null={measurement.mean_null_entries:.2f}"
    )
    assert lower <= _ALPHA <= upper, (
        f"{label}: measured size {measurement.n_reject}/{measurement.n_sim} has Clopper-Pearson interval "
        f"({lower:.4f}, {upper:.4f}) at level {_INTERVAL_LEVEL}, which excludes alpha={_ALPHA}"
    )


class TestVolumeRuleSizeReduced:
    """Default-suite version: 80 histories of 120 bars, B = 19 (exact level:
    0.05 * 20 = 1). Sized to detect the roughly fourfold inflation the
    calendar-order null produces on these histories, not a subtle one."""

    def test_precomputed_feature_holds_the_level(self):
        measurement = measure_volume_rule_size(
            VolumeBreakStrategy(_COUPLED_RULE),
            n_sim=80,
            n_permutations=19,
            n_bars=120,
            level_volatility=0.05,
            activity_volatility=0.6,
        )
        _assert_interval_contains_alpha(measurement, "reduced, precomputed rel_volume")
        assert measurement.mean_null_entries == pytest.approx(measurement.mean_observed_entries, abs=0.1)


@pytest.mark.calibration_fast
@pytest.mark.slow
class TestVolumeRuleSize:
    """`CALIBRATION_FAST`: 200 histories of 250 bars, B = 99."""

    def test_precomputed_feature_holds_the_level_on_coupled_histories(self):
        measurement = measure_volume_rule_size(
            VolumeBreakStrategy(_COUPLED_RULE),
            n_sim=CALIBRATION_FAST.n_sim,
            n_permutations=CALIBRATION_FAST.b,
            n_bars=250,
            level_volatility=0.05,
            activity_volatility=0.6,
        )
        _assert_interval_contains_alpha(measurement, "coupled, precomputed rel_volume")

    def test_precomputed_feature_holds_the_level_under_a_drifting_volume_level(self):
        measurement = measure_volume_rule_size(
            VolumeBreakStrategy(_DRIFT_RULE),
            n_sim=CALIBRATION_FAST.n_sim,
            n_permutations=CALIBRATION_FAST.b,
            n_bars=250,
            level_volatility=0.08,
            activity_volatility=0.25,
        )
        _assert_interval_contains_alpha(measurement, "drifting level, precomputed rel_volume")
        assert measurement.mean_null_entries == pytest.approx(measurement.mean_observed_entries, abs=0.1)

    def test_recomputed_ratio_changes_the_entry_count_under_a_drifting_volume_level(self):
        """Characterization, not a size claim: a ratio recomputed on the
        replicate is not the observed conditioning variable. Raw volume is not
        exchangeable here (its level drifts), so the honest-null rule licenses
        no pass/fail on the rejection rate; what is asserted is the mechanism,
        that the null no longer holds the observed number of entries.

        Measured on these histories: 15.3 observed entries against 16.9 in the
        null (+10%), 10/200 rejections. The shift is small here because the
        price condition filters most bars; on the ratio alone and on a longer
        window it is about twofold (`TestRelativeVolumeMustBePrecomputed`)."""
        measurement = measure_volume_rule_size(
            RecomputedVolumeBreakStrategy(_DRIFT_RULE),
            n_sim=CALIBRATION_FAST.n_sim,
            n_permutations=CALIBRATION_FAST.b,
            n_bars=250,
            level_volatility=0.08,
            activity_volatility=0.25,
        )
        lower, upper = clopper_pearson_interval(measurement.n_reject, measurement.n_sim, confidence=0.999)
        print(
            f"\ndrifting level, recomputed ratio: {measurement.n_reject}/{measurement.n_sim} rejected, "
            f"Clopper-Pearson[0.001]=({lower:.4f}, {upper:.4f}), mean entries "
            f"observed={measurement.mean_observed_entries:.2f} null={measurement.mean_null_entries:.2f}"
        )
        assert measurement.mean_null_entries > 1.05 * measurement.mean_observed_entries
