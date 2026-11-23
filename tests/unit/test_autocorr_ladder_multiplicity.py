"""DG8 ladder multiplicity fix (task 4b.6b).

`AutocorrelationGate.evaluate` used to decide on the MINIMUM Ljung-Box p-value
across the 10 cumulative lags `acorr_ljungbox` returns. Taking a minimum over
10 statistics without any multiplicity correction is a maximum-selection rule,
and its false-positive rate on an EXCHANGEABLE series is far above the nominal
level it is compared against — the P4a calibration study measured 27 of 200
IID-Gaussian windows escalating at alpha=0.05 (WS.P4a-DG8).

The fix is a SINGLE Ljung-Box test at a prespecified lag `m`. LB at lag `m` is
already a joint test of "no autocorrelation at lags 1..m", so the joint
question the ladder asks is answered by one statistic; the minimum over the
cumulative ladder was pure multiplicity on top of it. Bonferroni over the 10
cumulative statistics was rejected as over-conservative — they are strongly
positively correlated by construction (each contains the previous one).

These are unit-level, seeded escalation-rate measurements at moderate `n_sim`,
not a calibration study: the assertion is that the rate on exchangeable data is
compatible with the nominal level, which the min-over-lags rule cannot satisfy.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.return_series import ReturnSeries, ReturnSeriesKind
from src.simulation.autocorr_detection import AutocorrelationGate, AutocorrTier

pytestmark = pytest.mark.fast

_ALPHA = 0.05
_N_SIM = 400
"""Enough draws that a 15-25% escalation rate is separated from 5% by many
standard errors (SE at the nominal rate is sqrt(.05*.95/400) = 0.011)."""
_N_OBS = 120
"""Inside the project's real OOS window range (60-150 bars)."""


def _series(values: np.ndarray) -> ReturnSeries:
    return ReturnSeries(
        kind=ReturnSeriesKind.IN_MARKET_BARS,
        values=np.asarray(values, dtype=np.float64),
        index=pd.RangeIndex(len(values)),
        time_in_market=1.0,
        valid=np.ones(len(values), dtype=bool),
    )


def _escalation_rate(n_obs: int, n_sim: int, seed: int) -> tuple:
    """Fraction of IID-Gaussian series the ladder does NOT let proceed.

    Under exchangeability the correct decision is PROCEED for every draw except
    a nominal `alpha` share, so anything the ladder sends to ESCALATE_BLOCK or
    NOT_VALIDATABLE is a false positive of the Ljung-Box decision rule.
    """
    rng = np.random.default_rng(seed)
    escalated = 0
    tiers: dict = {}
    for _ in range(n_sim):
        decision = AutocorrelationGate.evaluate(_series(rng.normal(0.0, 0.01, n_obs)), significance_level=_ALPHA)
        tiers[decision.tier] = tiers.get(decision.tier, 0) + 1
        if decision.tier is not AutocorrTier.PROCEED:
            escalated += 1
    return escalated / n_sim, tiers


class TestLadderMultiplicity:
    """4b.6b: one prespecified Ljung-Box lag, not the minimum over ten."""

    def test_escalation_rate_on_exchangeable_data_is_nominal(self):
        """The ladder's false-positive rate must sit at alpha, not 3-5x alpha.

        The bound is 2.5x alpha rather than a tight interval: a single
        Ljung-Box test is asymptotic, so its finite-sample level at n=120 is
        near but not exactly 0.05. The defect being fixed produced 15-25%,
        which is far outside any reasonable finite-sample slack.
        """
        rate, tiers = _escalation_rate(_N_OBS, _N_SIM, seed=20260827)
        print(
            f"\n   ladder escalation rate on IID Gaussian (n_obs={_N_OBS}, n_sim={_N_SIM}, "
            f"alpha={_ALPHA}): {rate:.4f}\n"
            f"   tiers: { ({t.value: c for t, c in tiers.items()}) }"
        )
        assert rate <= 2.5 * _ALPHA, (
            f"the ladder escalated {rate:.1%} of exchangeable series at a nominal {_ALPHA:.0%} — "
            "the decision rule is selecting a maximum over lags instead of running one "
            "prespecified joint test"
        )

    def test_decision_reports_the_single_prespecified_lag(self):
        """The lag the decision was taken at travels ON the decision.

        A reader cannot check a Ljung-Box p-value without knowing how many lags
        it covers, and the whole point of the fix is that the lag is CHOSEN IN
        ADVANCE rather than selected from the data.
        """
        rng = np.random.default_rng(11)
        decision = AutocorrelationGate.evaluate(_series(rng.normal(0.0, 0.01, _N_OBS)), significance_level=_ALPHA)
        assert decision.ljung_box_lag == AutocorrelationGate.prespecified_lag(_N_OBS)
        assert decision.ljung_box_lag == min(10, _N_OBS // 5)

    def test_prespecified_lag_follows_the_standard_rule(self):
        """m = min(10, n // 5): the textbook rule, capped at the historic 10."""
        assert AutocorrelationGate.prespecified_lag(120) == 10
        assert AutocorrelationGate.prespecified_lag(40) == 8
        assert AutocorrelationGate.prespecified_lag(15) == 3

    def test_insufficient_observations_minimum_is_intact(self):
        """The ladder still refuses a series below its testable minimum.

        The multiplicity fix must not widen what the ladder is willing to test:
        a series shorter than `MIN_TESTABLE_LENGTH` still yields a typed
        NOT_VALIDATABLE decision with no Ljung-Box numbers at all, and never
        raises.
        """
        rng = np.random.default_rng(3)
        short = _series(rng.normal(0.0, 0.01, AutocorrelationGate.MIN_TESTABLE_LENGTH - 1))
        decision = AutocorrelationGate.evaluate(short, significance_level=_ALPHA)
        assert decision.tier is AutocorrTier.NOT_VALIDATABLE
        assert decision.ljung_box_p_value is None
        assert decision.ljung_box_statistic is None
        assert decision.ljung_box_lag is None
        assert decision.is_significant is None

    def test_moderate_autocorrelation_is_detected_at_a_realistic_window_length(self):
        """rho=0.5 is the case a single-lag test could plausibly have lost.

        The near-unit-root draw below is easy for any rule. Power is only
        EVIDENCE when it is measured where the alternative is not overwhelming,
        so this is a moderate AR(1) at the top of the project's OOS window range
        (150 bars), where the prespecified lag is the same m=10.
        """
        rng = np.random.default_rng(2026)
        n_obs = 150
        values = np.zeros(n_obs)
        for i in range(1, n_obs):
            values[i] = 0.5 * values[i - 1] + rng.normal(0.0, 0.01)
        decision = AutocorrelationGate.evaluate(_series(values), significance_level=_ALPHA)

        assert decision.tier is not AutocorrTier.PROCEED, (
            "a rho=0.5 AR(1) was permuted plainly — the single-lag rule lost the power the ladder exists for"
        )
        assert decision.is_significant is True

    def test_a_moving_average_process_is_detected(self):
        """MA(1): serial structure at lag 1 ONLY.

        An AR process leaks into every lag, so a joint test at m=10 sees it many
        times over. An MA(1) puts all of its dependence in the first
        autocorrelation and the remaining nine contribute noise to the same
        statistic — the hardest shape for a single prespecified-lag Ljung-Box,
        and therefore the one worth asserting.
        """
        rng = np.random.default_rng(4242)
        n_obs = 150
        noise = rng.normal(0.0, 0.01, n_obs + 1)
        values = noise[1:] + 0.9 * noise[:-1]
        decision = AutocorrelationGate.evaluate(_series(values), significance_level=_ALPHA)

        assert decision.tier is not AutocorrTier.PROCEED, (
            "an MA(1) with theta=0.9 was permuted plainly — plain permutation is illegal on it"
        )
        assert decision.is_significant is True

    def test_strong_autocorrelation_is_still_detected(self):
        """The fix must not cost the ladder its power.

        A near-unit-root AR(1) is exactly what the ladder exists to catch, and
        one prespecified joint test at lag m sees it as clearly as the minimum
        over ten did.
        """
        rng = np.random.default_rng(7)
        values = np.zeros(_N_OBS)
        for i in range(1, _N_OBS):
            values[i] = 0.85 * values[i - 1] + rng.normal(0.0, 0.01)
        decision = AutocorrelationGate.evaluate(_series(values), significance_level=_ALPHA)
        assert decision.tier is not AutocorrTier.PROCEED
        assert decision.is_significant is True
