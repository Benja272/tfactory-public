"""
Statistical Validation Module - Phase 7.2

Statistical validation for regime persistence analysis using Phase 6 simulation framework.
Leverages existing BootstrapEngine and MultipleTestingController.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.core.cache.algo_registry import register_algo_token

# Import OHLCData from src.preprocessing
from src.preprocessing import OHLCData

# Use Phase 6 simulation module components instead of reimplementing
from src.simulation import BootstrapEngine, MultipleTestingController

# Import RegimeAnalysisResult for direct integration
from .regime_detection import RegimeAnalysisResult

# P8 token: bumped whenever the closed-form sojourn null's algorithm changes
# in a way that would change a cached statistic computed from it (D3, EC4).
# geometric_v1 -> geometric_v2 (2026-08-22): the MLE fallback is now
# Laplace-smoothed and p_ii is clamped off the degenerate boundaries, so the
# same inputs produce different p-values than v1 did.
register_algo_token("sojourn_null", "geometric_v2")


class PIISource(Enum):
    """Provenance of the p_ii parameter used by the sojourn null (D7).

    HMM_TRANSITION_MATRIX is preferred: p_ii comes from the fitted HMM's own
    transition-matrix diagonal, estimated from the full state path. MLE_FALLBACK
    fits p_ii to the SAME historical durations that produced the observed
    duration under test -- circular and anti-conservative, licensed only as an
    explicitly recorded fallback when no fitted model is available. The fallback
    estimator is Laplace-smoothed (see ``_mle_p_ii_from_durations``) so it can
    never return a degenerate 0.0.
    """

    HMM_TRANSITION_MATRIX = "hmm_transition_matrix"
    MLE_FALLBACK = "mle_fallback"


class SojournVerdict(Enum):
    """Outcome of the sojourn-null significance test."""

    SIGNIFICANT = "significant"
    NOT_SIGNIFICANT = "not_significant"


class PIIClamp(Enum):
    """Whether the p_ii handed to the null had to be pulled off a degenerate boundary.

    A fitted HMM can produce a transition-matrix diagonal of exactly 1.0 (a
    near-absorbing state) or exactly 0.0 (a state that never repeats). Both
    break the closed-form null: p_ii=1.0 is not a proper geometric sojourn at
    all, and p_ii=0.0 makes S(d) == 0.0 EXACTLY for every d > 1 -- the
    mechanical-zero defect DG13/registry item 14 exists to remove. The null
    therefore clamps into [eps, 1-eps] and records which boundary was hit, so a
    degraded number is never mistaken for a measured one.
    """

    NONE = "none"
    CLAMPED_TO_FLOOR = "clamped_to_floor"
    CLAMPED_TO_CEILING = "clamped_to_ceiling"


class GatingStatistic(Enum):
    """Which survival number drives the significance verdict.

    ``SojournNullResult`` reports two numbers: the single-regime survival and
    the selection-adjusted max-of-n context number. Exactly ONE of them is the
    gate (``PersistenceTestResult.p_value`` / ``.is_significant``, and the
    Benjamini-Hochberg input in ``validate_multiple_indicators``); the other is
    reported context. Stating the gate on the result keeps calibration studies
    honest -- a size study that measures the non-gating statistic proves nothing
    about the decision the library actually makes.
    """

    SINGLE_SURVIVAL = "single_survival"
    MAX_OF_N_SURVIVAL = "max_of_n_survival"


# The gate is the single-regime survival: the question the caller asks is "is
# THIS regime unusually long", and the max-of-n number answers a different,
# multiplicity-adjusted question that is reported alongside it as context.
_GATING_STATISTIC = GatingStatistic.SINGLE_SURVIVAL

# Distance from the degenerate boundaries {0, 1} that p_ii is clamped into. At
# the ceiling this makes a near-absorbing state degrade to S(d) -> 1 (persisting
# is unsurprising when the state barely ever leaves) instead of raising; at the
# floor it keeps S(d) strictly positive so no p-value is ever mechanically 0.
_P_II_EPSILON = 1e-9


def clamp_p_ii(p_ii: float) -> Tuple[float, PIIClamp]:
    """Pull a probability off the degenerate boundaries, reporting whether it moved.

    Accepts the closed interval [0, 1] -- both endpoints are legitimate outputs
    of a fitted transition matrix -- and returns a value in
    [eps, 1-eps] together with the ``PIIClamp`` that records the move. Values
    outside [0, 1] and non-finite values are contract violations, not degenerate
    estimates, and still raise.
    """
    value = float(p_ii)
    if not np.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"p_ii must be a finite probability in [0, 1], got {p_ii}")
    if value <= _P_II_EPSILON:
        return _P_II_EPSILON, PIIClamp.CLAMPED_TO_FLOOR
    if value >= 1.0 - _P_II_EPSILON:
        return 1.0 - _P_II_EPSILON, PIIClamp.CLAMPED_TO_CEILING
    return value, PIIClamp.NONE


def select_gating_value(statistic: GatingStatistic, single_survival: float, max_of_n: float) -> float:
    """Return the survival number that ``statistic`` designates as the gate."""
    if statistic is GatingStatistic.SINGLE_SURVIVAL:
        return single_survival
    return max_of_n


def geometric_survival(d: int, p_ii: float) -> float:
    """Closed-form survival of a geometric sojourn: P(duration >= d).

    Convention: a Markov chain's sojourn in a state with self-transition
    probability ``p_ii`` has duration D on support {1, 2, 3, ...} with
    P(D = d) = (1 - p_ii) * p_ii ** (d - 1) (the chain leaves the state on
    each step independently with probability 1 - p_ii). Its survival function
    is therefore P(D >= d) = p_ii ** (d - 1): exactly 1.0 at d=1 (a spell
    always lasts at least one bar) and, for any p_ii > 0, strictly positive for
    every finite d -- so an unprecedented duration is always graded, never
    mechanically zeroed (DG13).

    The p_ii > 0 condition is guaranteed BY CONSTRUCTION on every path that
    reaches this function through ``RegimeValidator.test_current_persistence``:
    ``clamp_p_ii`` floors p_ii at ``_P_II_EPSILON``, and the MLE fallback is
    Laplace-smoothed. The degenerate p_ii == 0.0 case is still accepted here
    because it is mathematically correct in isolation -- a state with zero
    continuation probability genuinely cannot last two bars, so S(d > 1) = 0 is
    a true statement about that chain rather than an artefact of the estimator.
    """
    if d < 1:
        raise ValueError(f"d must be >= 1 (a spell lasts at least one bar), got {d}")
    if not (0.0 <= p_ii < 1.0):
        raise ValueError(f"p_ii must be in [0, 1) for a proper (non-degenerate) geometric sojourn, got {p_ii}")
    return float(p_ii ** (d - 1))


def max_of_n_survival(d: int, p_ii: float, n: int) -> float:
    """Closed-form survival of the max of n iid geometric sojourns: P(max(D_1..D_n) >= d).

    P(max >= d) = 1 - P(all n < d) = 1 - (1 - S(d)) ** n, where S is
    ``geometric_survival``. This is the selection-adjusted context number: if
    n regimes were available to look at, seeing one at least as long as d is
    far less surprising than seeing a SINGLE regime that long (DG13
    "Selection context accompanies the number").
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    survival = geometric_survival(d, p_ii)
    return float(1.0 - (1.0 - survival) ** n)


@dataclass(frozen=True)
class SojournNullResult:
    """Closed-form geometric sojourn null result (DG13).

    Replaces the bootstrap-of-max path: ``single_survival`` is the primary,
    always-graded number (P(D >= current_duration) under the geometric null);
    ``max_of_n_survival`` is the selection-adjusted context number reported
    alongside it (P(max of ``n_spells`` draws >= current_duration)).

    ``gating_statistic`` names which of the two actually drove ``verdict``, and
    ``p_ii_raw`` / ``pii_clamp`` preserve the estimate as it arrived plus any
    move off a degenerate boundary, so a degraded input is always visible.
    """

    current_duration: int
    p_ii: float
    p_ii_raw: float
    pii_source: PIISource
    pii_clamp: PIIClamp
    n_spells: int
    single_survival: float
    max_of_n_survival: float
    alpha: float
    gating_statistic: GatingStatistic
    verdict: SojournVerdict

    @property
    def gating_value(self) -> float:
        """The survival number that ``gating_statistic`` says produced ``verdict``."""
        return select_gating_value(self.gating_statistic, self.single_survival, self.max_of_n_survival)


@dataclass
class PersistenceTestResult:
    """Results from persistence significance testing"""

    current_duration: int
    historical_durations: List[int]
    p_value: float
    is_significant: bool
    effect_size: float
    statistical_power: float
    method_used: str
    sojourn_null: SojournNullResult
    percentile_rank: float


@dataclass
class ConfidenceIntervals:
    """Confidence intervals for normal regime durations"""

    indicator: str
    regime_state: str
    confidence_level: float
    lower_bound: float
    upper_bound: float
    median_duration: float
    historical_count: int


@dataclass
class RegimeValidationResult:
    """Complete regime validation results"""

    asset_symbol: str
    analysis_timestamp: pd.Timestamp

    # Per-indicator validation results
    persistence_tests: Dict[str, Dict[str, PersistenceTestResult]]  # indicator -> state -> result
    confidence_intervals: Dict[str, Dict[str, ConfidenceIntervals]]  # indicator -> state -> CI

    # Overall risk assessment
    risk_level: str  # 'LOW', 'MEDIUM', 'HIGH'
    significant_indicators: List[str]
    risk_factors: List[str]

    # Multiple-testing correction actually applied (traceability). "fdr_bh"
    # when >1 indicator/state was tested: Romano-Wolf hard-requires bootstrap
    # null distributions, and the bootstrap-of-max deleted in 8.6 (DG13,
    # registry item 14) was their sole producer in this module — no
    # closed-form FWER method exists elsewhere in the codebase, so
    # Benjamini-Hochberg FDR over the valid closed-form sojourn p-values
    # supersedes Romano-Wolf FWER over the item-14-invalid null.
    # "none_single_test" when 0 or 1 tests ran (multiple testing not applicable).
    correction_method: str


class RegimeValidator:
    """
    Statistical validation for regime persistence using Phase 6 simulation framework.

    Leverages existing BootstrapEngine for resampling and MultipleTestingController
    for multiple testing correction.
    """

    def __init__(
        self,
        bootstrap_engine: Optional[BootstrapEngine] = None,
        n_bootstrap: int = 5000,
        alpha: float = 0.05,
        confidence_levels: Optional[List[float]] = None,
    ):
        """
        Initialize regime validator using Phase 6 simulation components.

        Args:
            bootstrap_engine: Phase 6 bootstrap engine (creates default if None)
            n_bootstrap: Number of bootstrap samples
            alpha: Significance level for tests
            confidence_levels: Confidence levels for intervals
        """
        # Use existing Phase 6 components
        self.bootstrap_engine = bootstrap_engine or BootstrapEngine(use_gpu=True, autocorr_threshold=0.1)

        self.n_bootstrap = n_bootstrap
        self.alpha = alpha
        self.confidence_levels = confidence_levels or [0.90, 0.95, 0.99]

        # Initialize multiple testing controller for cross-indicator validation.
        # fdr_bh (not "auto"/romano_wolf): the closed-form sojourn null (DG13)
        # produces p-values directly and no longer produces a bootstrap null
        # distribution for Romano-Wolf to consume.
        self.multiple_testing = MultipleTestingController(alpha=alpha, method="fdr_bh")

    @staticmethod
    def _mle_p_ii_from_durations(historical_array: np.ndarray) -> float:
        """Laplace-smoothed MLE of the geometric continuation probability.

        For D ~ Geometric(1 - p_ii) on support {1, 2, ...} the MLE in
        sufficient-statistic form counts continuation steps against total steps:
        p_ii_hat = sum(d - 1) / sum(d), algebraically identical to the
        mean form (mean(D) - 1) / mean(D).

        That raw estimator is EXACTLY 0.0 whenever every observed duration is 1
        (sum(d - 1) = 0), and ``geometric_survival(d > 1, 0.0)`` is exactly 0.0 --
        which resurrects the mechanical p=0 defect this null exists to remove,
        and does so in its worst form: a spuriously SIGNIFICANT verdict. Add-one
        (Laplace) smoothing, (sum(d - 1) + 1) / (sum(d) + 2), is the standard
        Bayesian correction for that boundary: it is strictly interior to (0, 1)
        by construction for any set of durations >= 1, and its pull on a
        well-populated sample is O(1 / sum(d)).

        Anti-conservative fallback only (PIISource.MLE_FALLBACK, D7): fitting
        p_ii to the same durations that produced the observed maximum is circular.
        """
        total_bars = float(np.sum(historical_array))
        continuation_steps = float(np.sum(historical_array - 1.0))
        return (continuation_steps + 1.0) / (total_bars + 2.0)

    def test_current_persistence(
        self,
        current_duration: int,
        historical_durations: List[int],
        regime_type: str = "regime",
        p_ii: Optional[float] = None,
    ) -> PersistenceTestResult:
        """
        Test if current regime persistence is statistically unusual, against a
        closed-form geometric sojourn null (DG13, registry item 14).

        Args:
            current_duration: Current regime duration in bars
            historical_durations: Historical regime durations for comparison
            regime_type: Type of regime for context
            p_ii: Self-transition probability, ideally sourced from the fitted
                HMM's transition-matrix diagonal (D7, PIISource.HMM_TRANSITION_MATRIX).
                If omitted, falls back to a Laplace-smoothed MLE fit on
                `historical_durations` (PIISource.MLE_FALLBACK), recorded
                explicitly as anti-conservative. Accepts the degenerate
                endpoints 0.0 and 1.0, which are clamped off the boundary and
                recorded in `SojournNullResult.pii_clamp`; values outside
                [0, 1] raise.

        Returns:
            PersistenceTestResult whose `p_value`/`is_significant` are driven by
            the survival named in `sojourn_null.gating_statistic`.
        """
        if len(historical_durations) < 10:
            raise ValueError(f"Need at least 10 historical durations for testing, got {len(historical_durations)}")

        historical_array = np.array(historical_durations, dtype=float)

        if p_ii is not None:
            p_ii_raw = float(p_ii)
            pii_source = PIISource.HMM_TRANSITION_MATRIX
        else:
            p_ii_raw = self._mle_p_ii_from_durations(historical_array)
            pii_source = PIISource.MLE_FALLBACK

        # A fitted transition-matrix diagonal of exactly 1.0 (near-absorbing
        # state) or 0.0 is a degenerate but legitimate estimate: degrade it off
        # the boundary and record the move rather than raising or silently
        # emitting an exact-zero p-value.
        p_ii_used, pii_clamp = clamp_p_ii(p_ii_raw)

        n_spells = len(historical_durations)
        single_survival = geometric_survival(current_duration, p_ii_used)
        max_of_n = max_of_n_survival(current_duration, p_ii_used, n_spells)
        gating_value = select_gating_value(_GATING_STATISTIC, single_survival, max_of_n)
        verdict = SojournVerdict.SIGNIFICANT if gating_value < self.alpha else SojournVerdict.NOT_SIGNIFICANT

        sojourn_null = SojournNullResult(
            current_duration=current_duration,
            p_ii=p_ii_used,
            p_ii_raw=p_ii_raw,
            pii_source=pii_source,
            pii_clamp=pii_clamp,
            n_spells=n_spells,
            single_survival=single_survival,
            max_of_n_survival=max_of_n,
            alpha=self.alpha,
            gating_statistic=_GATING_STATISTIC,
            verdict=verdict,
        )

        # Effect size: how many standard deviations above mean
        effect_size = (current_duration - np.mean(historical_array)) / np.std(historical_array)

        # Statistical power estimation
        power_result = self._estimate_persistence_power(historical_array, current_duration)

        # Percentile rank of current duration - calculate manually
        percentile_rank = (np.sum(np.array(historical_durations) <= current_duration) / len(historical_durations)) * 100

        return PersistenceTestResult(
            current_duration=current_duration,
            historical_durations=historical_durations,
            p_value=gating_value,
            is_significant=(verdict is SojournVerdict.SIGNIFICANT),
            effect_size=float(effect_size),
            statistical_power=float(power_result["power"]),
            method_used=(
                f"geometric_sojourn_null(p_ii={p_ii_used:.4f},source={pii_source.value},"
                f"clamp={pii_clamp.value},gate={_GATING_STATISTIC.value})"
            ),
            sojourn_null=sojourn_null,
            percentile_rank=percentile_rank,
        )

    def bootstrap_normal_ranges(
        self, regime_history: Dict[str, List[int]], confidence_levels: Optional[List[float]] = None
    ) -> Dict[str, ConfidenceIntervals]:
        """
        Bootstrap confidence intervals for normal regime durations.

        Args:
            regime_history: Dict mapping regime states to duration lists
            confidence_levels: Confidence levels to calculate

        Returns:
            Dict mapping regime states to confidence intervals
        """
        if confidence_levels is None:
            confidence_levels = self.confidence_levels

        confidence_intervals = {}

        for regime_state, durations in regime_history.items():
            if len(durations) < 5:
                continue  # Skip if insufficient data

            durations_array = np.array(durations, dtype=float)

            # Bootstrap sampling for confidence intervals
            bootstrap_samples = self.bootstrap_engine.resample(durations_array, self.n_bootstrap, method="auto")

            # Calculate median for each bootstrap sample
            bootstrap_medians = np.median(bootstrap_samples, axis=1)

            # Use highest confidence level for intervals
            highest_confidence = max(confidence_levels)
            alpha_ci = 1 - highest_confidence

            ci_lower, ci_upper = np.percentile(bootstrap_medians, [100 * alpha_ci / 2, 100 * (1 - alpha_ci / 2)])

            confidence_intervals[regime_state] = ConfidenceIntervals(
                indicator="regime",  # Will be set by caller
                regime_state=regime_state,
                confidence_level=highest_confidence,
                lower_bound=ci_lower,
                upper_bound=ci_upper,
                median_duration=float(np.median(durations_array)),
                historical_count=len(durations),
            )

        return confidence_intervals

    def validate_multiple_indicators(
        self,
        current_regimes: Dict[str, Dict[str, int]],  # indicator -> state -> duration
        historical_regimes: Dict[str, Dict[str, List[int]]],  # indicator -> state -> durations
    ) -> RegimeValidationResult:
        """
        Validate regime persistence across multiple indicators with multiple testing correction.

        Args:
            current_regimes: Current regime durations per indicator and state
            historical_regimes: Historical regime durations per indicator and state

        Returns:
            RegimeValidationResult with comprehensive validation
        """
        persistence_tests = {}
        confidence_intervals = {}
        p_values = []
        test_descriptions = []

        # Test each indicator/state combination
        for indicator, states in current_regimes.items():
            if indicator not in historical_regimes:
                continue

            persistence_tests[indicator] = {}
            confidence_intervals[indicator] = {}

            for state, current_duration in states.items():
                if state not in historical_regimes[indicator]:
                    continue

                historical_durations = historical_regimes[indicator][state]

                if len(historical_durations) < 10:
                    continue  # Skip if insufficient historical data

                # Test current persistence
                test_result = self.test_current_persistence(
                    current_duration, historical_durations, f"{indicator}_{state}"
                )

                persistence_tests[indicator][state] = test_result
                p_values.append(test_result.p_value)
                test_descriptions.append(f"{indicator}_{state}")

                # Bootstrap confidence intervals
                ci_result = self.bootstrap_normal_ranges({state: historical_durations})
                if state in ci_result:
                    ci = ci_result[state]
                    ci.indicator = indicator  # Set correct indicator
                    confidence_intervals[indicator][state] = ci

        # Apply multiple testing correction if we have multiple tests. The
        # closed-form sojourn null (DG13) produces valid p-values directly
        # (`test_result.p_value`, the single-regime geometric survival), so
        # this now runs Benjamini-Hochberg FDR on those p-values instead of
        # Romano-Wolf over the deleted bootstrap-of-max null distributions.
        if len(p_values) > 1:
            correction_method = "fdr_bh"
            mt_result = self.multiple_testing.control_error_rate(
                p_values=np.array(p_values),
                hypothesis_descriptions=test_descriptions,
                alternative="greater",  # Testing for unusually long durations
            )

            significant_indicators = [
                desc.split("_")[0]
                for desc, rejected in zip(test_descriptions, mt_result.rejected_hypotheses)
                if rejected
            ]
        else:
            correction_method = "none_single_test"
            significant_indicators = [
                desc.split("_")[0] for desc, p_val in zip(test_descriptions, p_values) if p_val < self.alpha
            ]

        # Assess overall risk level
        risk_level, risk_factors = self._assess_risk_level(persistence_tests, significant_indicators)

        return RegimeValidationResult(
            asset_symbol="UNKNOWN",  # Will be set by caller
            analysis_timestamp=pd.Timestamp.now(),
            persistence_tests=persistence_tests,
            confidence_intervals=confidence_intervals,
            risk_level=risk_level,
            significant_indicators=list(set(significant_indicators)),
            risk_factors=risk_factors,
            correction_method=correction_method,
        )

    def _estimate_persistence_power(
        self, historical_durations: np.ndarray, current_duration: int
    ) -> Dict[str, Union[float, str]]:
        """Estimate statistical power for persistence test"""

        # Simple power estimation based on effect size
        effect_size = (current_duration - np.mean(historical_durations)) / np.std(historical_durations)

        # Power estimation using normal approximation
        # This is simplified - could use more sophisticated methods
        if abs(effect_size) < 0.2:
            power = 0.2  # Low power for small effects
        elif abs(effect_size) < 0.5:
            power = 0.5  # Medium power for medium effects
        elif abs(effect_size) < 0.8:
            power = 0.8  # High power for large effects
        else:
            power = 0.95  # Very high power for very large effects

        return {"power": power, "method_used": "bootstrap_persistence_test", "effect_size": float(effect_size)}

    def _assess_risk_level(
        self, persistence_tests: Dict[str, Dict[str, PersistenceTestResult]], significant_indicators: List[str]
    ) -> Tuple[str, List[str]]:
        """Assess overall risk level based on test results"""

        risk_factors = []

        # Count significant tests
        total_significant = len(significant_indicators)
        total_tests = sum(len(states) for states in persistence_tests.values())

        if total_tests == 0:
            return "LOW", ["Insufficient data for assessment"]

        # Check for high percentile ranks (unusual persistence)
        high_percentile_count = 0
        for indicator_tests in persistence_tests.values():
            for test_result in indicator_tests.values():
                if test_result.percentile_rank > 95:
                    high_percentile_count += 1
                    risk_factors.append(f"Very high persistence percentile: {test_result.percentile_rank:.1f}%")
                elif test_result.percentile_rank > 90:
                    risk_factors.append(f"High persistence percentile: {test_result.percentile_rank:.1f}%")

        # Determine risk level
        significance_ratio = total_significant / total_tests if total_tests > 0 else 0

        if significance_ratio >= 0.5 or high_percentile_count >= 2:
            risk_level = "HIGH"
            risk_factors.append("Multiple indicators showing unusual persistence")
        elif significance_ratio >= 0.25 or high_percentile_count >= 1:
            risk_level = "MEDIUM"
            risk_factors.append("Some indicators showing unusual persistence")
        else:
            risk_level = "LOW"

        if total_significant > 0:
            risk_factors.append(f"{total_significant}/{total_tests} indicators statistically significant")

        return risk_level, risk_factors

    def validate_regime_result(
        self, regime_result: RegimeAnalysisResult, ohlc_data: OHLCData
    ) -> RegimeValidationResult:
        """
        Validate regime persistence directly from RegimeAnalysisResult.

        Args:
            regime_result: Results from RegimeDetector.detect_regimes()
            ohlc_data: Original OHLC data used for regime detection

        Returns:
            RegimeValidationResult with comprehensive validation
        """
        # Convert RegimeAnalysisResult to format expected by validation
        current_regimes, historical_regimes = self._convert_regime_result_for_validation(regime_result, ohlc_data)

        # Run validation
        validation_result = self.validate_multiple_indicators(current_regimes, historical_regimes)

        # Set proper metadata
        validation_result.asset_symbol = regime_result.asset_symbol

        return validation_result

    def test_current_regime_persistence(
        self, regime_result: RegimeAnalysisResult, ohlc_data: OHLCData, test_state: Optional[int] = None
    ) -> PersistenceTestResult:
        """
        Test current regime persistence directly from RegimeAnalysisResult.

        Args:
            regime_result: Results from RegimeDetector.detect_regimes()
            ohlc_data: Original OHLC data used for regime detection
            test_state: Specific state to test (default: current state)

        Returns:
            PersistenceTestResult for the specified or current state
        """
        if test_state is None:
            test_state = regime_result.current_state

        # Extract current and historical durations for the state
        current_duration, historical_durations = self._extract_state_durations(regime_result, test_state)

        if len(historical_durations) < 10:
            raise ValueError(
                f"Insufficient historical data for state {test_state}: "
                f"need at least 10 durations, got {len(historical_durations)}"
            )

        # Run persistence test, sourcing p_ii from the fitted HMM's own
        # transition-matrix diagonal (D7, PIISource.HMM_TRANSITION_MATRIX) —
        # the model's own statement about persistence, estimated from the
        # full state path, rather than the MLE-on-observed-durations fallback.
        # A near-absorbing fitted state (diagonal == 1.0) is degraded by
        # `clamp_p_ii` downstream and recorded in `sojourn_null.pii_clamp`,
        # never raised.
        state_label = regime_result.state_labels.get(test_state, f"state_{test_state}")
        p_ii = float(regime_result.fitted_model.transmat_[test_state, test_state])
        return self.test_current_persistence(current_duration, historical_durations, f"regime_{state_label}", p_ii=p_ii)

    def _convert_regime_result_for_validation(
        self, regime_result: RegimeAnalysisResult, ohlc_data: OHLCData
    ) -> Tuple[Dict[str, Dict[str, int]], Dict[str, Dict[str, List[int]]]]:
        """
        Convert RegimeAnalysisResult to format expected by validation methods.

        Args:
            regime_result: HMM regime analysis results
            ohlc_data: Original OHLC data

        Returns:
            Tuple of (current_regimes, historical_regimes) in expected format
        """
        # Extract all regime episodes
        regime_episodes = self._extract_regime_episodes(regime_result.hidden_states)

        # Current regimes (last episode for each state)
        current_regimes = {"regime": {}}

        # Historical regimes (all previous episodes for each state)
        historical_regimes = {"regime": {}}

        # Group episodes by state
        for state in regime_result.state_labels.keys():
            state_label = regime_result.state_labels[state]
            state_episodes = [ep for ep in regime_episodes if ep["state"] == state]

            if state_episodes:
                # Current duration is the last episode if it's ongoing
                last_episode = state_episodes[-1]
                if last_episode["end_idx"] == len(regime_result.hidden_states) - 1:
                    # Last episode is still ongoing
                    current_regimes["regime"][state_label] = last_episode["duration"]
                    # Historical episodes exclude the current one
                    historical_durations = [ep["duration"] for ep in state_episodes[:-1]]
                else:
                    # No current episode for this state
                    historical_durations = [ep["duration"] for ep in state_episodes]

                if historical_durations:
                    historical_regimes["regime"][state_label] = historical_durations

        return current_regimes, historical_regimes

    def _extract_state_durations(self, regime_result: RegimeAnalysisResult, target_state: int) -> Tuple[int, List[int]]:
        """
        Extract current and historical durations for a specific state.

        Args:
            regime_result: HMM regime analysis results
            target_state: State to extract durations for

        Returns:
            Tuple of (current_duration, historical_durations)
        """
        regime_episodes = self._extract_regime_episodes(regime_result.hidden_states)

        # Find episodes for target state
        state_episodes = [ep for ep in regime_episodes if ep["state"] == target_state]

        if not state_episodes:
            raise ValueError(f"No episodes found for state {target_state}")

        # Check if last episode is current (still ongoing)
        last_episode = state_episodes[-1]
        if last_episode["end_idx"] == len(regime_result.hidden_states) - 1:
            # Last episode is current
            current_duration = last_episode["duration"]
            historical_durations = [ep["duration"] for ep in state_episodes[:-1]]
        else:
            # No current episode, use last as current
            current_duration = last_episode["duration"]
            historical_durations = [ep["duration"] for ep in state_episodes[:-1]]

        return current_duration, historical_durations

    def _extract_regime_episodes(self, hidden_states: np.ndarray) -> List[Dict[str, int]]:
        """
        Extract all regime episodes from hidden state sequence.

        Args:
            hidden_states: Array of hidden states

        Returns:
            List of episode dictionaries with state, start_idx, end_idx, duration
        """
        episodes = []

        if len(hidden_states) == 0:
            return episodes

        current_state = int(hidden_states[0])
        start_idx = 0

        for i in range(1, len(hidden_states)):
            if int(hidden_states[i]) != current_state:
                # End of current episode
                episodes.append(
                    {"state": current_state, "start_idx": start_idx, "end_idx": i - 1, "duration": i - start_idx}
                )

                # Start new episode
                current_state = int(hidden_states[i])
                start_idx = i

        # Add final episode
        episodes.append(
            {
                "state": current_state,
                "start_idx": start_idx,
                "end_idx": len(hidden_states) - 1,
                "duration": len(hidden_states) - start_idx,
            }
        )

        return episodes
