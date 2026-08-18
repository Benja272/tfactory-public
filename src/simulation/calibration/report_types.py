"""Typed calibration report objects.

Every study returns a frozen dataclass — no dicts, no ``typing.Any``. Each report
carries its method, generator id, seed, n_sim, B, alpha, measured value, its
Clopper-Pearson interval (where applicable), Monte Carlo standard error, verdict,
and an explicit asserted-vs-characterized flag (honest-null rule, SC8).
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from src.simulation.calibration.tiers import CalibrationTier

# Null generators that are exchangeable by construction and therefore license a
# size ASSERTION. N3 (GARCH), N4 (AR(1)) and N5 (block-resampled real returns)
# carry genuine dependence and only license CHARACTERIZATION (honest-null rule).
HONEST_NULL_ASSERTING_GENERATORS = frozenset({"N1", "N2", "N6"})


def is_asserting_generator(generator_id: str) -> bool:
    """True for N1/N2/N6 (exchangeable by construction, size assertion licensed).

    False for N3/N4/N5, where only a characterized distortion is valid — never a
    pass/fail size assertion (SC8).
    """
    return generator_id in HONEST_NULL_ASSERTING_GENERATORS


class Verdict(Enum):
    """The four possible outcomes of a calibration study."""

    PASS = "pass"
    FAIL = "fail"
    CHARACTERIZED = "characterized"
    NOT_VALIDATABLE = "not_validatable"


@dataclass(frozen=True)
class SizeStudyResult:
    """Result of a size (Type-I error rate) calibration study."""

    method: str
    generator_id: str
    seed: int
    n_sim: int
    b: int
    alpha: float
    measured_size: float
    ci_lower: float
    ci_upper: float
    mc_standard_error: float
    level: float
    n_reject: int
    asserted: bool
    verdict: Verdict
    distortion_ratio: Optional[float] = None


@dataclass(frozen=True)
class PowerStudyResult:
    """Result of a power calibration study against an injected alternative."""

    method: str
    generator_id: str
    seed: int
    n_sim: int
    b: int
    alpha: float
    effect_size: float
    measured_power: float
    ci_lower: float
    ci_upper: float
    mc_standard_error: float
    verdict: Verdict


@dataclass(frozen=True)
class UniformityResult:
    """Result of a p-value uniformity study (Anderson-Darling, discrete uniform)."""

    method: str
    generator_id: str
    seed: int
    statistic: float
    p_value: float
    n: int
    m: int
    alpha: float
    n_calibration: int
    verdict: Verdict


@dataclass(frozen=True)
class GranularityResult:
    """Distinct criterion values achievable by B replicates at a given window size."""

    window_bars: int
    b: int
    distinct_count: int
    alpha: float
    resolves_alpha: bool
    generator_id: str
    seed: int


@dataclass(frozen=True)
class StabilityResult:
    """Result of an n-vs-4n estimator convergence check."""

    method: str
    seed: int
    n: int
    n_repeats: int
    mean_n: float
    mean_4n: float
    se_n: float
    se_4n: float
    stable: bool
    verdict: Verdict


@dataclass(frozen=True)
class CalibrationReport:
    """Aggregate report bundling every study kind for one calibration run."""

    tier: CalibrationTier
    size_studies: Tuple[SizeStudyResult, ...] = ()
    power_studies: Tuple[PowerStudyResult, ...] = ()
    uniformity_studies: Tuple[UniformityResult, ...] = ()
    granularity_studies: Tuple[GranularityResult, ...] = ()
    stability_studies: Tuple[StabilityResult, ...] = ()
