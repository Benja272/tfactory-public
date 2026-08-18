"""Calibration tiers: fixed (B, n_sim, wall-clock, detectable inflation) configurations.

Only two tiers exist: ``calibration_fast`` (CI-budgeted, detects roughly 2x size
inflation) and ``calibration_deep`` (on-demand, detects roughly 1.3x). Both use an
*exact*-level resample count: alpha * (B + 1) must be an integer, so the attained
level of a permutation-style test is exactly alpha rather than merely close to it.
B=1000 is explicitly rejected (0.05 * 1001 = 50.05, not an integer).
"""

from dataclasses import dataclass
from enum import Enum

REJECTED_B_VALUES = frozenset({1000})


class CalibrationTier(Enum):
    """The two calibration tiers. No other tier is registered."""

    FAST = "calibration_fast"
    DEEP = "calibration_deep"


@dataclass(frozen=True)
class TierConfig:
    """Frozen configuration for one calibration tier."""

    tier: CalibrationTier
    b: int
    n_sim: int
    max_wall_clock_seconds: float
    detects_inflation_factor: float
    alpha: float = 0.05

    def __post_init__(self) -> None:
        if self.b in REJECTED_B_VALUES:
            raise ValueError(
                f"B={self.b} is rejected outright: it does not attain an exact level "
                f"at alpha={self.alpha} (alpha*(B+1)={self.alpha * (self.b + 1)})"
            )
        attained = self.alpha * (self.b + 1)
        if abs(attained - round(attained)) > 1e-9:
            raise ValueError(
                f"B={self.b} does not attain an exact level at alpha={self.alpha}: "
                f"alpha*(B+1)={attained} is not an integer"
            )

    @property
    def attained_level(self) -> float:
        """The exact level attained by this tier's B, at this tier's alpha."""
        return round(self.alpha * (self.b + 1)) / (self.b + 1)


CALIBRATION_FAST = TierConfig(
    tier=CalibrationTier.FAST,
    b=99,
    n_sim=200,
    max_wall_clock_seconds=60.0,
    detects_inflation_factor=2.0,
)

CALIBRATION_DEEP = TierConfig(
    tier=CalibrationTier.DEEP,
    b=999,
    n_sim=1420,
    max_wall_clock_seconds=float("inf"),
    detects_inflation_factor=1.3,
)

_TIER_CONFIGS = {
    CalibrationTier.FAST: CALIBRATION_FAST,
    CalibrationTier.DEEP: CALIBRATION_DEEP,
}


def get_tier_config(tier: CalibrationTier) -> TierConfig:
    """Return the frozen configuration for a calibration tier."""
    if tier not in _TIER_CONFIGS:
        raise ValueError(f"Unknown calibration tier: {tier}")
    return _TIER_CONFIGS[tier]
