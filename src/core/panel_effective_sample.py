"""Approximate effective sample size of the pooled panel OOS stream, for report display only.

An approximation, not a test statistic: it divides the pooled OOS bar count by the Politis-White
block length, a rough count of independent blocks. It gates nothing.
"""

from dataclasses import dataclass

N_EFF_FORMULA = "n_eff ~ n_bars / block_length"


@dataclass(frozen=True)
class PanelEffectiveSample:
    pooled_oos_bars: int
    politis_white_length: int
    """Block length estimated on the portfolio IN_MARKET_BARS stream (Layer 5)."""
    n_eff_approx: float
    formula: str = N_EFF_FORMULA


def approximate_effective_sample(pooled_oos_bars: int, politis_white_length: int) -> PanelEffectiveSample:
    """Build the labelled approximation.

    Raises:
        ValueError: if the block length is below 1 (the ratio would be undefined).
    """
    if politis_white_length < 1:
        raise ValueError(f"Politis-White block length must be at least 1, got {politis_white_length}")
    return PanelEffectiveSample(
        pooled_oos_bars=pooled_oos_bars,
        politis_white_length=politis_white_length,
        n_eff_approx=pooled_oos_bars / politis_white_length,
    )
