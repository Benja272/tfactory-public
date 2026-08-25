"""Null-granularity measurement.

At small OOS window sizes (the project's real walk-forward windows run 60-150
bars), a permutation null can be too *lumpy* — too few distinct achievable
criterion values to resolve the requested alpha at all. This module counts
distinct criterion values across B replicates and flags when the resolution is
insufficient, which is the gate P4b's pooled verdict degrades on (SC9, item 2
open sub-question).

The monkey test (P5) MEASURES and RECORDS this number and nothing more: the
escalation ladder that once used it to switch placement algorithms was deleted
with the D4 revision of 2026-08-21, so granularity never changes a monkey-test
verdict.
"""

import numpy as np

from src.simulation.calibration.report_types import GranularityResult

_DECIMALS = 10


def measure_granularity(
    criterion_values: np.ndarray,
    window_bars: int,
    b: int,
    alpha: float,
    generator_id: str,
    seed: int,
) -> GranularityResult:
    """Count distinct criterion values across B replicates and assess resolution.

    Args:
        criterion_values: one criterion value per replicate (length == b)
        window_bars: the OOS window size these replicates were drawn at
        b: number of replicates (must equal len(criterion_values))
        alpha: the significance level the verdict must be able to resolve
        generator_id: id of the null generator that produced the replicates
        seed: seed used to produce the replicates

    Returns:
        GranularityResult carrying the distinct count and whether it resolves
        alpha. Resolution requires at least ceil(1/alpha) distinct achievable
        values — fewer than that, no achievable p-value can express a
        probability finer than alpha, so the verdict cannot be trusted at that
        resolution.
    """
    criterion_values = np.asarray(criterion_values, dtype=float)
    if len(criterion_values) != b:
        raise ValueError(f"criterion_values must have length b={b}, got {len(criterion_values)}")
    if alpha <= 0 or alpha >= 1:
        raise ValueError("alpha must be in (0, 1)")

    rounded = np.round(criterion_values, _DECIMALS)
    distinct_count = len(set(rounded.tolist()))
    required_for_resolution = int(np.ceil(1.0 / alpha))
    resolves_alpha = distinct_count >= required_for_resolution

    return GranularityResult(
        window_bars=window_bars,
        b=b,
        distinct_count=distinct_count,
        alpha=alpha,
        resolves_alpha=resolves_alpha,
        generator_id=generator_id,
        seed=seed,
    )
