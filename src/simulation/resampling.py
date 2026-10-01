"""Single resampling p-value primitive (P2, registry items 1 and 16).

All resampling-based p-values in the codebase MUST come from
``resampling_p_value`` (DG1). A p-value of exactly 0.0 is unreachable by
construction: ``p = (n_better + 1) / (n_valid + 1)`` (Phipson-Smyth 2010).

Failed replicates (non-finite entries in ``null_stats``) are EXCLUDED from
the null distribution and the denominator is reduced accordingly — they are
never replaced by 0.0 (DG2, registry item 16). ``n_attempted`` feeds the
NOT_VALIDATABLE guard callers apply over the ATTEMPTED replicate count, not
the valid one.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
from numpy.typing import NDArray


def ensure_resampling_pvalue_token_registered() -> None:
    """Idempotently register this primitive's cache token (``resampling_pvalue``).

    D3: any persistently-cached statistic that depends on this formula invalidates
    cleanly when the formula changes.

    The import lives inside the function and the call site is
    ``src/simulation/__init__.py``, following the P3 convention the rest of this
    package uses. It used to be a module-scope ``from ..core.cache.algo_registry
    import register_algo_token``, which made this module unimportable from inside a
    partially initialized ``src.simulation``: the import pulled in ``src.core``,
    whose ``__init__`` imports ``tester.py``, which imports THIS module straight
    back — and at that point ``Alternative`` is not defined yet, because the core
    import sat above it. Every module that wanted the primitive therefore had to
    import it lazily from inside a function. Registration moves to the package's
    call site instead, and importing ``src.simulation.resampling`` still registers
    the token, because Python executes the parent package's ``__init__`` first.
    """
    from src.core.cache.algo_registry import register_algo_token

    register_algo_token("resampling_pvalue", "v1")


class Alternative(Enum):
    """The three resampling-test alternatives.

    TWO_SIDED compares magnitudes: ``|null| >= |observed|``. This is only a
    valid two-sided test under a SYMMETRIC (zero-centered) null distribution
    — the count of "more extreme in either direction" collapses to a single
    magnitude comparison exactly when the null is symmetric around 0. An
    asymmetric null (e.g. a skewed statistic, or one not centered at 0) needs
    a different two-sided construction (e.g. separate upper/lower tails
    combined, or a centered/studentized statistic first) — future adopters
    of TWO_SIDED must verify their null is symmetric before using it as-is.
    """

    GREATER = "greater"
    LESS = "less"
    TWO_SIDED = "two_sided"


@dataclass(frozen=True)
class ResamplingPValue:
    """Result of one resampling p-value computation.

    ``p_min`` is the smallest attainable p-value given ``n_valid`` replicates
    (``1 / (n_valid + 1)``) — it rises automatically as replicates fail,
    making sparse evidence visible rather than silently accepted (DG2).
    """

    p_value: float
    n_better: int
    n_valid: int
    n_attempted: int
    p_min: float
    alternative: Alternative


def _at_least_as_extreme(stats: NDArray[np.float64], observed: float, alternative: Alternative) -> NDArray[np.bool_]:
    """The ONE exceedance rule shared by both primitives: which ``stats`` are at
    least as extreme as ``observed`` under ``alternative`` (ties count)."""
    if alternative is Alternative.GREATER:
        return stats >= observed
    if alternative is Alternative.LESS:
        return stats <= observed
    if alternative is Alternative.TWO_SIDED:
        return np.abs(stats) >= abs(observed)
    raise ValueError(f"Unknown alternative: {alternative}")


def resampling_p_value(
    observed: float,
    null_stats: NDArray[np.float64],
    alternative: Alternative,
    n_attempted: Optional[int] = None,
) -> ResamplingPValue:
    """Compute a resampling p-value with the Phipson-Smyth +1 correction.

    Args:
        observed: The observed test statistic.
        null_stats: Null-distribution draws (one per replicate). Non-finite
            entries (NaN/Inf) are treated as FAILED replicates: excluded from
            the comparison and from the denominator (DG2). They are never
            replaced by 0.0, which would fabricate evidence in the null.
        alternative: GREATER (upper-tail), LESS (lower-tail), or TWO_SIDED
            (compares magnitudes).
        n_attempted: Total replicates attempted, including failures already
            excluded from ``null_stats`` by the caller. Defaults to
            ``len(null_stats)`` when the caller passes an unfiltered array
            (i.e. failures are represented as non-finite entries inside it,
            not pre-removed). Pass this explicitly whenever failures were
            already dropped from the array before calling this function, so
            the NOT_VALIDATABLE guard measures over ATTEMPTED replicates.

    Returns:
        A frozen ``ResamplingPValue`` carrying the p-value, the valid/better/
        attempted counts, the floor ``p_min``, and the alternative used.
    """
    null_array = np.asarray(null_stats, dtype=np.float64)
    finite_mask = np.isfinite(null_array)
    valid_stats = null_array[finite_mask]
    n_valid = int(valid_stats.size)
    n_attempted_final = int(n_attempted) if n_attempted is not None else int(null_array.size)
    n_better = int(np.sum(_at_least_as_extreme(valid_stats, observed, alternative)))

    p_value = (n_better + 1) / (n_valid + 1)
    p_min = 1.0 / (n_valid + 1)

    return ResamplingPValue(
        p_value=p_value,
        n_better=n_better,
        n_valid=n_valid,
        n_attempted=n_attempted_final,
        p_min=p_min,
        alternative=alternative,
    )


@dataclass(frozen=True)
class SequentialResamplingPValue:
    """Result of a Besag-Clifford sequential resampling p-value (GP4).

    ``stop_reached`` is True when the h-th valid exceedance occurred within the
    planned replicates; ``n_attempted`` is then the stop point L (replicates read
    in seed order), otherwise every planned replicate. ``n_valid``, ``n_better``
    and ``p_min`` count only the replicates the procedure used.
    """

    p_value: float
    n_better: int
    n_valid: int
    n_attempted: int
    p_min: float
    alternative: Alternative
    stop_h: int
    stop_reached: bool


def _valid_exceedances(observed: float, null_stats: NDArray[np.float64], alternative: Alternative) -> NDArray[np.bool_]:
    """Finite replicates at least as extreme as ``observed``, in replicate order."""
    null_array = np.asarray(null_stats, dtype=np.float64)
    return np.isfinite(null_array) & _at_least_as_extreme(null_array, observed, alternative)


def count_valid_exceedances(observed: float, null_stats: NDArray[np.float64], alternative: Alternative) -> int:
    """How many finite replicates are at least as extreme as ``observed`` (the count
    a sequential loop compares against its ``stop_h``)."""
    return int(np.sum(_valid_exceedances(observed, null_stats, alternative)))


def besag_clifford_stop_point(
    observed: float,
    null_stats: NDArray[np.float64],
    alternative: Alternative,
    stop_h: int,
    n_planned: Optional[int] = None,
) -> Optional[int]:
    """The Besag-Clifford stop point: the number L of replicates attempted, in seed
    order, when the ``stop_h``-th VALID exceedance occurs; ``None`` if ``null_stats``
    holds fewer than ``stop_h`` exceedances. Non-finite entries are attempted
    replicates that never exceed (DG2). When ``n_planned`` is given only the first
    ``n_planned`` replicates are searched, so L never exceeds the plan.

    Raises:
        ValueError: if ``stop_h < 1``.
    """
    if stop_h < 1:
        raise ValueError(f"stop_h must be >= 1; got {stop_h}.")
    searched = null_stats if n_planned is None else np.asarray(null_stats)[:n_planned]
    exceedance_positions = np.flatnonzero(_valid_exceedances(observed, searched, alternative))
    if exceedance_positions.size < stop_h:
        return None
    return int(exceedance_positions[stop_h - 1]) + 1


def besag_clifford_p_value(
    observed: float,
    null_stats: NDArray[np.float64],
    alternative: Alternative,
    stop_h: int,
    n_planned: int,
) -> SequentialResamplingPValue:
    """Besag-Clifford (1991) sequential p-value, the sibling of ``resampling_p_value``.

    Replicates are read in seed order. If the ``stop_h``-th valid exceedance occurs
    at attempted replicate L <= ``n_planned``, ``p = stop_h / n_valid(L)`` over the
    valid replicates among the first L (DG2: failures leave the denominator);
    entries past L (a device chunk may compute them) are ignored, so the result does
    not depend on how replicates were batched. Otherwise every planned replicate was
    run and ``p = (g + 1) / (n_valid + 1)`` is exactly ``resampling_p_value``'s.
    Valid because per-replicate seeds are stateless: the first L replicates are the
    same draws whatever ``n_planned`` is.

    Raises:
        ValueError: if ``stop_h < 1``, or the rule did not stop and ``null_stats``
            holds fewer than ``n_planned`` replicates.
    """
    null_array = np.asarray(null_stats, dtype=np.float64)
    stop_point = besag_clifford_stop_point(observed, null_array, alternative, stop_h, n_planned)
    if stop_point is None:
        if null_array.size < n_planned:
            raise ValueError(
                f"The sequential rule did not stop, so all n_planned={n_planned} replicates must be "
                f"attempted; got {null_array.size}."
            )
        fixed = resampling_p_value(observed, null_array[:n_planned], alternative, n_attempted=n_planned)
        return SequentialResamplingPValue(
            p_value=fixed.p_value,
            n_better=fixed.n_better,
            n_valid=fixed.n_valid,
            n_attempted=fixed.n_attempted,
            p_min=fixed.p_min,
            alternative=alternative,
            stop_h=stop_h,
            stop_reached=False,
        )
    n_valid = int(np.sum(np.isfinite(null_array[:stop_point])))
    return SequentialResamplingPValue(
        p_value=stop_h / n_valid,
        n_better=stop_h,
        n_valid=n_valid,
        n_attempted=stop_point,
        p_min=1.0 / (n_valid + 1),
        alternative=alternative,
        stop_h=stop_h,
        stop_reached=True,
    )
