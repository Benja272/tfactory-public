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

    if alternative is Alternative.GREATER:
        n_better = int(np.sum(valid_stats >= observed))
    elif alternative is Alternative.LESS:
        n_better = int(np.sum(valid_stats <= observed))
    elif alternative is Alternative.TWO_SIDED:
        n_better = int(np.sum(np.abs(valid_stats) >= abs(observed)))
    else:
        raise ValueError(f"Unknown alternative: {alternative}")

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
