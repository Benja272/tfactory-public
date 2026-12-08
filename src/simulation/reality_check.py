"""White's Reality Check, studentized and unstudentized (task 7b.10a).

**Why this is a separate module and not another hypothesis family.**

``HypothesisFamilies.best_vs_rest`` picks the winning strategy by looking at the
same data it then tests, and P7a froze that selection so each of its hypotheses is
an honest FIXED contrast conditional on the winner. What it still does not do is
account for HAVING SELECTED: its p-values answer "is this particular contrast
real", never "is the best of S strategies better than the benchmark". The gap is
the winner's curse, and it grows with S.

The test that closes the gap is a different construction, not a correction bolted
onto the first one, and the two cannot share a null:

- The family emits S-1 p-values, one per contrast, against a null in which the
  winner is FIXED. This module emits ONE p-value for the whole family, against a
  null in which the argmax is RE-SELECTED on every replicate.
- The family's null is the Clarke-Romano-Wolf Eq. 5 quantity, which subtracts the
  observed estimate of each hypothesis from that hypothesis's own resampled
  estimate. This module's null recenters each column BEFORE maximizing, and never
  subtracts anything from the maximum itself.

Blending the two is what the pre-P7a code did - per-replicate re-selection scored
against a frozen Eq. 5 subtraction - and it produced a null folded around zero,
located near +0.8 t-units with a hard floor at -t_observed. That is why this code
path draws its own replicates instead of consuming ``SharedIndexNullPanel``. It
does reuse P7a's ROW-INDEX primitives (``replicate_rng``,
``draw_shared_row_index``), because the shared-row-index mechanism is the
mechanism, not the null: one index vector per replicate, applied to every column,
so cross-strategy dependence survives resampling.

**The construction.** With d_{t,s} the performance of model s minus the benchmark
at time t, and B replicates drawn with shared row indices:

    V   = max_s  sqrt(n) * mean(d_s) / omega_s
    V*_b = max_s sqrt(n) * (mean(d*_{b,s}) - mean(d_s)) / omega_s
    p   = (#{V*_b >= V} + 1) / (B + 1)

with omega_s = 1 for the unstudentized Reality Check and omega_s the column's
standard DEVIATION for the studentized one - not its standard error, which is
smaller by sqrt(n). The code divides by the standard error and drops the explicit
sqrt(n) instead; sqrt(n) * mean / sd and mean / (sd / sqrt(n)) are the same number,
and writing the formula with the standard error AND the sqrt(n) would be the
statistic inflated by n. The per-column recentering ``- mean(d_s)`` is HOW the
null is imposed; it is not the Eq. 5 subtraction the brief forbids, which
subtracts an observed value from an already-maximized statistic. The order
matters: recenter, then maximize.

**What is deliberately not here, and why the studentized variant is not called
SPA.** Hansen (2005) builds his test out of two pieces this module does not have:

- The SPA statistic truncates each column at ``max(0, .)`` BEFORE maximizing, so a
  model far below the benchmark contributes 0 rather than a large negative number.
  This module maximizes the untruncated studentized column, which is White's
  statistic under Hansen's studentization, so that is what it is called
  (``WHITE_RC_STUDENTIZED``). Calling it SPA would claim a truncation the code
  never applies.
- Hansen additionally proposes a data-dependent recentering (his SPA_c, which
  discards models whose performance is too poor to matter) to recover power against
  a large set of bad models. This module implements the conservative recentering
  only. It is valid; it is simply not the most powerful variant.

Adding either is a separate decision with its own threshold parameter and its own
calibration, and a half-built version of one would be worse than none.

References:
- White, H. (2000). A reality check for data snooping. Econometrica 68(5), 1097-1126.
- Hansen, P.R. (2005). A test for superior predictive ability. JBES 23(4), 365-380.
- Politis, D.N. and Romano, J.P. (1992). A circular block-resampling procedure.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from src.simulation.hypothesis_families import (
    NULL_METHODS,
    default_block_size,
    draw_shared_row_index,
    null_panel_chunk_size,
    replicate_rng,
)
from src.simulation.resampling import Alternative, resampling_p_value

WHITE_REALITY_CHECK = "white_reality_check"
WHITE_RC_STUDENTIZED = "white_rc_studentized"


def ensure_reality_check_token_registered() -> None:
    """Idempotently register the Reality Check cache token (``reality_check_spa``).

    The token name keeps the ``spa`` suffix it was registered under. Renaming it to
    match ``WHITE_RC_STUDENTIZED`` would silently orphan every cache entry written
    against the old name, which is a D3 invalidation event with no correctness to
    buy for it — the statistic did not change, only what this module calls it.

    The VERSION does move, and has to: the default resampling scheme, the treatment
    of a degenerate family, the finiteness contract and the c/0 convention all change
    the output for identical inputs, so a cache entry written under v1 must not be
    served for a v2 call (D3/EC4).

    Deferred import and an external call site, for the same reason as every other
    ``ensure_*_registered`` in this package: importing ``src.core`` at module scope
    re-enters a partially initialized ``src.simulation``.
    """
    from src.core.cache.algo_registry import register_algo_token

    register_algo_token("reality_check_spa", "v2")


@dataclass(frozen=True)
class RealityCheckResult:
    """One Reality Check run, studentized or not.

    ``selected_index`` is REPORTED, not tested: the p-value is about the maximum
    over all models, and naming the winner is a description of the observed data,
    not a hypothesis this result has evidence for. Reading it as "model k is
    significant at p" re-introduces exactly the winner's curse this construction
    exists to remove.

    ``null_argmax`` records which column achieved each replicate's maximum. It is
    the direct evidence that the selection was re-made every time rather than
    frozen, which is the one thing distinguishing this from the best-vs-rest
    family.

    ``deterministic_columns`` lists the columns whose observed statistic is
    ``+/-inf``: a zero-variance column with a non-zero mean, i.e. a model that beats
    (or loses to) the benchmark by an exact constant every single period.
    ``deterministic_edge`` says whether the SELECTED column is one of them, and it is
    the flag that has to be read before the p-value is: an infinite statistic wins
    the maximum against any finite null draw, so its p-value is the floor
    ``1 / (n_bootstrap + 1)`` by CONSTRUCTION rather than by resampling. That is the
    arithmetically correct verdict for a deterministic edge — but the number is a
    consequence of the degeneracy, not evidence accumulated against a null, and a
    result that does not say so invites it to be read as the latter.
    """

    p_value: float
    p_min: float
    observed_statistic: float
    null_statistics: np.ndarray
    null_argmax: np.ndarray
    shared_row_indices: np.ndarray
    selected_index: int
    n_models: int
    n_bootstrap: int
    n_valid: int
    studentized: bool
    method: str
    resampling_method: str
    deterministic_columns: Tuple[int, ...]
    deterministic_edge: bool


@dataclass(frozen=True)
class _ObservedSide:
    """Observed per-column means, scales and statistics of a Reality Check run."""

    means: np.ndarray
    scales: np.ndarray
    statistics: np.ndarray
    deterministic_columns: Tuple[int, ...]


def reality_check_p_value(
    performance_differentials: np.ndarray,
    n_bootstrap: int = 1000,
    studentized: bool = True,
    method: str = "residual_bootstrap",
    block_size: Optional[int] = None,
    random_state: Optional[int] = None,
) -> RealityCheckResult:
    """Test whether the BEST of several models beats the benchmark.

    Args:
        performance_differentials: (n_obs, n_models). Column s is the per-period
            performance of model s MINUS the benchmark's. The caller forms these,
            because what counts as the benchmark is the caller's hypothesis: a
            buy-and-hold series, a zero column for "any positive edge at all", or
            another strategy.
        n_bootstrap: Number of replicates.
        studentized: the studentized statistic when True (the default - comparable
            across models with different variances), White's raw Reality Check
            when False.
        method: Row-index scheme, one of ``NULL_METHODS`` except ``permutation``,
            which is inadmissible here (see Raises). Defaults to
            ``residual_bootstrap``, which is the scheme the calibration study
            measured (``tests/calibration/test_p7b_power.py``) and the one
            ``BootstrapNullGenerator`` defaults to, so the production panel and
            this construction resample the same way unless a caller says
            otherwise. ``block_bootstrap`` is circular (Politis-Romano) and keeps
            serial dependence, which a returns series essentially always has; it
            is available on request and its size has NOT been measured
            independently.
        block_size: Block length for ``block_bootstrap`` (default O(n^{1/3})).
        random_state: Root seed. The panel is an exact function of it.

    Returns:
        A frozen ``RealityCheckResult`` carrying ONE p-value for the family.

    Raises:
        ValueError: on a non-2D matrix, fewer than two models, fewer than two
            observations, a non-finite entry anywhere in the matrix, a non-positive
            replicate count, an unknown resampling method, ``method='permutation'``
            (order-invariant statistic, see the guard's own message), or a matrix in
            which EVERY column has zero variance.
    """
    differentials = _validated_differentials(performance_differentials)
    n_obs, n_models = differentials.shape
    block_size = _validated_resampling_arguments(n_bootstrap, method, block_size, n_obs)

    root_seed = int(random_state) if random_state is not None else int(np.random.SeedSequence().entropy)

    observed = _observed_side(differentials, studentized)

    selected_index = int(np.nanargmax(observed.statistics))
    observed_statistic = float(observed.statistics[selected_index])

    shared_row_indices, resampled_means = _resample_column_means(
        differentials, n_bootstrap, method, block_size, root_seed
    )
    null_statistics, null_argmax = _null_maxima(resampled_means, observed, studentized, n_obs)

    resampling_result = resampling_p_value(
        observed=observed_statistic,
        null_stats=null_statistics,
        alternative=Alternative.GREATER,
        n_attempted=n_bootstrap,
    )

    shared_row_indices.setflags(write=False)
    null_statistics.setflags(write=False)
    null_argmax.setflags(write=False)

    return RealityCheckResult(
        p_value=resampling_result.p_value,
        p_min=resampling_result.p_min,
        observed_statistic=observed_statistic,
        null_statistics=null_statistics,
        null_argmax=null_argmax,
        shared_row_indices=shared_row_indices,
        selected_index=selected_index,
        n_models=n_models,
        n_bootstrap=n_bootstrap,
        n_valid=resampling_result.n_valid,
        studentized=studentized,
        method=WHITE_RC_STUDENTIZED if studentized else WHITE_REALITY_CHECK,
        resampling_method=method,
        deterministic_columns=observed.deterministic_columns,
        deterministic_edge=selected_index in observed.deterministic_columns,
    )


def _validated_differentials(performance_differentials: np.ndarray) -> np.ndarray:
    """The differentials as a float matrix, refused unless 2-D, at least 2x2 and finite."""
    differentials = np.asarray(performance_differentials, dtype=float)
    if differentials.ndim != 2:
        raise ValueError("performance_differentials must be 2-dimensional (n_obs x n_models)")

    n_obs, n_models = differentials.shape
    if n_models < 2:
        raise ValueError(
            f"the Reality Check compares the BEST of several models against a benchmark, so it needs at "
            f"least 2 models, got {n_models}. A single model needs no selection correction — test it directly."
        )
    if n_obs < 2:
        raise ValueError(
            f"performance_differentials needs at least 2 observations for a column to have a variance, got "
            f"{n_obs}. One observation gives no scale to studentize by and nothing for a resampling scheme "
            "to resample."
        )
    # The finiteness contract, BEFORE any statistic is formed. Corrupt data and a
    # degenerate model are different problems and get different answers: a
    # zero-variance column is a MODEL that tracks the benchmark, and it costs only
    # itself; a NaN or an inf in the differentials is DATA the caller has to fix, and
    # no p-value computed from the rest of the matrix is an answer to the question
    # that was asked. Without this the nanmax pair silently dropped the corrupt
    # column from both sides of the maximum and returned a confident p-value over a
    # smaller family, with n_models unreduced and n_valid == n_bootstrap — nothing in
    # the result said a model had disappeared.
    non_finite_columns = np.flatnonzero(~np.all(np.isfinite(differentials), axis=0))
    if non_finite_columns.size:
        counts = ", ".join(
            f"column {int(index)} ({int(np.count_nonzero(~np.isfinite(differentials[:, index])))} of {n_obs})"
            for index in non_finite_columns
        )
        raise ValueError(
            f"performance_differentials holds non-finite values in {non_finite_columns.size} of {n_models} "
            f"columns: {counts}. This is corrupt DATA, not a degenerate model: a zero-variance column is a "
            "model that tracks the benchmark exactly and costs only the replicates it appears in, but a NaN "
            "or an infinite differential has no performance to compare, and dropping it silently would "
            "answer a question about a smaller family than the one that was asked. Repair or remove the "
            "series and call again."
        )

    return differentials


def _validated_resampling_arguments(n_bootstrap: int, method: str, block_size: Optional[int], n_obs: int) -> int:
    """Check the replicate count and row-index scheme; returns the effective block size."""
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}")
    if method not in NULL_METHODS:
        raise ValueError(f"method must be one of {NULL_METHODS}, got {method!r}")
    if method == "permutation":
        raise ValueError(
            "method='permutation' is inadmissible for the Reality Check: its statistic is a column MEAN, "
            "which is order-invariant. The permutation variant only reorders the rows, and the shared row "
            "index applies that one reordering to every column, so every replicate reproduces every observed "
            "column mean exactly, the recentered null collapses to a point mass at 0, and the p-value is the "
            "floor 1/(n_bootstrap + 1) for ANY positive observed maximum — a guaranteed rejection rather than "
            "a test. Use 'residual_bootstrap' (the default), or 'block_bootstrap' when the rows are serially "
            "dependent. This is the same admissibility rule BootstrapNullGenerator.generate_null_panel "
            "enforces for an order-invariant hypothesis family."
        )

    if block_size is None:
        block_size = default_block_size(n_obs)
    if not 1 <= block_size <= n_obs:
        raise ValueError(f"block_size must be in [1, {n_obs}], got {block_size}")
    return block_size


def _observed_side(differentials: np.ndarray, studentized: bool) -> _ObservedSide:
    """Per-column means, scales and observed statistics, with the c/0 and 0/0
    degeneracies resolved; refused when every column has zero variance."""
    n_obs, n_models = differentials.shape
    observed_means = differentials.mean(axis=0)
    if studentized:
        # The scale is fixed at its OBSERVED value and reused by every replicate.
        # Re-estimating it per replicate would put a random denominator under a
        # random numerator and inflate the null's tail.
        scales = differentials.std(axis=0, ddof=1) / np.sqrt(n_obs)
    else:
        scales = np.ones(n_models)

    observed_statistics = np.divide(
        observed_means,
        scales,
        out=np.full(n_models, np.nan),
        where=scales > 0,
    ) * (np.sqrt(n_obs) if not studentized else 1.0)

    # ``studentize``'s convention, and for the same reason it exists there: c/0 and
    # 0/0 are different degeneracies. A zero-variance column with a NON-ZERO mean
    # beats the benchmark by an exact constant every period — a deterministic edge —
    # and reporting it as +/-inf rather than folding it into NaN is what makes the
    # verdict independent of the constant's binary representation. An exact binary
    # fraction leaves a ddof=1 deviation of exactly 0 (dropped, when both were NaN);
    # a decimal one leaves ~1e-18 and studentizes to ~1e17 (always wins). Same model,
    # opposite verdict, decided by float representation. Both are +inf-or-huge now.
    deterministic = (scales == 0) & (observed_means != 0.0)
    observed_statistics[deterministic] = np.copysign(np.inf, observed_means[deterministic])
    deterministic_columns = tuple(int(index) for index in np.flatnonzero(deterministic))

    if np.all(scales == 0):
        undefined = ", ".join(str(int(index)) for index in np.flatnonzero(~deterministic))
        constant = ", ".join(str(index) for index in deterministic_columns)
        raise ValueError(
            f"every one of the {n_models} columns of performance_differentials has zero variance, so there "
            "is no maximum to test and no scale to studentize by. Two distinct causes, both present here or "
            f"not: columns [{undefined or 'none'}] are 0/0 — constant AND equal to the benchmark on "
            f"average, so they have no statistic at all — and columns [{constant or 'none'}] are c/0, a "
            "non-zero constant over a zero scale, which is a deterministic edge reported as +/-inf. A "
            "single constant column costs only itself; a matrix made entirely of them leaves nothing to "
            "select between, because selection is the whole construction."
        )

    return _ObservedSide(
        means=observed_means,
        scales=scales,
        statistics=observed_statistics,
        deterministic_columns=deterministic_columns,
    )


def _resample_column_means(
    differentials: np.ndarray, n_bootstrap: int, method: str, block_size: int, root_seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Shared row indices (n_bootstrap, n_obs) and the resampled column means (n_bootstrap, n_models)."""
    n_obs, n_models = differentials.shape

    # The (n_bootstrap, n_obs, n_models) gather is the transient this construction
    # would otherwise blow up on — 403 MB at the defaults with ten years of daily
    # bars and twenty models — so it is chunked under P7a's working-set budget, one
    # code path for every problem size (D6). Chunking is a memory strategy and
    # nothing else: each replicate's mean depends only on its own rows, so the
    # chunked and unchunked panels are bit-identical.
    shared_row_indices = np.empty((n_bootstrap, n_obs), dtype=np.int64)
    resampled_means = np.empty((n_bootstrap, n_models))
    chunk = null_panel_chunk_size(n_obs, n_models, n_bootstrap)
    for start in range(0, n_bootstrap, chunk):
        stop = min(start + chunk, n_bootstrap)
        for replicate in range(start, stop):
            shared_row_indices[replicate, :] = draw_shared_row_index(
                replicate_rng(root_seed, replicate), n_obs, method, block_size
            )
        resampled_means[start:stop] = differentials[shared_row_indices[start:stop], :].mean(axis=1)
    return shared_row_indices, resampled_means


def _null_maxima(
    resampled_means: np.ndarray, observed: _ObservedSide, studentized: bool, n_obs: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-replicate maximum of the recentered, scaled column means and the column achieving it."""
    observed_means = observed.means
    scales = observed.scales

    # Recenter each column FIRST, then maximize. Reversing the two is the invalid
    # hybrid: it subtracts an observed maximum from a resampled maximum, folding
    # the null around zero and flooring it at -observed.
    centered = resampled_means - observed_means[np.newaxis, :]
    null_columns = np.divide(
        centered,
        scales[np.newaxis, :],
        out=np.full(centered.shape, np.nan),
        where=scales[np.newaxis, :] > 0,
    ) * (np.sqrt(n_obs) if not studentized else 1.0)

    # nanmax/nanargmax, matching the observed side element for element. A
    # zero-variance column's null is 0/0 in EVERY replicate — its resampled mean is
    # the same constant, so the recentered numerator is exactly 0 — and np.max would
    # propagate that NaN into every replicate maximum: n_valid = 0 and p = 1.0 for a
    # family that may hold a decisive edge in another column. A degenerate column
    # costs the replicates it appears in, never the family — the all-degenerate
    # case is refused above rather than reaching an all-NaN slice here. This is safe
    # against silent family-shrinking only because the finiteness contract at entry
    # has already refused non-finite DATA; what nanmax skips here is degeneracy the
    # observed side skipped too, never a column the caller still believes is in.
    null_statistics = np.nanmax(null_columns, axis=1)
    null_argmax = np.nanargmax(null_columns, axis=1)
    return null_statistics, null_argmax
