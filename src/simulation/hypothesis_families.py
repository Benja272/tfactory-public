"""
Hypothesis Families for Multiple Testing

This module defines different families of hypotheses commonly tested in trading
strategy validation, including returns vs zero, pairwise strategy comparisons,
and best vs rest comparisons.
"""

import re
import warnings
from dataclasses import dataclass
from itertools import combinations
from typing import List, Optional, Tuple

import numpy as np
import scipy.stats as stats

from src.simulation.gpu_backend import ArrayLike, cp, gpu_device_available

# Cap on the working set of one chunk's (chunk, n_obs, n_columns) float64 gather.
# The chunk size is derived from this budget, so the TRANSIENT gather stays bounded
# at every problem size and there is never a reason to branch on the problem size
# (D6). The panel it builds is not bounded by it: shared_row_indices is a full
# (n_bootstrap, n_obs) int64 array and the estimate/scale arrays are full
# (n_bootstrap, n_hypotheses), all retained for the caller.
NULL_PANEL_WORKING_SET_BYTES = 128 * 1024 * 1024

# The three resampling variants. `permutation` is admissible only for a family
# whose statistic genuinely depends on row order (see generate_null_panel).
NULL_METHODS = ("permutation", "residual_bootstrap", "block_bootstrap")


def ensure_shared_index_null_token_registered() -> None:
    """Idempotently register the P7a cache token (`shared_index_null`).

    v2 since P7b: `block_bootstrap` became the CIRCULAR scheme (7b.10b), which
    emits a different row-index stream for identical inputs, so a panel cached
    under v1 is not the panel this generator now produces. No production path uses
    the block variant today, which is exactly why the bump is cheap — and why
    leaving it at v1 would be a silent correctness hole the first time one does
    (D3/EC4).

    The import lives inside the function and the call site is
    `src/simulation/__init__.py` (after every submodule has loaded), following the
    P3 convention: importing `src.core` at this module's scope re-enters a
    partially initialized `src.simulation` through `src/core/tester.py` and
    poisons `sys.modules`.
    """
    from src.core.cache.algo_registry import register_algo_token

    register_algo_token("shared_index_null", "v2")


@dataclass
class HypothesisFamily:
    """Definition of a hypothesis family for multiple testing.

    ``null_values`` is the value each hypothesis is tested AGAINST, in hypothesis
    order — 0.0 for a difference, ``null_mean`` for returns-vs-zero, the threshold
    for a significance level. It is carried as data because the null panel needs
    it and the only other way to get it is to parse it back out of the hypothesis
    STRINGS, which is how a non-zero ``null_mean`` came to be unsupported: the
    generator could not recover it, so it assumed 0 and the input guard refused
    every matrix that disagreed.

    ``order_invariant_statistic`` declares whether the family's test statistic is
    invariant under a reordering of a column's rows. Every family built here
    studentizes a mean, so it is, and the ``permutation`` null variant
    is inadmissible for it (see ``BootstrapNullGenerator.generate_null_panel``).
    The default is the invariant case so an undeclared family fails closed.
    """

    name: str
    hypotheses: List[str]
    test_statistics: np.ndarray
    descriptions: List[str]
    null_hypotheses: List[str]
    null_values: np.ndarray
    order_invariant_statistic: bool = True


class HypothesisFamilies:
    """
    Factory class for creating different types of hypothesis families
    commonly used in trading strategy validation.
    """

    @staticmethod
    def _to_numpy(array: ArrayLike) -> np.ndarray:
        """Convert array to numpy for final results."""
        if hasattr(array, "get"):
            return array.get()  # type: ignore
        return np.asarray(array)

    @staticmethod
    def returns_vs_zero(
        returns_matrix: ArrayLike, strategy_names: Optional[List[str]] = None, null_mean: float = 0.0
    ) -> HypothesisFamily:
        """
        Test each strategy's returns against zero (or specified null mean).

        Args:
            returns_matrix: Returns data (N x S) where N=observations, S=strategies
            strategy_names: Optional names for strategies
            null_mean: Null hypothesis mean (default 0.0)

        Returns:
            HypothesisFamily with test statistics for each strategy
        """
        # Convert to numpy for processing
        returns_matrix = HypothesisFamilies._to_numpy(returns_matrix)

        if len(returns_matrix.shape) != 2:
            raise ValueError("returns_matrix must be 2-dimensional (N x S)")

        n_obs, n_strategies = returns_matrix.shape

        if strategy_names is None:
            strategy_names = [f"Strategy_{i + 1}" for i in range(n_strategies)]
        elif len(strategy_names) != n_strategies:
            raise ValueError("Number of strategy names must match number of strategies")

        # Compute t-statistics for each strategy using scipy
        test_statistics = np.zeros(n_strategies)
        hypotheses = []
        descriptions = []
        null_hypotheses = []

        for i in range(n_strategies):
            strategy_returns = returns_matrix[:, i]

            # Use scipy.stats for t-test
            t_stat = stats.ttest_1samp(strategy_returns, null_mean)
            test_statistics[i] = t_stat.__getattribute__("statistic")

            hypotheses.append(f"H_{i + 1}: μ_{strategy_names[i]} ≠ {null_mean}")
            descriptions.append(f"{strategy_names[i]} mean return significantly different from {null_mean}")
            null_hypotheses.append(f"H0_{i + 1}: μ_{strategy_names[i]} = {null_mean}")

        return HypothesisFamily(
            name="Returns vs Zero",
            hypotheses=hypotheses,
            test_statistics=test_statistics,
            descriptions=descriptions,
            null_hypotheses=null_hypotheses,
            null_values=np.full(n_strategies, float(null_mean)),
        )

    @staticmethod
    def pairwise_comparisons(
        returns_matrix: ArrayLike, strategy_names: Optional[List[str]] = None, comparison_type: str = "all_pairs"
    ) -> HypothesisFamily:
        """
        Test pairwise differences between strategies.

        Args:
            returns_matrix: Returns data (N x S) where N=observations, S=strategies
            strategy_names: Optional names for strategies
            comparison_type: 'all_pairs' or 'vs_first' (compare all vs first strategy)

        Returns:
            HypothesisFamily with test statistics for each pairwise comparison
        """
        # Convert to numpy for processing
        returns_matrix = HypothesisFamilies._to_numpy(returns_matrix)

        if len(returns_matrix.shape) != 2:
            raise ValueError("returns_matrix must be 2-dimensional (N x S)")

        n_obs, n_strategies = returns_matrix.shape

        if strategy_names is None:
            strategy_names = [f"Strategy_{i + 1}" for i in range(n_strategies)]
        elif len(strategy_names) != n_strategies:
            raise ValueError("Number of strategy names must match number of strategies")

        test_statistics = []
        hypotheses = []
        descriptions = []
        null_hypotheses = []

        if comparison_type == "all_pairs":
            # All pairwise comparisons
            for i, j in combinations(range(n_strategies), 2):
                diff = returns_matrix[:, i] - returns_matrix[:, j]

                # Use scipy.stats for paired t-test
                t_stat, p_value = stats.ttest_1samp(diff, 0.0)
                test_statistics.append(t_stat)

                hypotheses.append(f"H_{i + 1}_{j + 1}: μ_{strategy_names[i]} ≠ μ_{strategy_names[j]}")
                descriptions.append(f"{strategy_names[i]} vs {strategy_names[j]} mean difference")
                null_hypotheses.append(f"H0_{i + 1}_{j + 1}: μ_{strategy_names[i]} = μ_{strategy_names[j]}")

        elif comparison_type == "vs_first":
            # Compare all strategies vs the first one
            baseline_returns = returns_matrix[:, 0]
            baseline_name = strategy_names[0]

            for i in range(1, n_strategies):
                diff = returns_matrix[:, i] - baseline_returns

                # Use scipy.stats for paired t-test
                t_stat, p_value = stats.ttest_1samp(diff, 0.0)
                test_statistics.append(t_stat)

                hypotheses.append(f"H_{i + 1}: μ_{strategy_names[i]} ≠ μ_{baseline_name}")
                descriptions.append(f"{strategy_names[i]} vs {baseline_name} (baseline)")
                null_hypotheses.append(f"H0_{i + 1}: μ_{strategy_names[i]} = μ_{baseline_name}")

        else:
            raise ValueError("comparison_type must be 'all_pairs' or 'vs_first'")

        return HypothesisFamily(
            name=f"Pairwise Comparisons ({comparison_type})",
            hypotheses=hypotheses,
            test_statistics=np.array(test_statistics),
            descriptions=descriptions,
            null_hypotheses=null_hypotheses,
            null_values=np.zeros(len(test_statistics)),
        )

    @staticmethod
    def best_vs_rest(
        returns_matrix: ArrayLike, strategy_names: Optional[List[str]] = None, metric: str = "mean"
    ) -> HypothesisFamily:
        """
        Test the best performing strategy against all others.

        The "best" column is chosen by looking at the same data the hypotheses are
        then tested on, and this family does NOT account for that selection. Each
        hypothesis is a fixed pairwise contrast conditional on the winner, so the
        null it is tested against is the null of THAT contrast, not the null of
        "the best of S strategies beats the rest". The p-values are therefore
        optimistic by the winner's curse, and the size of that optimism grows with
        the number of strategies.

        A test that does account for the selection is a different construction
        (White's Reality Check / Hansen's SPA: impose the null in the resampling,
        re-select the argmax on every replicate, and compare ONE max-advantage
        statistic against that null, with no subtraction of the observed maximum).
        It lives in ``src/simulation/reality_check.py`` and is deliberately not
        blended into this one — the two cannot share a null, and this family's
        p-values stay optimistic on purpose rather than being silently corrected
        by a procedure answering a different question.

        Args:
            returns_matrix: Returns data (N x S) where N=observations, S=strategies
            strategy_names: Optional names for strategies
            metric: Metric to determine "best" ('mean', 'sharpe', 'sortino')

        Returns:
            HypothesisFamily with test statistics comparing best vs each other strategy
        """
        # Convert to numpy for processing
        returns_matrix = HypothesisFamilies._to_numpy(returns_matrix)

        if len(returns_matrix.shape) != 2:
            raise ValueError("returns_matrix must be 2-dimensional (N x S)")

        n_obs, n_strategies = returns_matrix.shape

        if strategy_names is None:
            strategy_names = [f"Strategy_{i + 1}" for i in range(n_strategies)]
        elif len(strategy_names) != n_strategies:
            raise ValueError("Number of strategy names must match number of strategies")

        # Determine best strategy based on metric
        if metric == "mean":
            strategy_scores = np.mean(returns_matrix, axis=0)
        elif metric == "sharpe":
            means = np.mean(returns_matrix, axis=0)
            stds = np.std(returns_matrix, axis=0, ddof=1)
            strategy_scores = np.where(stds > 0, means / stds, 0)
        elif metric == "sortino":
            means = np.mean(returns_matrix, axis=0)
            downside_returns = np.minimum(returns_matrix, 0)
            downside_stds = np.std(downside_returns, axis=0, ddof=1)
            strategy_scores = np.where(downside_stds > 0, means / downside_stds, 0)
        else:
            raise ValueError("metric must be 'mean', 'sharpe', or 'sortino'")

        best_idx = np.argmax(strategy_scores)
        best_name = strategy_names[best_idx]
        best_returns = returns_matrix[:, best_idx]

        test_statistics = []
        hypotheses = []
        descriptions = []
        null_hypotheses = []

        # Compare best strategy vs all others
        for i in range(n_strategies):
            if i == best_idx:
                continue  # Skip self-comparison

            diff = best_returns - returns_matrix[:, i]

            # Use scipy.stats for one-sided t-test
            t_stat, p_value = stats.ttest_1samp(diff, 0.0)
            test_statistics.append(t_stat)

            hypotheses.append(f"H_{i + 1}: μ_{best_name} > μ_{strategy_names[i]}")
            descriptions.append(f"{best_name} (best by {metric}) vs {strategy_names[i]}")
            null_hypotheses.append(f"H0_{i + 1}: μ_{best_name} ≤ μ_{strategy_names[i]}")

        return HypothesisFamily(
            name=f"Best vs Rest (best by {metric}: {best_name})",
            hypotheses=hypotheses,
            test_statistics=np.array(test_statistics),
            descriptions=descriptions,
            null_hypotheses=null_hypotheses,
            null_values=np.zeros(len(test_statistics)),
        )

    @staticmethod
    def significance_levels(
        returns_matrix: ArrayLike,
        strategy_names: Optional[List[str]] = None,
        significance_thresholds: List[float] = [0.01, 0.02, 0.03],
    ) -> HypothesisFamily:
        """
        Test if each strategy's returns exceed multiple significance levels.

        Args:
            returns_matrix: Returns data (N x S) where N=observations, S=strategies
            strategy_names: Optional names for strategies
            significance_thresholds: List of return thresholds to test against

        Returns:
            HypothesisFamily with test statistics for each strategy at each threshold
        """
        # Convert to numpy for processing
        returns_matrix = HypothesisFamilies._to_numpy(returns_matrix)

        if len(returns_matrix.shape) != 2:
            raise ValueError("returns_matrix must be 2-dimensional (N x S)")

        n_obs, n_strategies = returns_matrix.shape

        if strategy_names is None:
            strategy_names = [f"Strategy_{i + 1}" for i in range(n_strategies)]
        elif len(strategy_names) != n_strategies:
            raise ValueError("Number of strategy names must match number of strategies")

        test_statistics = []
        hypotheses = []
        descriptions = []
        null_hypotheses = []
        null_values = []

        for i in range(n_strategies):
            strategy_returns = returns_matrix[:, i]

            for threshold in significance_thresholds:
                # Use scipy.stats for one-sample t-test against threshold
                t_stat, p_value = stats.ttest_1samp(strategy_returns, threshold)
                test_statistics.append(t_stat)
                null_values.append(float(threshold))

                hypotheses.append(f"H_{i + 1}_{threshold}: μ_{strategy_names[i]} > {threshold}")
                descriptions.append(f"{strategy_names[i]} mean return > {threshold}")
                null_hypotheses.append(f"H0_{i + 1}_{threshold}: μ_{strategy_names[i]} ≤ {threshold}")

        return HypothesisFamily(
            name="Multiple Significance Levels",
            hypotheses=hypotheses,
            test_statistics=np.array(test_statistics),
            descriptions=descriptions,
            null_hypotheses=null_hypotheses,
            null_values=np.array(null_values),
        )


@dataclass(frozen=True)
class SharedIndexNullPanel:
    """One resampled null panel, with the row indices that produced it.

    The panel is the P7a → P7b contract. It carries both the raw statistic matrix
    every current caller consumes and the Clarke-Romano-Wolf Eq. 5 ingredients
    (``null_estimates``, ``null_scales``, ``observed_estimates``) so a step-down
    procedure never has to fork its own null.

    ONE centering convention, and the generator owns it. ``generate_null_panel``
    takes the RAW matrix the family was built from, resamples that matrix
    untouched, and imposes the null exactly once, by subtracting the observed
    estimate at the studentization step: Eq. 5, ``(theta* - theta) / sigma*``. A
    caller must never center first — see the guard in ``generate_null_panel``.

    Two consequences worth stating, because both are load-bearing:

    - The null distribution of a studentized statistic does not depend on the
      value being hypothesised, so there is only ONE array to compute.
      ``studentized_null_statistics`` is therefore a read-only view of
      ``null_statistics`` rather than a second field. P7a expected the two to
      diverge once a non-zero null value was supported; with that support now in
      place (a family carries its own ``null_values``), they do NOT, and the reason
      is worth stating: Eq. 5 centers the null on theta-hat, the OBSERVED estimate,
      never on the hypothesised value. Change the null value and only the observed
      side moves. Both names are kept because they answer different questions, and
      the view — rather than the same buffer bound twice — is what stops an
      in-place write to one from rewriting the other. Every array this panel emits
      is read-only for the same reason; ``frozen=True`` freezes the attribute
      bindings, not the buffers.
    - Because the null subtracts the observed estimate, it is invariant to a
      constant shift of the input columns. The observed side is not, which is why
      the input convention is enforced rather than merely documented.

    Shapes, with B replicates, S hypotheses and n observations:

    - ``shared_row_indices`` (B, n): the ONE row index drawn per replicate. Every
      column of the replicate is indexed by this exact vector, which is what keeps
      cross-strategy dependence alive under the null.
    - ``null_estimates`` (B, S): the per-replicate point estimate theta-hat-star,
      on the RAW scale (not yet null-imposed).
    - ``null_scales`` (B, S): its standard error sigma-hat-star.
    - ``null_statistics`` (B, S): the null distribution of the test statistic,
      ``(theta* - theta) / sigma*``, located at 0.
    - ``observed_estimates`` (S,): theta-hat on the matrix handed to the generator.
    - ``observed_scales`` (S,): its standard error sigma-hat.
    - ``observed_statistics`` (S,): ``(theta-hat - null value) / sigma-hat``, so a
      step-down procedure never recomputes the observed side of the comparison.
      Equal to ``scipy.stats.ttest_1samp`` and to the family's own
      ``test_statistics``, which the generator verifies before doing any work.
    - ``studentized_null_statistics`` (B, S): Eq. 5, ``(theta* - theta) / sigma*``.
    """

    method: str
    generator: str
    generator_version: str
    root_seed: int
    n_attempted: int
    shared_row_indices: np.ndarray
    null_estimates: np.ndarray
    null_scales: np.ndarray
    null_statistics: np.ndarray
    observed_estimates: np.ndarray
    observed_scales: np.ndarray
    observed_statistics: np.ndarray

    @property
    def studentized_null_statistics(self) -> np.ndarray:
        """Eq. 5, ``(theta* - theta) / sigma*`` — a read-only view of ``null_statistics``.

        The two carry the same numbers for every family currently supported, for
        the reason given above. A separate object, so neither name can be used to
        write through to the other.
        """
        return self.null_statistics.view()


def replicate_rng(root_seed: int, replicate: int) -> np.random.Generator:
    """Generator for one replicate, a PURE function of (root_seed, replicate).

    ``spawn_key`` derives the child sequence without mutating anything, so
    replicate ``b`` is reproducible on its own and chunk boundaries cannot shift
    the stream. ``SeedSequence.spawn()`` would advance shared state and make the
    draw depend on how the work was batched.
    """
    return np.random.default_rng(np.random.SeedSequence(entropy=root_seed, spawn_key=(replicate,)))


def default_block_size(n_obs: int) -> int:
    """Block length for the block-bootstrap variant: O(n^{1/3})."""
    return max(1, int(2.0 * (n_obs ** (1 / 3))))


def draw_shared_row_index(rng: np.random.Generator, n_obs: int, method: str, block_size: int) -> np.ndarray:
    """Draw the single row index vector a replicate applies to EVERY column.

    Row-level resampling is what makes the null exact for a panel: the
    exchangeable unit is the row, so reusing one index across columns preserves
    the cross-sectional dependence (Anderson 2001; White 2000; Hansen 2005).

    ``block_bootstrap`` is the CIRCULAR scheme (Politis & Romano 1992): starts are
    drawn on the whole of [0, n) and blocks wrap around the end of the series with
    a modulo. The moving-block scheme it replaces drew starts on [0, n - b], so the
    first and last b-1 rows were covered by fewer blocks than interior rows and a
    replicate's mean was a re-weighted sample mean rather than theta-hat. That
    displaced the null's mean by a MEAN-ZERO, data-dependent amount with standard
    deviation sqrt(2b/3n) in t-units (0.19 at n=200) — data-dependent, so no
    number of replicates removed it. Wrapping gives every row exactly b covering
    block positions, and the displacement is gone rather than smaller.

    The price is that a wrapped block joins the end of the series to its start, so
    the pair straddling the seam is not a real consecutive pair. That costs one
    spurious adjacency per wrapped block against a block length of b, and it is the
    standard trade the circular scheme makes.
    """
    if method == "permutation":
        return rng.permutation(n_obs)
    if method == "residual_bootstrap":
        return rng.integers(0, n_obs, size=n_obs)
    if method == "block_bootstrap":
        n_blocks = int(np.ceil(n_obs / block_size))
        starts = rng.integers(0, n_obs, size=n_blocks)
        return ((starts[:, None] + np.arange(block_size)[None, :]) % n_obs).ravel()[:n_obs]
    raise ValueError(f"method must be one of {NULL_METHODS}, got {method!r}")


def null_panel_chunk_size(n_obs: int, n_columns: int, n_bootstrap: int) -> int:
    """Replicates per chunk, derived from the memory budget, never from a threshold."""
    per_replicate_bytes = max(1, n_obs * n_columns * 8)
    return max(1, min(n_bootstrap, NULL_PANEL_WORKING_SET_BYTES // per_replicate_bytes))


def batch_estimates(series_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Point estimates and standard errors for a (C, n, S) batch of series.

    Fully array-wise: mean and ddof=1 standard deviation over the observation
    axis. This is the same arithmetic ``scipy.stats.ttest_1samp`` performs, with
    no per-column scipy call.
    """
    n_obs = series_batch.shape[1]
    estimates = series_batch.mean(axis=1)
    scales = series_batch.std(axis=1, ddof=1) / np.sqrt(n_obs)
    return estimates, scales


def studentize(estimates: np.ndarray, scales: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """``(estimate - center) / scale``, reporting a degenerate scale as scipy does.

    A zero-variance series has no finite t-statistic, and there are two cases,
    which ``scipy.stats.ttest_1samp`` distinguishes and this function must too,
    because ``BootstrapNullGenerator._reject_inconsistent_input`` compares the two
    element by element: a non-zero numerator over a zero scale is +/-inf, and only
    0/0 is NaN. Collapsing both to NaN made the guard refuse a legitimate matrix —
    two strategies differing by an exact constant — with an error blaming
    pre-centering.

    Neither value is dropped here, and what happens downstream changed in P7b. It
    used to be that the step-down consumer took ``np.max`` over the remaining
    columns and then ``np.quantile`` of that maximum, both of which propagate NaN,
    so a single 0/0 column produced a NaN critical value and suppressed every
    rejection in the whole family. Removing the quantile was not enough on its own —
    the plain ``np.max`` over the remaining columns propagated it just as
    thoroughly, into every replicate's extremum at every step — so
    ``romano_wolf_stepdown`` now EXCLUDES a hypothesis with no orderable statistic
    or no finite null draw from the walk entirely and reports it as a non-verdict
    (``_degenerate_hypotheses``). Sporadic non-finite draws inside a usable column
    remain FAILED replicates, excluded from the count and the denominator (DG2) and
    from the critical value's order statistic. A degenerate column therefore costs
    itself — visibly, through the panel's admission warning and a NaN adjusted
    p-value — instead of silently deciding the family. It is still a data problem
    the caller has to notice; it is no longer one that hides.
    """
    shape = np.broadcast(estimates, scales).shape
    numerators = np.broadcast_to(np.asarray(estimates - centers, dtype=float), shape)
    denominators = np.broadcast_to(np.asarray(scales, dtype=float), shape)
    statistics = np.divide(numerators, denominators, out=np.full(shape, np.nan), where=denominators > 0)
    degenerate = (denominators == 0) & (numerators != 0)
    statistics[degenerate] = np.copysign(np.inf, numerators[degenerate])
    return statistics


@dataclass(frozen=True)
class _ObservedSide:
    """Observed-sample quantities of a null panel (best-vs-rest index, estimates, scales, Eq. 5 statistics)."""

    best_index: Optional[int]
    estimates: np.ndarray
    scales: np.ndarray
    statistics: np.ndarray


@dataclass(frozen=True)
class _NullReplicates:
    """Raw replicate output of a null panel before Eq. 5 studentization."""

    shared_row_indices: np.ndarray
    null_estimates: np.ndarray
    null_scales: np.ndarray


class BootstrapNullGenerator:
    """
    Generate shared-index bootstrap null panels for hypothesis families.

    Every replicate draws ONE row index and applies it to every column, so the
    joint law of the panel survives resampling. Generation is chunked with a
    memory-derived chunk size: one code path for every problem size.
    """

    def __init__(self, random_state: Optional[int] = None, use_gpu: bool = True):
        """
        Initialize bootstrap null generator.

        Args:
            random_state: Root seed. Panels are an exact function of it; the
                global ``np.random`` state is never read or written.
            use_gpu: Whether to use GPU acceleration
        """
        self.random_state = random_state
        # GPU only if requested AND a real CUDA device is present; otherwise CPU (numpy).
        self.use_gpu = use_gpu and gpu_device_available()
        self.root_seed = int(random_state) if random_state is not None else int(np.random.SeedSequence().entropy)

    def _to_device(self, array: np.ndarray) -> ArrayLike:
        """Move array to appropriate device."""
        if self.use_gpu:
            return cp.asarray(array)
        return array

    def _to_cpu(self, array: ArrayLike) -> np.ndarray:
        """Move array back to CPU."""
        if hasattr(array, "get"):
            return array.get()  # type: ignore
        return np.asarray(array)

    def generate_null_distribution(
        self,
        returns_matrix: ArrayLike,
        hypothesis_family: HypothesisFamily,
        n_bootstrap: int = 5000,
        method: str = "residual_bootstrap",
    ) -> np.ndarray:
        """
        Raw null statistics (n_bootstrap x n_hypotheses) from a shared-index panel.

        Args:
            returns_matrix: Original returns data
            hypothesis_family: Hypothesis family to generate nulls for
            n_bootstrap: Number of bootstrap samples
            method: 'residual_bootstrap' (default), 'block_bootstrap', or
                'permutation' (rejected for order-invariant families)

        Returns:
            Bootstrap null distributions (n_bootstrap x n_hypotheses)
        """
        return self.generate_null_panel(
            returns_matrix=returns_matrix,
            hypothesis_family=hypothesis_family,
            n_bootstrap=n_bootstrap,
            method=method,
        ).null_statistics

    def generate_null_panel(
        self,
        returns_matrix: ArrayLike,
        hypothesis_family: HypothesisFamily,
        n_bootstrap: int = 5000,
        method: str = "residual_bootstrap",
        block_size: Optional[int] = None,
    ) -> SharedIndexNullPanel:
        """
        Generate a shared-index null panel for a hypothesis family.

        One row index is drawn per replicate and applied to every column, in all
        three variants. Replicates are processed in chunks whose size comes from
        the memory budget, so a 4-strategy problem and a 400-strategy problem run
        through exactly the same code (D6, registry item 15.1).

        Args:
            returns_matrix: Returns data (N x S), RAW — the exact matrix
                ``hypothesis_family`` was built from. The generator imposes the
                null itself (Eq. 5) and refuses a matrix it cannot reconcile with
                the family's own ``test_statistics``, because a caller that centers
                first destroys the observed means and nothing downstream can
                recover them.
            hypothesis_family: Hypothesis family to generate nulls for
            n_bootstrap: Number of replicates
            method: 'residual_bootstrap' (default), 'block_bootstrap', or
                'permutation'. The last is rejected for a family declaring
                ``order_invariant_statistic``, because it yields a point-mass null.
            block_size: Block length for 'block_bootstrap' (default O(n^{1/3}))

        Returns:
            SharedIndexNullPanel with the emitted row indices, the null statistics
            and the Eq. 5 studentized statistics.

        Raises:
            ValueError: if 'permutation' is requested for an order-invariant
                family, or if the panel cannot reproduce the family's declared
                test statistics from ``returns_matrix``.
        """
        returns_matrix = self._to_cpu(returns_matrix)
        self._validate_null_panel_request(returns_matrix, hypothesis_family, n_bootstrap, method)

        n_obs, n_strategies = returns_matrix.shape

        if block_size is None:
            block_size = default_block_size(n_obs)
        if not 1 <= block_size <= n_obs:
            raise ValueError(f"block_size must be in [1, {n_obs}], got {block_size}")

        null_values = self._family_null_values(hypothesis_family, n_strategies)
        n_hypotheses = len(null_values)

        observed = self._observed_side(returns_matrix, hypothesis_family, null_values)

        replicates = self._draw_null_replicates(
            returns_matrix, hypothesis_family, n_bootstrap, method, block_size, observed.best_index, n_hypotheses
        )
        shared_row_indices = replicates.shared_row_indices
        null_estimates = replicates.null_estimates
        null_scales = replicates.null_scales
        observed_estimates = observed.estimates
        observed_scales = observed.scales
        observed_statistics = observed.statistics

        # Eq. 5, computed once. The null distribution of a studentized statistic is
        # free of the value being hypothesised, so this one array is both the raw
        # and the Eq. 5 quantity. They do NOT diverge for a non-zero null value
        # either — Eq. 5 centers on the OBSERVED estimate, never on the hypothesised
        # one, so changing the null value moves only the observed side. (The earlier
        # wording here said the generator "refuses" a non-zero null value; it has
        # supported one since the family started carrying its own null_values.)
        null_statistics = studentize(null_estimates, null_scales, observed_estimates[np.newaxis, :])

        for emitted in (
            shared_row_indices,
            null_estimates,
            null_scales,
            null_statistics,
            observed_estimates,
            observed_scales,
            observed_statistics,
        ):
            emitted.setflags(write=False)

        return SharedIndexNullPanel(
            method=method,
            generator="shared_index_null",
            generator_version="v2",
            root_seed=self.root_seed,
            n_attempted=n_bootstrap,
            shared_row_indices=shared_row_indices,
            null_estimates=null_estimates,
            null_scales=null_scales,
            null_statistics=null_statistics,
            observed_estimates=observed_estimates,
            observed_scales=observed_scales,
            observed_statistics=observed_statistics,
        )

    def _validate_null_panel_request(
        self,
        returns_matrix: np.ndarray,
        hypothesis_family: HypothesisFamily,
        n_bootstrap: int,
        method: str,
    ) -> None:
        """Reject a malformed matrix, replicate count, or inadmissible method for the family."""
        if returns_matrix.ndim != 2:
            raise ValueError("returns_matrix must be 2-dimensional (N x S)")
        if n_bootstrap < 1:
            raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}")
        if method not in NULL_METHODS:
            raise ValueError(f"method must be one of {NULL_METHODS}, got {method!r}")
        if method == "permutation" and hypothesis_family.order_invariant_statistic:
            raise ValueError(
                f"method='permutation' is inadmissible for hypothesis family '{hypothesis_family.name}': its "
                "test statistic is order-invariant. The permutation variant only reorders the rows of a column, "
                "and neither a mean nor a ddof=1 standard deviation moves under a reordering, so every replicate "
                "reproduces the observed estimate exactly and the null collapses to a point mass at 0 that "
                "rejects nothing at any alpha. Use 'residual_bootstrap' (the default), or 'block_bootstrap' when "
                "the rows are serially dependent, or declare order_invariant_statistic=False on a family whose "
                "statistic genuinely depends on row order."
            )

    def _observed_side(
        self,
        returns_matrix: np.ndarray,
        hypothesis_family: HypothesisFamily,
        null_values: np.ndarray,
    ) -> _ObservedSide:
        """Observed estimates, scales and Eq. 5 statistics, after the layout and consistency checks."""
        n_strategies = returns_matrix.shape[1]
        n_hypotheses = len(null_values)

        # The best-vs-rest selection is part of the hypothesis being tested, so it
        # is made ONCE, here, on the observed matrix, and every replicate scores
        # that same set of contrasts — fixed contrasts, exactly like `pairwise`.
        best_index = (
            self._best_vs_rest_index(returns_matrix, hypothesis_family)
            if "best vs rest" in hypothesis_family.name.lower()
            else None
        )

        observed_series = self._family_hypothesis_series(returns_matrix, hypothesis_family, best_index)
        self._reject_layout_length_mismatch(hypothesis_family, observed_series, n_strategies, n_hypotheses)

        observed_batch = batch_estimates(observed_series[np.newaxis, ...])
        observed_estimates, observed_scales = observed_batch[0][0], observed_batch[1][0]
        observed_statistics = studentize(observed_estimates, observed_scales, null_values)
        self._reject_inconsistent_input(hypothesis_family, observed_statistics)
        return _ObservedSide(
            best_index=best_index,
            estimates=observed_estimates,
            scales=observed_scales,
            statistics=observed_statistics,
        )

    def _draw_null_replicates(
        self,
        returns_matrix: np.ndarray,
        hypothesis_family: HypothesisFamily,
        n_bootstrap: int,
        method: str,
        block_size: int,
        best_index: Optional[int],
        n_hypotheses: int,
    ) -> _NullReplicates:
        """Draw the shared row indices chunk by chunk and score every replicate."""
        n_obs, n_strategies = returns_matrix.shape

        # returns_vs_zero needs no per-hypothesis series construction: the resampled
        # panel IS the series batch, so the whole chunk is one array-wise reduction.
        # The other three families build their difference series per replicate
        # inside the chunk; only that construction is looped, never the statistics.
        resampled_is_the_series = "returns vs zero" in hypothesis_family.name.lower()

        shared_row_indices = np.empty((n_bootstrap, n_obs), dtype=np.int64)
        null_estimates = np.empty((n_bootstrap, n_hypotheses))
        null_scales = np.empty((n_bootstrap, n_hypotheses))

        chunk = null_panel_chunk_size(n_obs, max(n_strategies, n_hypotheses), n_bootstrap)
        for start in range(0, n_bootstrap, chunk):
            stop = min(start + chunk, n_bootstrap)
            for b in range(start, stop):
                shared_row_indices[b, :] = draw_shared_row_index(
                    replicate_rng(self.root_seed, b), n_obs, method, block_size
                )

            # The RAW matrix is what gets resampled, in every variant. Imposing the
            # null by pre-centering the source here as well would subtract the mean
            # twice (Eq. 5 subtracts it below) and park the null at -t_observed.
            resampled = returns_matrix[shared_row_indices[start:stop], :]
            if resampled_is_the_series:
                series_batch = resampled
            else:
                series_batch = np.stack(
                    [
                        self._family_hypothesis_series(replicate, hypothesis_family, best_index)
                        for replicate in resampled
                    ]
                )
            null_estimates[start:stop], null_scales[start:stop] = batch_estimates(series_batch)

        return _NullReplicates(
            shared_row_indices=shared_row_indices,
            null_estimates=null_estimates,
            null_scales=null_scales,
        )

    def _reject_layout_length_mismatch(
        self,
        hypothesis_family: HypothesisFamily,
        observed_series: np.ndarray,
        n_strategies: int,
        n_hypotheses: int,
    ) -> None:
        """Refuse a matrix whose layout yields a different number of hypotheses.

        The families that build DIFFERENCE series — pairwise and best-vs-rest —
        derive their column count from the matrix they are handed, not from the
        family. Hand over a 3-strategy matrix to a family built from 5 and the
        series comes out with 3 columns against 10 declared hypotheses, and the
        mismatch used to surface from inside ``studentize`` as a raw numpy
        broadcast message naming two shapes and nothing else. Named here, before
        any arithmetic, so the error says which family and which two counts.
        """
        produced = observed_series.shape[1]
        if produced == n_hypotheses:
            return
        raise ValueError(
            f"hypothesis family '{hypothesis_family.name}' declares {n_hypotheses} hypotheses, but the "
            f"returns_matrix that was passed in has {n_strategies} strategies, from which this family's "
            f"layout produces {produced} hypothesis series. generate_null_panel derives every hypothesis "
            "from the family's own layout applied to the matrix it is given, so the two counts have to "
            "agree: pass the SAME matrix the family was built from."
        )

    def _reject_inconsistent_input(self, hypothesis_family: HypothesisFamily, observed_statistics: np.ndarray) -> None:
        """Refuse a matrix the panel cannot reconcile with the family's own statistics.

        The single input convention is only worth stating if it is enforced. This
        recomputes the family's declared ``test_statistics`` from the matrix that
        was actually handed over and refuses the call when the two disagree, which
        catches both ways the convention gets broken: a pre-centered matrix (whose
        observed side collapses to 0) and a null value the panel does not derive.

        The non-finite positions are matched IN KIND, not by ``equal_nan``. Both are
        "agreement", but only one of them is a decision: ``equal_nan=True`` made a
        degenerate hypothesis pass the guard without the guard ever noticing it had
        no statistic, and the panel then carried it downstream as an ordinary column.
        NaN (0/0, no statistic at all) and +/-inf (c/0, a deterministic edge) are
        different verdicts, so matching one against the other is not agreement, and a
        family that holds either says so out loud before the panel is used.
        """
        declared = np.asarray(hypothesis_family.test_statistics, dtype=float)
        if observed_statistics.shape != declared.shape:
            raise ValueError(
                f"the null panel reconstructed {observed_statistics.size} hypotheses for hypothesis family "
                f"'{hypothesis_family.name}' but the family declares {declared.size}. The panel derives each "
                "hypothesis's series and null value from the family's own layout, so a returns_matrix with a "
                "different number of strategies than the family was built from cannot be reconciled with it."
            )

        degenerate = ~np.isfinite(observed_statistics) | ~np.isfinite(declared)
        same_kind = (np.isnan(observed_statistics) & np.isnan(declared)) | (observed_statistics == declared)
        finite_agree = np.allclose(
            observed_statistics[~degenerate], declared[~degenerate], rtol=1e-6, atol=1e-8, equal_nan=False
        )
        if finite_agree and bool(np.all(same_kind[degenerate])):
            if degenerate.any():
                offenders = ", ".join(
                    f"{index} ('{hypothesis_family.hypotheses[index]}', statistic {declared[index]})"
                    for index in np.flatnonzero(degenerate)
                )
                warnings.warn(
                    f"hypothesis family '{hypothesis_family.name}' has degenerate hypotheses admitted into "
                    f"the null panel: {offenders}. A zero-variance series has no finite studentized "
                    "statistic — NaN for 0/0, +/-inf for a non-zero constant — so the step-down excludes "
                    "these hypotheses from its walk and reports them as non-verdicts (NaN adjusted "
                    "p-value), and the rest of the family is tested normally. They are a data problem, not "
                    "a procedure one: check whether these series ever move.",
                    UserWarning,
                    stacklevel=4,
                )
            return

        gap = np.abs(observed_statistics - declared)
        worst = int(np.argmax(np.where(np.isnan(gap), np.inf, gap)))
        raise ValueError(
            f"the null panel cannot reproduce the test_statistics of hypothesis family "
            f"'{hypothesis_family.name}' from returns_matrix: hypothesis {worst} "
            f"('{hypothesis_family.hypotheses[worst]}') has a declared statistic of {declared[worst]:.6g} but "
            f"the matrix that was passed in gives {observed_statistics[worst]:.6g}. generate_null_panel takes "
            "the RAW matrix the family was built from and imposes the null itself, so a matrix that was "
            "centered before the call is refused instead of yielding a panel whose observed side is 0. The "
            "other cause is a family whose declared null_values do not match the ones its test_statistics "
            "were computed against — build the family and the panel from the same null value."
        )

    def _family_null_values(self, hypothesis_family: HypothesisFamily, n_strategies: int) -> np.ndarray:
        """Null value each hypothesis is tested against, in family order.

        Read straight off the family. It used to be RE-DERIVED from the family's
        name — zeros for returns-vs-zero, zeros for a difference, parsed thresholds
        for significance levels — which is why a non-zero ``null_mean`` could not
        work: the derivation returned 0, the observed side was then computed
        against 0, and the input guard refused the matrix for disagreeing with the
        family's own statistics.
        """
        null_values = np.asarray(hypothesis_family.null_values, dtype=float)
        if null_values.ndim != 1:
            raise ValueError(
                f"hypothesis family '{hypothesis_family.name}' declares null_values with "
                f"{null_values.ndim} dimensions; it must be one value per hypothesis"
            )
        if null_values.size != len(hypothesis_family.test_statistics):
            raise ValueError(
                f"hypothesis family '{hypothesis_family.name}' declares {null_values.size} null values for "
                f"{len(hypothesis_family.test_statistics)} test statistics; the two must line up hypothesis "
                "by hypothesis"
            )
        return null_values

    def _family_hypothesis_series(
        self, returns_matrix: np.ndarray, hypothesis_family: HypothesisFamily, best_index: Optional[int] = None
    ) -> np.ndarray:
        """The (n_obs, n_hypotheses) series each hypothesis's estimate is taken from.

        ``best_index`` carries the best-vs-rest selection made on the observed
        matrix into every replicate. It is required for that family and ignored by
        the others.
        """
        family_name = hypothesis_family.name.lower()
        if "returns vs zero" in family_name:
            return returns_matrix
        if "pairwise" in family_name:
            return self._pairwise_series(returns_matrix, hypothesis_family)
        if "best vs rest" in family_name:
            if best_index is None:
                raise ValueError(
                    f"hypothesis family '{hypothesis_family.name}' needs the selected column, which must be "
                    "resolved once from the observed matrix and reused by every replicate"
                )
            return self._best_vs_rest_series(returns_matrix, hypothesis_family, best_index)
        if "significance levels" in family_name:
            layout = self._significance_levels_layout(hypothesis_family, returns_matrix.shape[1])
            return np.column_stack([returns_matrix[:, strategy_idx] for strategy_idx, _ in layout])
        raise ValueError(f"Unknown hypothesis family: {hypothesis_family.name}")

    def _pairwise_series(self, returns_matrix: np.ndarray, hypothesis_family: HypothesisFamily) -> np.ndarray:
        """Difference series for pairwise comparisons."""
        n_strategies = returns_matrix.shape[1]
        columns = []

        # Determine comparison type from family name
        family_name = hypothesis_family.name.lower()

        if "all_pairs" in family_name:
            # All pairwise comparisons - use combinations to ensure correct order
            for i in range(n_strategies):
                for j in range(i + 1, n_strategies):
                    columns.append(returns_matrix[:, i] - returns_matrix[:, j])

        elif "vs_first" in family_name:
            # Compare all strategies vs the first one
            baseline_returns = returns_matrix[:, 0]
            for i in range(1, n_strategies):
                columns.append(returns_matrix[:, i] - baseline_returns)

        else:
            # Try to infer from the number of hypotheses
            n_hypotheses = len(hypothesis_family.test_statistics)

            # If n_hypotheses matches all pairs combination: C(n_strategies, 2)
            expected_all_pairs = n_strategies * (n_strategies - 1) // 2
            if n_hypotheses == expected_all_pairs:
                # All pairwise comparisons
                for i in range(n_strategies):
                    for j in range(i + 1, n_strategies):
                        columns.append(returns_matrix[:, i] - returns_matrix[:, j])

            elif n_hypotheses == n_strategies - 1:
                # Likely vs_first comparison
                baseline_returns = returns_matrix[:, 0]
                for i in range(1, n_strategies):
                    columns.append(returns_matrix[:, i] - baseline_returns)

            else:
                # Fallback: assume all pairs if we can't determine
                for i in range(n_strategies):
                    for j in range(i + 1, n_strategies):
                        columns.append(returns_matrix[:, i] - returns_matrix[:, j])
                        if len(columns) >= n_hypotheses:
                            break
                    if len(columns) >= n_hypotheses:
                        break

        return np.column_stack(columns)

    def _best_vs_rest_index(self, returns_matrix: np.ndarray, hypothesis_family: HypothesisFamily) -> int:
        """The selected column, scored the way ``HypothesisFamilies.best_vs_rest`` scores it."""
        family_name = hypothesis_family.name.lower()
        if "mean" in family_name:
            metric = "mean"
        elif "sharpe" in family_name:
            metric = "sharpe"
        elif "sortino" in family_name:
            metric = "sortino"
        else:
            # Default to mean if not specified
            metric = "mean"

        if metric == "sharpe":
            means = np.mean(returns_matrix, axis=0)
            stds = np.std(returns_matrix, axis=0, ddof=1)
            strategy_scores = np.where(stds > 0, means / stds, 0)
        elif metric == "sortino":
            means = np.mean(returns_matrix, axis=0)
            downside_returns = np.minimum(returns_matrix, 0)
            downside_stds = np.std(downside_returns, axis=0, ddof=1)
            strategy_scores = np.where(downside_stds > 0, means / downside_stds, 0)
        else:
            strategy_scores = np.mean(returns_matrix, axis=0)

        return int(np.argmax(strategy_scores))

    def _best_vs_rest_series(
        self, returns_matrix: np.ndarray, hypothesis_family: HypothesisFamily, best_index: int
    ) -> np.ndarray:
        """Difference series of the SELECTED strategy against every other one.

        ``best_index`` is resolved once, on the observed matrix, and every
        replicate scores that same set of contrasts. Re-running the argmax on the
        resampled matrix would make each replicate answer whichever comparison it
        happened to win, and Eq. 5 would then subtract the observed estimate from
        a maximum: a null folded around zero, floored at ``-t_observed`` and
        located near +0.8 t-units instead of at 0.
        """
        best_returns = returns_matrix[:, best_index]
        columns = [best_returns - returns_matrix[:, i] for i in range(returns_matrix.shape[1]) if i != best_index]
        return np.column_stack(columns)

    def _significance_levels_layout(
        self, hypothesis_family: HypothesisFamily, n_strategies: int
    ) -> List[Tuple[int, float]]:
        """(strategy index, threshold) pairs in the family's hypothesis order."""
        # Parse thresholds from hypothesis descriptions
        # Format: "H_i_threshold: μ_Strategy_i > threshold"
        thresholds_per_strategy = {}
        for i, hypothesis in enumerate(hypothesis_family.hypotheses):
            # Extract strategy index and threshold from hypothesis string
            # Example: "H_1_0.01: μ_Strategy_1 > 0.01"
            try:
                parts = hypothesis.split(":")[0].split("_")  # Get "H_1_0.01" part
                if len(parts) >= 3:
                    strategy_idx = int(parts[1]) - 1  # Convert to 0-based index
                    threshold = float(parts[2])

                    if strategy_idx not in thresholds_per_strategy:
                        thresholds_per_strategy[strategy_idx] = []
                    thresholds_per_strategy[strategy_idx].append(threshold)
            except (ValueError, IndexError):
                # If parsing fails, fall back to extracting from description
                desc = hypothesis_family.descriptions[i]
                # Look for pattern like "return > 0.01"
                match = re.search(r"> ([\d.]+)", desc)
                if match:
                    threshold = float(match.group(1))
                    # Assume sequential ordering for strategy index
                    strategy_idx = i // len(set(re.findall(r"> ([\d.]+)", " ".join(hypothesis_family.descriptions))))

                    if strategy_idx not in thresholds_per_strategy:
                        thresholds_per_strategy[strategy_idx] = []
                    thresholds_per_strategy[strategy_idx].append(threshold)

        layout: List[Tuple[int, float]] = []

        # If parsing failed completely, fall back to standard thresholds
        if not thresholds_per_strategy:
            for i in range(n_strategies):
                for threshold in (0.01, 0.02, 0.03):
                    layout.append((i, threshold))
        else:
            # The family emits its hypotheses in the caller's threshold order, and a
            # list of thresholds is not required to be sorted. Sorting here paired
            # each hypothesis with a different threshold's null value, which the
            # input guard then reported as an inconsistent matrix.
            for strategy_idx, thresholds in thresholds_per_strategy.items():
                if strategy_idx < n_strategies:
                    for threshold in thresholds:
                        layout.append((strategy_idx, threshold))

        return layout
