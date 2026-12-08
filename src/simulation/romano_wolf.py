"""
Romano-Wolf Step-Down Procedure for Multiple Hypothesis Testing

This module implements the Romano-Wolf procedure for controlling the Family-Wise
Error Rate (FWER) when testing multiple hypotheses simultaneously. It includes
both the original Romano-Wolf step-down procedure and Benjamini-Hochberg FDR
control as alternatives.

The step-down kernel is a module-level pure function, ``romano_wolf_stepdown``,
deliberately separated from ``RomanoWolfProcedure``. Two reasons, both
load-bearing:

- It is the thing the frozen `pyfixest` 0.60.0 oracle binds, at ZERO tolerance
  (task 7b.1). The oracle's case design includes B = 99, which the procedure's
  operational minimum of 500 replicates rightly refuses; the ARITHMETIC is
  correct at any B and has to be checkable there.
- The procedure adds policy (replicate minimums, timing, result assembly); the
  kernel adds none, so a reader can check the algorithm against the paper without
  reading around the policy.

References:
- Romano, J.P. and Wolf, M. (2005). Stepwise multiple testing as formalized data
  snooping. Econometrica 73(4), 1237-1282. Algorithms 4.1 (critical values) and
  4.2 (adjusted p-values).
- Clarke, D., Romano, J.P. and Wolf, M. (2020). The Romano-Wolf multiple
  hypothesis correction in Stata. Equations 4-5 (studentization).
- Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate.
"""

import time
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import scipy.stats as stats

from src.simulation.hypothesis_families import SharedIndexNullPanel
from src.simulation.resampling import Alternative, resampling_p_value

# The three alternatives. 'two-sided' compares magnitudes; the two one-sided
# variants use the SIGNED extremum, which is what makes a large negative
# statistic evidence against 'greater' rather than for it.
ALTERNATIVES = ("two-sided", "greater", "less")


def ensure_rw_studentized_token_registered() -> None:
    """Idempotently register the P7b Romano-Wolf cache token (``rw_studentized``).

    The import lives inside the function and the call site is
    ``src/simulation/__init__.py``, following the P3 convention: importing
    ``src.core`` at this module's scope re-enters a partially initialized
    ``src.simulation`` through ``src/core/tester.py`` and poisons ``sys.modules``.

    ``v2``: the step-down's decision changed for identical inputs. A family holding a
    degenerate hypothesis used to come back with zero rejections and adjusted
    p-values of 1.0 everywhere; it now walks the testable hypotheses and reports the
    degenerate one as a non-verdict. A cached verdict from before that must not be
    served after it (D3/EC4).
    """
    from src.core.cache.algo_registry import register_algo_token

    register_algo_token("rw_studentized", "v2")


@dataclass(frozen=True)
class StepdownDecision:
    """One step-down run: what was decided, and everything it was decided from.

    ``order`` is the step order, most extreme hypothesis first. Every other array
    is in ORIGINAL hypothesis order, so a caller never has to un-permute anything.

    ``critical_values`` carries ``np.nan`` for hypotheses the step-down never
    reached. That is not a missing value to be filled in later: a step-down that
    stops at step j genuinely has no critical value for steps j+1.., because the
    remaining-set those steps would have used was never formed. Writing 0.0 there
    would read as "the most permissive possible threshold" and invert the meaning.

    ``degenerate`` marks the hypotheses that were left OUT of the walk entirely, so
    ``order`` is a permutation of the others rather than of everything. Their
    adjusted p-value and critical value are ``np.nan`` and they are never rejected:
    a non-verdict, reported as one. See ``_degenerate_hypotheses``.
    """

    order: np.ndarray
    adjusted_p_values: np.ndarray
    critical_values: np.ndarray
    rejected: np.ndarray
    steps: Tuple[Tuple[int, float, float, bool], ...]
    n_bootstrap: int
    alpha: float
    degenerate: np.ndarray


def _oriented(
    test_statistics: np.ndarray, null_statistics: np.ndarray, alternative: str
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Map an alternative onto (statistics, nulls, walk-downward?).

    'two-sided' takes magnitudes on BOTH sides, which is the two-sided test only
    because the studentized null is symmetric about 0 (the same caveat
    ``resampling.Alternative.TWO_SIDED`` carries). The one-sided variants leave the
    sign alone.
    """
    if alternative == "two-sided":
        return np.abs(test_statistics), np.abs(null_statistics), True
    if alternative == "greater":
        return test_statistics, null_statistics, True
    if alternative == "less":
        return test_statistics, null_statistics, False
    raise ValueError(f"alternative must be one of {ALTERNATIVES}, got {alternative!r}")


def reject_alpha_outside_the_unit_interval(alpha: float, caller: str) -> None:
    """Refuse an alpha that is not a probability, by name.

    ``_rejection_count_budget`` admits every count when alpha reaches 1.0, so the
    budget equals ``n_valid`` and the critical value indexes one past the end of
    the order statistic. The IndexError that came out named an array bound and said
    nothing about the parameter that caused it. Both ends are refused: alpha = 1
    rejects every hypothesis whatever the data says, and alpha <= 0 rejects none at
    any replicate count, so neither is a test.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(
            f"{caller}: alpha must be a probability strictly inside (0, 1), got {alpha!r}. At alpha >= 1 "
            "every hypothesis is rejected regardless of the data and the critical value runs past the end "
            "of the null's order statistic; at alpha <= 0 nothing can ever be rejected."
        )


def _rejection_count_budget(n_valid: int, alpha: float) -> int:
    """The largest count of "at least as extreme" null draws that still clears alpha.

    Derived with the SAME float expression the p-value uses, ``(count + 1) /
    (n_valid + 1) <= alpha``, rather than from ``alpha * (n_valid + 1) - 1``. That
    is not fussiness: alpha is a float, so the closed form can land a ulp on the
    wrong side of an integer boundary and produce a critical value that disagrees
    with the adjusted p-value about the very same hypothesis. Enumerating makes the
    two agree by construction.

    Returns -1 when alpha is below the attainable floor ``1 / (n_valid + 1)``, i.e.
    when no rejection is possible at this many replicates.
    """
    counts = np.arange(n_valid + 1)
    admissible = (counts + 1) / (n_valid + 1) <= alpha
    return int(counts[admissible][-1]) if admissible.any() else -1


def _degenerate_hypotheses(statistics: np.ndarray, nulls: np.ndarray) -> np.ndarray:
    """Which hypotheses the step-down cannot walk, in ORIGINAL order.

    Two disqualifications, and they are different failures:

    - A statistic of ``np.nan``. That is ``studentize``'s 0/0 — a series with no
      variance and no mean, so there is no value to place in the step order. NaN
      also sorts LAST under ``argsort``, which the two-sided branch reverses into
      FIRST, so such a column would otherwise lead the walk and stop it at step 0.
    - A null column with no finite draw anywhere. Its own resampled statistic is
      undefined in every replicate, so there is no distribution to compare against,
      and — this is the part that made it a family-wide defect — it sits inside the
      remaining-set of every earlier step, where ``np.max`` propagates its
      non-finite value into EVERY replicate's extremum. The isfinite filter then
      empties the order statistic, ``_rejection_count_budget`` returns -1, the
      critical value becomes +/-inf and nothing anywhere in the family can be
      rejected.

    An INFINITE observed statistic with a usable null column is NOT degenerate. That
    is ``studentize``'s ``copysign(inf, .)`` for c/0, a deterministic edge, and it
    orders and rejects perfectly well against a finite critical value; collapsing it
    into a non-verdict would drop the strongest hypothesis a family can hold. Sporadic
    non-finite draws inside an otherwise usable column are not degeneracy either —
    they are FAILED replicates, and ``resampling_p_value`` already excludes them from
    both the count and the denominator (DG2).
    """
    orderable = ~np.isnan(statistics)
    usable_null = np.any(np.isfinite(nulls), axis=0)
    return ~(orderable & usable_null)


@dataclass(frozen=True)
class _StepWalk:
    """Per-step output of the step-down walk, before the monotonicity enforcement."""

    in_step_order: np.ndarray
    critical_values: np.ndarray
    rejected: np.ndarray
    steps: Tuple[Tuple[int, float, float, bool], ...]


def _reject_malformed_stepdown_input(test_statistics: np.ndarray, null_statistics: np.ndarray) -> None:
    """Raise unless the statistics are 1-D, the null is 2-D, and their hypothesis counts agree."""
    if test_statistics.ndim != 1:
        raise ValueError("test_statistics must be 1-dimensional")
    if null_statistics.ndim != 2:
        raise ValueError("null_statistics must be 2-dimensional (B x S)")
    if null_statistics.shape[1] != test_statistics.size:
        raise ValueError(
            f"null_statistics has {null_statistics.shape[1]} columns but there are "
            f"{test_statistics.size} test statistics; the null must carry one column per hypothesis"
        )


def _reject_family_without_walkable_hypothesis(degenerate: np.ndarray, n_hypotheses: int) -> None:
    """Raise when every hypothesis is degenerate, so there is no step-down to run."""
    if degenerate.all():
        raise ValueError(
            f"no hypothesis in this family can be walked: all {n_hypotheses} have either a NaN statistic "
            "(zero variance and zero mean, so there is nothing to order) or a null column with no finite "
            "draw (nothing to compare against). A degenerate hypothesis costs only itself; a family made "
            "entirely of them has no step-down to run — check the input series rather than the procedure."
        )


def _walk_steps(
    statistics: np.ndarray,
    order: np.ndarray,
    sorted_nulls: np.ndarray,
    downward: bool,
    alpha: float,
    n_bootstrap: int,
) -> _StepWalk:
    """Walk the step order: per-step p-values, critical values and rejections (Algorithms 4.1 and 4.2)."""
    n_steps = int(order.size)
    n_hypotheses = statistics.size
    in_step_order = np.empty(n_steps)
    critical_values = np.full(n_hypotheses, np.nan)
    rejected = np.zeros(n_hypotheses, dtype=bool)
    steps: List[Tuple[int, float, float, bool]] = []
    still_walking = True

    for step in range(n_steps):
        observed = float(statistics[order[step]])
        remaining = sorted_nulls[:, step:]
        extrema = np.max(remaining, axis=1) if downward else np.min(remaining, axis=1)

        in_step_order[step] = resampling_p_value(
            observed=observed,
            null_stats=extrema,
            alternative=Alternative.GREATER if downward else Alternative.LESS,
            n_attempted=n_bootstrap,
        ).p_value

        if not still_walking:
            continue

        valid = extrema[np.isfinite(extrema)]
        budget = _rejection_count_budget(int(valid.size), alpha)
        if budget < 0:
            critical = np.inf if downward else -np.inf
        else:
            ordered = np.sort(valid)[::-1] if downward else np.sort(valid)
            critical = float(ordered[budget])

        reject = bool(observed > critical) if downward else bool(observed < critical)
        critical_values[order[step]] = critical
        steps.append((int(order[step]), observed, critical, reject))

        if reject:
            rejected[order[step]] = True
        else:
            still_walking = False

    return _StepWalk(
        in_step_order=in_step_order,
        critical_values=critical_values,
        rejected=rejected,
        steps=tuple(steps),
    )


def romano_wolf_stepdown(
    test_statistics: np.ndarray,
    null_statistics: np.ndarray,
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> StepdownDecision:
    """The Romano-Wolf step-down kernel: Algorithms 4.1 and 4.2, once.

    Order the hypotheses by their statistic; at step j take the extremum of the
    null over the hypotheses NOT YET rejected; count how many of those extrema are
    at least as extreme as the observed statistic; turn the count into a p-value
    with the Phipson-Smyth ``(count + 1) / (B + 1)`` convention; enforce
    monotonicity along the step order with a running maximum; un-permute.

    Two decisions worth naming, because both are places a reimplementation drifts:

    - The step order is ``np.argsort(stat)[::-1]``, which breaks ties toward the
      LAST index. The more obvious ``np.argsort(-stat)`` breaks them toward the
      first and forms different intermediate remaining-sets. It happens not to
      change any adjusted p-value - within a block of tied statistics the count is
      non-increasing, so the running maximum flattens the block to its first value
      whatever the order - but the reference implementation's choice is kept so the
      two are the same function and not merely the same numbers.
    - Adjusted p-values are computed for EVERY hypothesis (Algorithm 4.2), while
      critical values stop at the first non-rejection (Algorithm 4.1). Rejections
      come from the critical values, and the two are proven to agree by
      ``_rejection_count_budget``.

    Two kinds of non-finite input, handled at two different levels, because they are
    two different things:

    - Sporadic non-finite draws inside a usable column are FAILED replicates:
      excluded from both the count and the denominator by ``resampling_p_value``
      (DG2), and from the critical value's order statistic here.
    - A hypothesis that cannot be walked at all — see ``_degenerate_hypotheses`` — is
      excluded from the step order and from every remaining-set, and reported as a
      non-verdict: NaN adjusted p-value, NaN critical value, no rejection, its index
      absent from ``order`` and flagged in ``degenerate``. Keeping it in was the
      family-wide defect: its column sits in every earlier step's remaining-set,
      where ``np.max`` propagated its non-finite value into EVERY replicate extremum
      and left the whole family unrejectable regardless of how strong the other
      hypotheses were.

    On an all-finite input nothing is excluded and the arithmetic is unchanged, which
    is what the frozen `pyfixest` oracle pins.

    Args:
        test_statistics: Observed statistics, one per hypothesis (S,).
        null_statistics: Null draws (B, S). For the studentized procedure these
            are the panel's Eq-5 statistics; see ``stepdown_from_panel``.
        alternative: 'two-sided', 'greater' or 'less'.
        alpha: Significance level driving the critical values and rejections.

    Returns:
        A frozen ``StepdownDecision``.
    """
    reject_alpha_outside_the_unit_interval(alpha, "romano_wolf_stepdown")

    test_statistics = np.asarray(test_statistics, dtype=float)
    null_statistics = np.asarray(null_statistics, dtype=float)

    _reject_malformed_stepdown_input(test_statistics, null_statistics)

    statistics, nulls, downward = _oriented(test_statistics, null_statistics, alternative)
    n_bootstrap, n_hypotheses = nulls.shape

    degenerate = _degenerate_hypotheses(statistics, nulls)
    _reject_family_without_walkable_hypothesis(degenerate, n_hypotheses)

    # The walk runs over the testable hypotheses ONLY, and the remaining-sets are
    # formed from their columns alone. Excluding a degenerate column here is what
    # keeps its cost local: it can no longer reach any other hypothesis's extremum.
    walked = np.flatnonzero(~degenerate)
    walked_statistics = statistics[walked]
    order = walked[np.argsort(walked_statistics)[::-1] if downward else np.argsort(walked_statistics)]
    sorted_nulls = nulls[:, order]

    walk = _walk_steps(statistics, order, sorted_nulls, downward, alpha, n_bootstrap)

    adjusted_p_values = np.full(n_hypotheses, np.nan)
    adjusted_p_values[order] = np.maximum.accumulate(walk.in_step_order)

    return StepdownDecision(
        order=order,
        adjusted_p_values=adjusted_p_values,
        critical_values=walk.critical_values,
        rejected=walk.rejected,
        steps=walk.steps,
        n_bootstrap=n_bootstrap,
        alpha=alpha,
        degenerate=degenerate,
    )


@dataclass
class RomanoWolfResult:
    """Results from Romano-Wolf step-down procedure.

    ``power_estimate`` is ``Optional`` and is always ``None`` here (D8). The
    library cannot estimate power: power is the rejection rate under an
    ALTERNATIVE of known effect size, and this procedure only ever sees a null.
    The number that used to sit in this field was the rejection rate of the NULL
    draws, which is a size. It is measured for real, against injected
    alternatives, in ``tests/calibration/test_p7b_power.py``.

    ``non_verdict_hypotheses`` lists the hypotheses the step-down could not walk
    (``_degenerate_hypotheses``). They are not "not rejected" — they were never
    tested, and their adjusted p-values are NaN to say so.
    """

    rejected_hypotheses: List[int]
    adjusted_p_values: np.ndarray
    critical_values: np.ndarray
    step_down_sequence: List[Tuple[int, float, float, bool]]  # (idx, stat, critical, rejected)
    observed_statistics: np.ndarray
    num_hypotheses: int
    alpha: float
    non_verdict_hypotheses: List[int]
    power_estimate: Optional[float] = None
    computational_time: float = 0.0


@dataclass
class FDRResult:
    """Results from Benjamini-Hochberg FDR procedure."""

    rejected_hypotheses: List[int]
    adjusted_p_values: np.ndarray
    critical_values: np.ndarray
    num_hypotheses: int
    alpha: float
    fdr_level: float
    computational_time: float = 0.0


@dataclass
class MultipleTestingResult:
    """Unified results for multiple testing procedures."""

    rejected_hypotheses: List[int]
    adjusted_p_values: Optional[np.ndarray]
    critical_values: np.ndarray
    method_used: str
    num_hypotheses: int
    alpha: float
    power_analysis: Dict[str, float]
    hypothesis_descriptions: List[str]
    step_details: Optional[List[Any]]  # Step-by-step details for debugging


class RomanoWolfProcedure:
    """
    Romano-Wolf step-down procedure for FWER control.

    The Romano-Wolf procedure controls the Family-Wise Error Rate by using
    a step-down approach that compares each test statistic to quantiles
    of the maximum statistic distribution under the null hypothesis.
    """

    def __init__(self, alpha: float = 0.05, random_state: Optional[int] = None):
        """
        Initialize Romano-Wolf procedure.

        Args:
            alpha: Significance level in (0, 1), exclusive at both ends (default 0.05)
            random_state: Random seed for reproducibility

        Raises:
            ValueError: if alpha is not a probability.
        """
        reject_alpha_outside_the_unit_interval(alpha, "RomanoWolfProcedure")
        self.alpha = alpha
        self.random_state = random_state
        if random_state is not None:
            np.random.seed(random_state)

    def stepdown_procedure(
        self, test_statistics: np.ndarray, bootstrap_null_distributions: np.ndarray, alternative: str = "two-sided"
    ) -> RomanoWolfResult:
        """
        Apply Romano-Wolf step-down procedure to pre-computed statistics.

        Adds the operational policy the kernel deliberately has none of: a minimum
        replicate count for stable critical values, timing, and result assembly.
        ``stepdown_from_panel`` is the entry point that keeps the studentization
        honest; this one accepts whatever statistics it is given.

        Args:
            test_statistics: Observed test statistics for each hypothesis
            bootstrap_null_distributions: Bootstrap samples under null (B x S matrix)
            alternative: Type of test ('two-sided', 'greater', 'less')

        Returns:
            RomanoWolfResult with rejected hypotheses, adjusted p-values and step details
        """
        test_statistics = np.asarray(test_statistics, dtype=float)
        bootstrap_null_distributions = np.asarray(bootstrap_null_distributions, dtype=float)

        if test_statistics.ndim != 1:
            raise ValueError("test_statistics must be 1-dimensional")

        if bootstrap_null_distributions.shape[1] != len(test_statistics):
            raise ValueError("Bootstrap samples must match number of test statistics")

        n_bootstrap = bootstrap_null_distributions.shape[0]

        # Minimum bootstrap samples validation for reliable FWER control
        if n_bootstrap < 500:
            raise ValueError(
                f"Romano-Wolf procedure requires minimum 500 bootstrap samples for stable critical values, "
                f"got {n_bootstrap}. Fewer samples produce unreliable Family-Wise Error Rate control."
            )

        if n_bootstrap < 1000:
            warnings.warn(
                f"Romano-Wolf procedure with {n_bootstrap} bootstrap samples may produce unstable critical "
                f"values. Recommended minimum: 1000+ samples for reliable FWER control at nominal level.",
                UserWarning,
                stacklevel=2,
            )

        start_time = time.time()
        decision = romano_wolf_stepdown(
            test_statistics=test_statistics,
            null_statistics=bootstrap_null_distributions,
            alternative=alternative,
            alpha=self.alpha,
        )
        computation_time = time.time() - start_time

        return RomanoWolfResult(
            rejected_hypotheses=[int(index) for index in np.where(decision.rejected)[0]],
            adjusted_p_values=decision.adjusted_p_values,
            critical_values=decision.critical_values,
            step_down_sequence=list(decision.steps),
            observed_statistics=test_statistics,
            num_hypotheses=int(test_statistics.size),
            alpha=self.alpha,
            non_verdict_hypotheses=[int(index) for index in np.where(decision.degenerate)[0]],
            computational_time=computation_time,
        )

    def stepdown_from_panel(self, panel: SharedIndexNullPanel, alternative: str = "two-sided") -> RomanoWolfResult:
        """Studentized Romano-Wolf over a P7a shared-index null panel (task 7b.5).

        This is the honest entry point, and the only one whose statistic is pinned.
        ``t_s = theta-hat_s / sigma-hat_s`` is read from ``panel.observed_statistics``
        and the null from ``panel.studentized_null_statistics`` - the Clarke-Romano-Wolf
        Eq. 5 quantity ``(theta* - theta) / sigma*``, already imposed and located at
        0 by the generator.

        P7b re-derives NEITHER side. Recomputing the observed scale would fork part
        of the computation, and re-centering the null would subtract the observed
        estimate a second time and park the null at -t_observed.

        Args:
            panel: The panel ``BootstrapNullGenerator.generate_null_panel`` returned
                for the family under test.
            alternative: Type of test ('two-sided', 'greater', 'less').
        """
        return self.stepdown_procedure(
            test_statistics=panel.observed_statistics,
            bootstrap_null_distributions=panel.studentized_null_statistics,
            alternative=alternative,
        )


class BenjaminiHochbergFDR:
    """
    Benjamini-Hochberg procedure for FDR control.

    Alternative to Romano-Wolf when more power is desired at the cost
    of controlling False Discovery Rate instead of Family-Wise Error Rate.
    """

    def __init__(self, alpha: float = 0.05):
        """
        Initialize Benjamini-Hochberg procedure.

        Args:
            alpha: Target FDR level (default 0.05)
        """
        self.alpha = alpha

    def fdr_procedure(self, p_values: Union[List[float], np.ndarray]) -> FDRResult:
        """
        Apply Benjamini-Hochberg FDR procedure.

        Args:
            p_values: P-values for each hypothesis (list or numpy array)

        Returns:
            FDRResult with rejected hypotheses and adjusted p-values
        """
        # Convert to numpy array if needed
        p_values = np.asarray(p_values)

        if len(p_values.shape) != 1:
            raise ValueError("p_values must be 1-dimensional")

        m = len(p_values)

        start_time = time.time()

        # Use SciPy's false_discovery_control (available in SciPy >= 1.9)
        try:
            # Try to use SciPy's implementation
            adjusted_p_values = stats.false_discovery_control(p_values, method="bh")
            # Apply our alpha threshold
            rejected_indices = list(np.where(adjusted_p_values <= self.alpha)[0])
        except (AttributeError, TypeError):
            # Fallback to manual implementation
            rejected_indices, adjusted_p_values = self._manual_bh_procedure(p_values)

        # Calculate critical values
        sorted_indices = np.argsort(p_values)
        critical_values = np.zeros(m)

        for i, idx in enumerate(sorted_indices):
            critical_values[idx] = (i + 1) / m * self.alpha

        # Calculate actual FDR level
        if len(rejected_indices) > 0:
            fdr_level = float(np.mean(adjusted_p_values[rejected_indices]))
        else:
            fdr_level = 0.0

        computation_time = time.time() - start_time

        return FDRResult(
            rejected_hypotheses=rejected_indices,
            adjusted_p_values=adjusted_p_values,
            critical_values=critical_values,
            num_hypotheses=m,
            alpha=self.alpha,
            fdr_level=fdr_level,
            computational_time=computation_time,
        )

    def _manual_bh_procedure(self, p_values: np.ndarray) -> Tuple[List[int], np.ndarray]:
        """
        Manual implementation of Benjamini-Hochberg procedure.

        Args:
            p_values: Array of p-values

        Returns:
            Tuple of (rejected_indices, adjusted_p_values)
        """
        m = len(p_values)

        # Sort p-values
        sorted_indices = np.argsort(p_values)
        sorted_p_values = p_values[sorted_indices]

        # Calculate adjusted p-values (Benjamini-Hochberg)
        adjusted_p_values = np.zeros(m)

        # Work backwards through sorted p-values
        adjusted_p_values[sorted_indices[-1]] = sorted_p_values[-1]

        for i in range(m - 2, -1, -1):
            idx = sorted_indices[i]
            raw_adjusted = sorted_p_values[i] * m / (i + 1)
            prev_adjusted = adjusted_p_values[sorted_indices[i + 1]]
            adjusted_p_values[idx] = min(raw_adjusted, prev_adjusted)

        # Find rejections
        rejected_indices = list(np.where(adjusted_p_values <= self.alpha)[0])

        return rejected_indices, adjusted_p_values


class MultipleTestingController:
    """
    Unified controller for multiple testing procedures.

    Provides a single interface for both Romano-Wolf FWER control
    and Benjamini-Hochberg FDR control, with automatic method selection.
    """

    def __init__(self, alpha: float = 0.05, method: str = "romano_wolf", random_state: Optional[int] = None):
        """
        Initialize multiple testing controller.

        Args:
            alpha: Significance level
            method: 'romano_wolf', 'fdr_bh', or 'auto'
            random_state: Random seed for reproducibility
        """
        self.alpha = alpha
        self.method = method
        self.random_state = random_state

        self.romano_wolf = RomanoWolfProcedure(alpha, random_state)
        self.fdr_bh = BenjaminiHochbergFDR(alpha)

    def control_error_rate(
        self,
        test_statistics: Optional[np.ndarray] = None,
        p_values: Optional[np.ndarray] = None,
        bootstrap_null_distributions: Optional[np.ndarray] = None,
        hypothesis_descriptions: Optional[List[str]] = None,
        alternative: str = "two-sided",
        auto_method_threshold: int = 10,
        null_panel: Optional[SharedIndexNullPanel] = None,
    ) -> MultipleTestingResult:
        """
        Apply multiple testing correction.

        Args:
            test_statistics: Test statistics (required for Romano-Wolf)
            p_values: P-values (required for FDR, optional for Romano-Wolf)
            bootstrap_null_distributions: Bootstrap samples (required for Romano-Wolf)
            hypothesis_descriptions: Human-readable descriptions
            alternative: Type of test ('two-sided', 'greater', 'less')
            auto_method_threshold: Switch to FDR for > this many hypotheses
            null_panel: A P7a shared-index panel. When present it is the Romano-Wolf
                route (task 7b.5): the observed and null sides both come from it,
                and ``test_statistics``/``bootstrap_null_distributions`` are used
                only for the FDR branch and for counting hypotheses.

        Returns:
            MultipleTestingResult with correction results
        """
        # Input validation
        if test_statistics is None and p_values is None:
            raise ValueError("Either test_statistics or p_values must be provided")

        # Determine number of hypotheses
        if test_statistics is not None:
            num_hypotheses = len(test_statistics)
        elif p_values is not None:
            num_hypotheses = len(p_values)
        else:
            raise ValueError("At least one of test_statistics or p_values must be provided")

        # Minimum hypotheses validation for meaningful multiple testing
        if num_hypotheses < 2:
            raise ValueError(
                f"Multiple testing requires minimum 2 hypotheses, got {num_hypotheses}. "
                f"Single hypothesis testing does not require multiple testing correction."
            )

        # Auto method selection
        if self.method == "auto":
            selected_method = "fdr_bh" if num_hypotheses > auto_method_threshold else "romano_wolf"
        else:
            selected_method = self.method

        # Generate default descriptions
        if hypothesis_descriptions is None:
            hypothesis_descriptions = [f"Hypothesis {i + 1}" for i in range(num_hypotheses)]

        # Apply selected method
        if selected_method == "romano_wolf":
            if null_panel is not None:
                rw_result = self.romano_wolf.stepdown_from_panel(null_panel, alternative)
            elif test_statistics is not None and bootstrap_null_distributions is not None:
                rw_result = self.romano_wolf.stepdown_procedure(
                    test_statistics, bootstrap_null_distributions, alternative
                )
            else:
                raise ValueError(
                    "Romano-Wolf requires a null_panel, or test_statistics and bootstrap_null_distributions"
                )

            # No power key. The procedure does not know the effect size, so any
            # number here would be the size of the null draws wearing power's name
            # (D8); an absent key is the honest report, and the summary below
            # branches on its absence rather than on a fabricated value.
            return MultipleTestingResult(
                rejected_hypotheses=rw_result.rejected_hypotheses,
                adjusted_p_values=rw_result.adjusted_p_values,
                critical_values=rw_result.critical_values,
                method_used="romano_wolf",
                num_hypotheses=rw_result.num_hypotheses,
                alpha=self.alpha,
                power_analysis={},
                hypothesis_descriptions=hypothesis_descriptions,
                step_details=rw_result.step_down_sequence,
            )

        elif selected_method == "fdr_bh":
            if p_values is None:
                # Convert test statistics to p-values using bootstrap if available
                if bootstrap_null_distributions is not None and test_statistics is not None:
                    p_values = self._test_statistics_to_pvalues(
                        test_statistics, bootstrap_null_distributions, alternative
                    )
                else:
                    raise ValueError("FDR requires p_values or bootstrap_null_distributions for conversion")

            fdr_result = self.fdr_bh.fdr_procedure(p_values)

            return MultipleTestingResult(
                rejected_hypotheses=fdr_result.rejected_hypotheses,
                adjusted_p_values=fdr_result.adjusted_p_values,
                critical_values=fdr_result.critical_values,
                method_used="fdr_bh",
                num_hypotheses=fdr_result.num_hypotheses,
                alpha=self.alpha,
                power_analysis={"fdr_level": fdr_result.fdr_level},
                hypothesis_descriptions=hypothesis_descriptions,
                step_details=None,
            )

        else:
            raise ValueError(f"Unknown method: {selected_method}")

    def _test_statistics_to_pvalues(
        self, test_statistics: np.ndarray, bootstrap_null_distributions: np.ndarray, alternative: str
    ) -> np.ndarray:
        """Convert test statistics to p-values using bootstrap distributions.

        Routed through the shared ``resampling_p_value`` primitive (DG1), so these
        carry the ``(count + 1) / (B + 1)`` floor and can never be exactly 0.0. The
        two-sided construction is unchanged - the smaller tail, doubled - because
        the null handed to this method is not guaranteed symmetric.
        """
        p_values = np.zeros(len(test_statistics))
        n_bootstrap = bootstrap_null_distributions.shape[0]

        for i, stat in enumerate(test_statistics):
            null_dist = bootstrap_null_distributions[:, i]

            if alternative == "two-sided":
                upper = resampling_p_value(abs(float(stat)), null_dist, Alternative.GREATER, n_bootstrap).p_value
                lower = resampling_p_value(-abs(float(stat)), null_dist, Alternative.LESS, n_bootstrap).p_value
                p_values[i] = 2.0 * min(upper, lower)
            elif alternative == "greater":
                p_values[i] = resampling_p_value(float(stat), null_dist, Alternative.GREATER, n_bootstrap).p_value
            else:  # 'less'
                p_values[i] = resampling_p_value(float(stat), null_dist, Alternative.LESS, n_bootstrap).p_value

            # Doubling the smaller tail can exceed 1; the floor is the primitive's.
            p_values[i] = min(p_values[i], 1.0)

        return p_values
