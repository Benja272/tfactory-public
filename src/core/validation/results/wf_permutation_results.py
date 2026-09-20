"""Typed artifacts of the Layer 4 walk-forward permutation path (P4a).

`OOSWindowArtifact` replaces the anonymous per-period dictionaries the layer
used to pass between its own stages. One artifact fully describes a single
walk-forward window: its bounds, the parameters and direction flags Layer 3
fixed for it, its indicator warm-up, and the OBSERVED bar-return series the
null replicates must be compared against.

`observed_bar_returns` is `ALL_BARS` (RS4: equity/drawdown-family metrics live
in calendar time) and it INCLUDES the boundary bar `oos_start`, whose return
P1's Contract-A boundary carry recovered. It is Layer 3's cached
`Backtester.net_bar_returns()` output verbatim (C2/D2) — never a second,
independently maintained copy of `position * log_return - cost`.

`PooledOOSPermutationResult` extends the shared `PooledPermutationResult`
rather than replacing it, so the report generator and the orchestrator keep
finding the fields they always read, while the P4a evidence (valid vs
attempted replicate counts, the p-value floor, the series convention, the
autocorrelation pre-flight decision) travels as TYPED fields.

P4b re-poses the layer around `PooledOOSVerdict`: ONE statistic, ONE p-value,
ONE verdict over the windows concatenated in period order. The per-window
p-values, the `significance_rate > 0.5 AND mean_p < alpha` composite rule and
the Benjamini-Hochberg branch that sat on top of them are gone, and with them
`WindowNullResult.p_value` and `WindowNullResult.corrected_p_value`. A window
record is DESCRIPTIVE now: it says what the window's observed statistic was and
what its replicates did, and it decides nothing.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from src.core.cache.algo_registry import register_algo_token
from src.core.result_types.tester_results import PooledPermutationResult
from src.core.return_series import ReturnSeriesKind
from src.preprocessing import MetricType
from src.simulation.autocorr_detection import AutocorrLadderDecision
from src.simulation.calibration.report_types import GranularityResult

# EC4/D3: P4a changes the null every Layer 4 replicate is drawn from (warm-up
# symmetry, per-window seeding, boundary basis), so any persistently cached
# Layer 4 statistic computed under the old mechanics must invalidate.
#
# v2 (Judgment Day round 2): the CACHED OUTPUT changes again for unchanged
# inputs — the rejection rule became `p <= alpha` at both the per-window and
# the pooled verdict, a zero-spread null now refuses its window, and pooled
# mode no longer stamps `corrected_p_value`. The p-values themselves are
# unchanged; the verdicts derived from them are not, and those are what a
# cache hit would replay.
#
# v3 (P4b): the layer answers with ONE pooled verdict. Per-window p-values no
# longer exist, the composite gate and the FDR branch are deleted, and the
# attrition/degeneracy guards moved onto the POOLED replicate series. A v2
# cache entry carries per-window verdicts this code cannot reconstruct and a
# recommendation derived from a rule that is gone.
#
# v4 (P4b judge round 1): WHICH WINDOWS ENTER THE POOL changed. A window whose
# DISPLAY metric came out non-finite used to be dropped from the run; it now
# stays in the pooled stream, so the pooled statistic, its null and the verdict
# derived from them all differ for unchanged inputs. A v3 entry replays a pool
# this code would not build.
register_algo_token("l4_replicate_mechanics", "v5")

# The pooled verdict itself: its statistic, its guards and its granularity
# degradation are all new cached OUTPUT.
register_algo_token("pooled_oos_verdict", "v1")

POOLED_STATISTIC = MetricType.TOTAL_RETURN
"""The Layer 4 criterion, fixed (decision of 2026-08-18) rather than configured.

Log returns are ADDITIVE, so the total return of the windows laid end to end is
exactly the sum of their totals — pooling needs no weighting scheme and
introduces no aggregation choice that could be tuned after seeing the answer.
Every ratio criterion (Sharpe, ROMAD, profit factor) would need one, and each
choice is a researcher degree of freedom sitting between the data and the
verdict. Those ratios are still REPORTED, as descriptions of the pooled stream;
they are not what the test is about."""

COMPOSITE_NULL_DECLARATION = (
    "edge OR intra-window non-exchangeability, with the windows admitted under HETEROGENEOUS schemes "
    "(plain permutation where the DG8 pre-flight ladder said PROCEED, block permutation where it said "
    "ESCALATE_BLOCK) — see the per-window ladder decisions"
)
"""What rejecting the Layer 4 null actually licenses. Permuting bar movements
within a window breaks edge AND any serial structure the window carried, so a
rejection is evidence for the disjunction, not for edge alone.

The heterogeneity is part of the declaration rather than a footnote: the pooled
null is a MIXTURE over windows whose replicates were drawn under different
schemes, and which window got which is only on `autocorr_decisions`. A reader
told the pool is one null would reconstruct the wrong reference distribution."""

NARROW_NULL_SCOPE = (
    "these parameters, chosen this way, have no edge on the pooled out-of-sample stream. "
    "The parameters are held FIXED at Layer 3's choice for every replicate, so this null "
    "says nothing about the search that produced them — the bias of choosing them is what "
    "Layer 2's in-sample permutation test is for."
)
"""VT4: the scope of the Layer 4 claim, stated on the result rather than left
for a reader to infer. Layer 4 re-runs the null with the parameters frozen, so
a rejection is about THESE parameters and not about the strategy family the
optimizer picked them from."""


@dataclass(frozen=True)
class OOSWindowArtifact:
    """One walk-forward OOS window, produced by Layer 3 and consumed by Layer 4."""

    period: int
    """1-based period number, as reported."""
    train_start: int
    train_end: int
    oos_start: int
    oos_end: int
    """Window bounds, as integer offsets into `LayerExecutionContext.get_oos_data()`."""
    warmup_bars: int
    """Real pre-OOS bars fed to the strategy as indicator context, already
    clamped to what the series can supply (`min(oos_start, config.warmup_bars)`)."""
    best_params: Dict[str, float]
    allow_long: bool
    allow_short: bool
    observed_bar_returns: NDArray[np.float64]
    """ALL_BARS net bar returns over `[oos_start, oos_end)`, boundary bar included."""

    @property
    def oos_size(self) -> int:
        return self.oos_end - self.oos_start

    @property
    def has_boundary_carry(self) -> bool:
        """Whether a full extra decided-position bar exists before the window.

        SINGLE-ASSET path only (this class is Layer 3/4's single-asset
        artifact type). Mirrors Layer 3's own `carry_boundary` condition
        exactly. When it holds, the permutation basis sits on the last
        TRAINING bar (`oos_start - 1`) and the train->OOS transition is both
        permuted and scored. When it does not — the true series origin, or
        warm-up disabled — there is no prior information to carry and both
        sides fall back to the un-extended window.

        The PANEL path (Slice 3b, task 3.33) ports the same carry mechanism
        with the same boolean condition, but its permutation basis stays at
        `oos_start`: the carried transition bar is a shared real value on the
        null side rather than a permuted one (verified scope,
        `docs/STATISTICAL_FRAMEWORK.md` §6.3; full DG5 parity for the panel
        path is a registered follow-up, not yet done).
        """
        return self.warmup_bars >= 1 and (self.oos_start - self.warmup_bars - 1) >= 0


class WindowRefusalReason(Enum):
    """Why a window contributes nothing to the pooled stream.

    Exactly one reason survives P4b, and it is a LEGALITY reason rather than an
    evidence one: the pre-flight ladder found the window's serial structure
    incompatible with a plain permutation and no usable block plan, so no legal
    null exists for it. The old `REPLICATE_ATTRITION` and `DEGENERATE_NULL`
    members moved to `PooledRefusalReason` — those guards ask whether the
    surviving NULL is usable, and after P4b the null that decides is the pooled
    one, so a window-level version of them would be measuring a series no
    verdict is computed from.
    """

    AUTOCORRELATION_PREFLIGHT = "autocorrelation_preflight"
    """The DG8 ladder refused the window before any permutation was drawn."""


@dataclass(frozen=True)
class WindowNullResult:
    """One walk-forward window's DESCRIPTIVE null record.

    It carries no p-value and no verdict. The window's contribution to the
    decision is `null_total_returns`, which is summed across windows into the
    pooled statistic; `null_statistics` is a descriptive view of the same
    replicates under the configured display metric.
    """

    artifact: OOSWindowArtifact
    observed_statistic: Optional[float]
    """The window's observed value under the DISPLAY metric
    (`WFPermutationLayerConfig.metric`). Descriptive: it is not compared
    against anything.

    `None` when that metric is UNDEFINED on this window (a ratio criterion on a
    stream that never drew down, say). The window still belongs in the pool —
    the pooled statistic is built from bars, not from the display metric — so
    the number that could not be computed is reported as absent rather than
    taking the window out of the evidence with it."""
    null_statistics: NDArray[np.float64]
    """One entry per ATTEMPTED replicate, under the display metric. Non-finite
    marks a replicate that failed or produced an undefined statistic: EXCLUDED
    rather than replaced by 0.0 (DG2)."""
    null_total_returns: NDArray[np.float64]
    """Total ALL_BARS log return per replicate — the window's CONTRIBUTION to
    `T_pool*_b`. Always populated (the pooled statistic is TOTAL_RETURN by
    construction), one entry per attempted replicate, non-finite where the
    replicate failed."""
    autocorr_decision: AutocorrLadderDecision
    series_kind: ReturnSeriesKind
    failed_replicates: int
    """Replicates that raised during generation or scoring."""
    degenerate_replicates: int
    """Replicates that completed but whose DISPLAY statistic was not finite
    (e.g. ROMAD on a null that never drew down). They are counted so the
    descriptive panel cannot hide them behind a fabricated 0.0. They do not by
    themselves invalidate the replicate's pooled contribution, which is a total
    log return and is finite whenever the replicate scored at all."""
    refusal_reason: Optional[WindowRefusalReason] = None
    """Set exactly when the window contributes nothing to the pooled stream."""

    @property
    def observed_total_return(self) -> float:
        """This window's contribution to `T_pool_obs`."""
        return float(np.sum(self.artifact.observed_bar_returns))


class PooledVerdict(Enum):
    """The Layer 4 answer. One per run, whatever K is."""

    PASS = "PASS"
    FAIL = "FAIL"
    NOT_VALIDATABLE = "NOT_VALIDATABLE"


class PooledRefusalReason(Enum):
    """Why the pooled verdict is NOT_VALIDATABLE.

    "The test did not reject" and "the test could not be run" are different
    answers, and collapsing the second into a FAIL would report an absence of
    evidence as evidence of absence.
    """

    NO_TESTABLE_WINDOWS = "no_testable_windows"
    """Layer 3 produced no validatable window to begin with — every OOS period
    was below `min_trades_per_oos_period`, or the strategy never traded. Kept
    separate from `ALL_WINDOWS_REFUSED`: nothing was refused here, there was
    nothing to refuse, and a reader chasing an autocorrelation problem that
    does not exist is a reader the report misled."""
    ALL_WINDOWS_REFUSED = "all_windows_refused"
    """Windows existed, and the pre-flight ladder refused every one of them, so
    there is no legal pooled stream to test."""
    REPLICATE_ATTRITION = "replicate_attrition"
    """More than `MAX_INVALID_REPLICATE_FRACTION` of the POOLED replicates are
    non-finite. A pooled replicate is a sum across windows, so one window
    failing at index b takes the whole replicate with it — which is exactly
    the accounting the verdict depends on and therefore the series the floor
    must be applied to."""
    DEGENERATE_NULL = "degenerate_null"
    """The surviving pooled replicates carry no spread (see
    `MIN_NULL_STATISTIC_STD`). Nothing was lost; the null simply cannot
    distinguish anything, so `(n_better + 1) / (n_valid + 1)` would report a
    confident-looking p-value off zero information."""
    INSUFFICIENT_GRANULARITY = "insufficient_granularity"
    """`p_min > alpha`: with this many valid replicates the smallest attainable
    p-value is already above the level, so the test could not reject whatever
    the data said. Publishing a p-value there invites a comparison against a
    threshold it could never have crossed."""


@dataclass(frozen=True)
class PooledOOSVerdict:
    """The single Layer 4 verdict over the pooled OOS stream (`DG3`).

    One statistic (`POOLED_STATISTIC`), one null (the windows permuted with the
    P4a mechanics and concatenated in period order), one p-value, one verdict,
    and one level a calibration study can measure. What it replaced — K
    per-window p-values combined by `significance_rate > 0.5 AND mean_p <
    alpha`, optionally after a Benjamini-Hochberg pass — was a rule with no
    null distribution, sitting on a family whose size grew with the number of
    walk-forward folds.
    """

    observed_statistic: Optional[float]
    """`T_pool_obs`: the total log return of the pooled windows.

    `None` when NO window reached the pool. `float(np.sum([]))` is 0.0, and a
    reported 0.0000 is a measurement — of a stream that does not exist."""
    p_value: Optional[float]
    """`None` exactly when `verdict` is NOT_VALIDATABLE. A refused test reports
    no number, so nothing can be quoted out of context later."""
    p_min: float
    """`1 / (n_valid + 1)`, the smallest attainable p-value. It rises as
    replicates fail, which is what makes thin evidence visible."""
    n_valid_replicates: int
    n_attempted_replicates: int
    alpha: float
    verdict: PooledVerdict
    series_kind: ReturnSeriesKind
    granularity: GranularityResult
    """Distinct achievable values in the pooled null, measured on the run's own
    replicates (SC9). Recorded, never a gate on its own — the degradation the
    verdict does apply is the `p_min > alpha` one.

    Its `b` is `n_valid_replicates`, NOT `n_attempted_replicates`: a replicate
    that failed produced no achievable value, so counting it would report a
    resolution the null does not have."""
    autocorr_decisions: Tuple[AutocorrLadderDecision, ...]
    """One pre-flight decision per POOLED window, in period order.

    The design sketched a single `autocorr_decision`; a pooled verdict spans K
    windows and each is admitted to the stream on its own ladder decision, so
    one decision could only describe the pool by discarding the others."""
    composite_null_declaration: str
    """`COMPOSITE_NULL_DECLARATION` — what a rejection licenses (VT3)."""
    null_scope: str
    """`NARROW_NULL_SCOPE` — what the null is about, and what it is not (VT4)."""
    statistic_name: str
    n_windows_pooled: int
    n_windows_refused: int
    """Windows the pre-flight ladder kept out of the stream. Reported beside
    the verdict: a pooled p-value over 3 of 11 windows is a different claim
    from the same p-value over all 11."""
    pooled_bars: int
    """Length of the concatenated ALL_BARS stream the statistic is computed on."""
    descriptive_sharpe: float
    """Sharpe ratio of the pooled observed stream. DESCRIPTIVE (4b.2): reported
    for scale, drives no verdict."""
    descriptive_profit_factor: float
    """Gross simple-return gains over gross simple-return losses across the
    pooled BARS (not trades). DESCRIPTIVE (4b.2): drives no verdict."""
    refusal_reason: Optional[PooledRefusalReason] = None
    """Set exactly when `p_value` is None."""
    n_windows_unscorable: int = 0
    """Windows Layer 3 handed over that carried no scorable bar at all.

    They are not refusals — the ladder never saw them — and they are not
    pooled windows either, so without their own counter they would leave the
    run through a gap in the accounting. Reported beside the verdict and named
    in the narrative for the same reason `n_windows_refused` is."""

    @property
    def is_significant(self) -> Optional[bool]:
        """`p <= alpha`, not `<` — and `None` when there is no `p` at all.

        A `(b + 1) / (B + 1)` p-value lives on a lattice, and
        `src/simulation/calibration/tiers.py` certifies an EXACT attained level
        only when `alpha * (B + 1)` is an integer — i.e. only when the lattice
        point sitting ON alpha rejects. Discarding it attains one step below
        nominal.

        A refused verdict has no p-value, so it has no side of alpha to be on.
        Returning False there reported an OUTCOME for a test that never ran, and
        the reporting chain believed it: the layer detail copied the False,
        `ComprehensiveResults.get_failure_analysis` turned it into "Walk-forward
        results not statistically significant", and the validation report
        promoted that to a critical issue. Absence has to travel as absence.
        """
        if self.p_value is None:
            return None
        return self.verdict is PooledVerdict.PASS


@dataclass
class PooledOOSPermutationResult(PooledPermutationResult):
    """Pooled Layer 4 result carrying the P4b verdict and its evidence.

    Produced on EVERY run, including one where no window reached the pool: it is
    the object the verdict travels on, and the report reads the verdict through
    it. On a refused run its `observed_statistic` and `pooled_p_value` are None
    rather than placeholder numbers."""

    n_valid_permutations: int = 0
    """Replicates whose pooled statistic was finite — the p-value's denominator base."""
    n_attempted_permutations: int = 0
    p_min: float = 1.0
    """`1 / (n_valid + 1)`: the floor rises as replicates fail, so sparse
    evidence is visible rather than silently accepted."""
    series_kind: ReturnSeriesKind = ReturnSeriesKind.ALL_BARS
    autocorr_decisions: List[AutocorrLadderDecision] = field(default_factory=list)
    """One decision per pooled window, in period order."""
    verdict: Optional[PooledOOSVerdict] = None
    """The frozen verdict this result reports. `None` is unreachable from the
    layer; the field is optional only so the dataclass keeps a usable default."""
