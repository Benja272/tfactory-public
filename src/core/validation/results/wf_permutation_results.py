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
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np
from numpy.typing import NDArray

from src.core.cache.algo_registry import register_algo_token
from src.core.result_types.tester_results import PooledPermutationResult
from src.core.return_series import ReturnSeriesKind
from src.simulation.autocorr_detection import AutocorrLadderDecision
from src.simulation.resampling import ResamplingPValue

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
register_algo_token("l4_replicate_mechanics", "v2")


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

        Mirrors Layer 3's own `carry_boundary` condition exactly. When it holds,
        the permutation basis sits on the last TRAINING bar (`oos_start - 1`)
        and the train->OOS transition is both permuted and scored. When it does
        not — the true series origin, or warm-up disabled — there is no prior
        information to carry and both sides fall back to the un-extended window.
        """
        return self.warmup_bars >= 1 and (self.oos_start - self.warmup_bars - 1) >= 0


class WindowRefusalReason(Enum):
    """Why a window carries no p-value.

    A window that reports nothing and a window that reports a non-significant
    p-value are different states, and the reason a report is missing decides
    whether the answer is "no evidence" or "not enough evidence to look".
    """

    AUTOCORRELATION_PREFLIGHT = "autocorrelation_preflight"
    """The DG8 ladder refused the window before any permutation was drawn."""
    REPLICATE_ATTRITION = "replicate_attrition"
    """Too few replicates survived to support a p-value (see
    `MAX_INVALID_REPLICATE_FRACTION`)."""
    DEGENERATE_NULL = "degenerate_null"
    """Enough replicates survived, but they carry no spread at all (see
    `MIN_NULL_STATISTIC_STD`). Distinct from attrition: nothing was lost, the
    null simply cannot distinguish anything, so `(n_better+1)/(n_valid+1)`
    would report a confident-looking p-value off zero information."""


@dataclass(frozen=True)
class WindowNullResult:
    """The null distribution and verdict for ONE walk-forward window."""

    artifact: OOSWindowArtifact
    observed_statistic: float
    null_statistics: NDArray[np.float64]
    """One entry per ATTEMPTED replicate. Non-finite marks a replicate that
    failed or produced an undefined statistic: EXCLUDED from the p-value and
    from its denominator, never replaced by 0.0 (DG2)."""
    null_total_returns: Optional[NDArray[np.float64]]
    """Total ALL_BARS log return per replicate, kept separately when the pooled
    statistic is TOTAL_RETURN but `config.metric` is something else."""
    p_value: Optional[ResamplingPValue]
    """None exactly when `refusal_reason` is set: either the autocorrelation
    pre-flight refused the window (a test known to be illegal is never run) or
    too few replicates survived to support one."""
    autocorr_decision: AutocorrLadderDecision
    series_kind: ReturnSeriesKind
    failed_replicates: int
    """Replicates that raised during generation or scoring."""
    degenerate_replicates: int
    """Replicates that completed but whose statistic was not finite (e.g. ROMAD
    on a null that never drew down). They are excluded like failures, which
    biases the surviving null upward for ratio metrics — the count makes that
    visible instead of hiding it behind a fabricated 0.0."""
    refusal_reason: Optional[WindowRefusalReason] = None
    """Set exactly when `p_value` is None."""
    corrected_p_value: Optional[float] = None
    """This window's multiplicity-corrected p-value, attached once the family
    is known. It rides on the record and NOT on a parallel list: the correction
    runs over the validatable windows only, so a positional index into it
    silently hands a refused window the NEXT window's corrected value."""


@dataclass
class PooledOOSPermutationResult(PooledPermutationResult):
    """Pooled Layer 4 result carrying the P4a evidence the shared type lacks."""

    n_valid_permutations: int = 0
    """Replicates whose pooled statistic was finite — the p-value's denominator base."""
    n_attempted_permutations: int = 0
    p_min: float = 1.0
    """`1 / (n_valid + 1)`: the floor rises as replicates fail, so sparse
    evidence is visible rather than silently accepted."""
    series_kind: ReturnSeriesKind = ReturnSeriesKind.ALL_BARS
    autocorr_decisions: List[AutocorrLadderDecision] = field(default_factory=list)
    """One decision per pooled window, in period order."""
