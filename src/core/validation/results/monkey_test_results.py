"""Typed result and value objects for the P5 block-re-placement monkey test.

The monkey test asks one question: "is there edge in general?". D4 (revised
2026-08-21) answers it with a null that keeps everything the strategy actually
DID — the empirical multiset of trade blocks `(direction, duration)` and of gap
durations — and randomizes only their ORDER and PLACEMENT. n_trades, the full
duration multiset, the long/short mix and time in market are therefore
preserved exactly; entry/exit timing attribution is a different question and
deliberately out of scope.

`MonkeyPlacementResults` extends the shared `MonkeyTestResults` rather than
replacing it, so the orchestrator's `_resolve_layer_status` keeps finding
`recommendation` where it always was, while the P5-specific evidence
(placement algorithm, block structure, measured granularity, compound-null
declaration, scoring provenance) travels as TYPED fields the renderer consumes
and never recomputes (VT1, VT3).
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from src.core.result_types.tester_results import MonkeyTestResults
from src.core.return_series import ReturnSeriesKind
from src.simulation.calibration.report_types import GranularityResult


class PlacementAlgorithm(Enum):
    """How a monkey replicate re-places the observed position blocks.

    ``BLOCK_REPLACEMENT`` is the primary null (D4 revised 2026-08-21):
    permute the order of the trade blocks and, independently, the order of the
    gap durations, then lay them out alternately. ``CIRCULAR_ROTATION`` is an
    OPTIONAL variant kept for comparison only — it exposes just ``T``
    placements, so its Phipson-Smyth gap (`<= 0.5/T`) is NOT negligible and a
    block that wraps the boundary is split in two, breaking the duration
    multiset. It is never the default.
    """

    BLOCK_REPLACEMENT = "block_replacement"
    CIRCULAR_ROTATION = "circular_rotation"


@dataclass(frozen=True)
class PositionBlock:
    """One maximal run of a held, non-flat position in the real position series."""

    direction: int
    start: int
    duration: int

    def __post_init__(self) -> None:
        if self.direction not in (-1, 1):
            raise ValueError(f"direction must be -1 or 1, got {self.direction}")
        if self.start < 0:
            raise ValueError(f"start must be non-negative, got {self.start}")
        if self.duration < 1:
            raise ValueError(f"duration must be at least 1 bar, got {self.duration}")


@dataclass(frozen=True)
class BlockDecomposition:
    """The observed position series split into trade blocks and gap durations.

    ``gap_durations`` always has ``len(blocks) + 1`` entries: the leading flat
    segment, then one entry after each block (the last being the trailing flat
    segment). Entries may be 0 — a block starting at bar 0, or a direct
    reversal with no flat bar between two blocks. Carrying the leading and
    trailing segments explicitly is what makes total length invariant under a
    re-placement: `sum(durations) + sum(gap_durations) == total_bars`.
    """

    blocks: Tuple[PositionBlock, ...]
    gap_durations: Tuple[int, ...]
    total_bars: int

    def __post_init__(self) -> None:
        if len(self.gap_durations) != len(self.blocks) + 1:
            raise ValueError(
                f"gap_durations must have len(blocks)+1={len(self.blocks) + 1} entries, got {len(self.gap_durations)}"
            )
        accounted = sum(block.duration for block in self.blocks) + sum(self.gap_durations)
        if accounted != self.total_bars:
            raise ValueError(f"blocks and gaps account for {accounted} bars but total_bars is {self.total_bars}")

    @property
    def n_blocks(self) -> int:
        """Number of trades the observed run took."""
        return len(self.blocks)

    @property
    def duration_multiset(self) -> Tuple[int, ...]:
        """Sorted trade durations — the multiset a re-placement must preserve."""
        return tuple(sorted(block.duration for block in self.blocks))

    @property
    def long_short_mix(self) -> Tuple[int, int]:
        """``(n_long, n_short)`` blocks."""
        n_long = sum(1 for block in self.blocks if block.direction == 1)
        return n_long, len(self.blocks) - n_long

    @property
    def bars_in_market(self) -> int:
        """Total non-flat bars across all blocks."""
        return sum(block.duration for block in self.blocks)

    @property
    def time_in_market(self) -> float:
        """Fraction of the window spent holding a position."""
        if self.total_bars == 0:
            return 0.0
        return self.bars_in_market / self.total_bars


@dataclass(frozen=True)
class ScoringProvenance:
    """Which function produced the statistics, on which series, in which call.

    DG11's "One scoring path" scenario is answered from this object: observed
    and null statistics are columns of ONE scored matrix, so there is no second
    code path that could drift out of sync with the first.
    """

    scoring_function: str
    series_kind: ReturnSeriesKind
    n_scored_columns: int
    observed_column: int


@dataclass(frozen=True)
class ScoredColumns:
    """Criterion values and trade counts for every column of one scored matrix."""

    criterion_values: NDArray[np.float64]
    trade_counts: NDArray[np.int64]
    series_kind: ReturnSeriesKind
    scoring_function: str


@dataclass
class MonkeyPlacementResults(MonkeyTestResults):
    """Monkey-test result carrying the P5 block-re-placement evidence.

    Every field below has a default only because the inherited dataclass
    already declares defaulted fields; the layer populates all of them at its
    single construction site.
    """

    placement_algorithm: PlacementAlgorithm = PlacementAlgorithm.BLOCK_REPLACEMENT
    n_blocks: int = 0
    duration_multiset: Tuple[int, ...] = ()
    long_short_mix: Tuple[int, int] = (0, 0)
    time_in_market: float = 0.0
    placement_cardinality: float = 0.0
    """Number of distinct placements the null can reach (`m_t`). Reported so the
    Phipson-Smyth gap bound `1/(m_t+1)` is auditable rather than asserted."""
    null_statistics: Tuple[float, ...] = ()
    granularity: Optional[GranularityResult] = None
    """Measured, RECORDED, never a trigger — the escalation ladder was deleted
    with the D4 revision of 2026-08-21 (SC9)."""
    compound_null_declaration: str = ""
    scoring_provenance: Optional[ScoringProvenance] = None
    p_min: float = float("nan")
    n_valid: int = 0
    n_attempted: int = 0
    block_durations_summary: Tuple[int, int, int] = field(default=(0, 0, 0))
    """``(min, median, max)`` trade duration in bars — the compact profile P11
    renders next to the full multiset."""
