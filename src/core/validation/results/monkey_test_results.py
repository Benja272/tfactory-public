"""Typed result and value objects for the P5 exposure-segment monkey test.

The monkey test asks one question: "is there edge in general?". D4 (revised
2026-08-24, superseding the 2026-08-21 block formulation) answers it with a
null whose exchangeable unit is the **exposure segment**: a maximal run of
NON-ZERO positions, carried VERBATIM including any direct reversals inside it.
A segment such as `(+1, +1, -1)` is ONE unit holding two trades and one
two-cost reversal junction; the null never takes it apart.

Two consequences make the null exact rather than approximate:

* Gaps BETWEEN segments are flat runs, hence `>= 1` bar by definition. Two
  segments can therefore never end up adjacent, and the merge that destroyed
  `n_trades` under the earlier block formulation is impossible **by
  construction** rather than by rejection or repair.
* Every transition cost the engine charges (1 unit per entry, 1 per exit, 2 per
  reversal) travels WITH the segment. Total transition cost is `2 * n_trades`
  in every replicate, so replicates are cost-exchangeable with the observed
  column and the permutation p-value is exact for order-invariant criteria (TOTAL_RETURN, SHARPE_RATIO) and empirically calibrated for the path-dependent drawdown family (ROMAD, MAX_DRAWDOWN) — see the default-criterion N1 size study.

The leading and trailing flat runs are pooled into a single `end_budget` that
each replicate splits uniformly at random between its two ends. That keeps the
window length invariant while letting either end be empty.

`MonkeyPlacementResults` extends the shared `MonkeyTestResults` rather than
replacing it, so the orchestrator's `_resolve_layer_status` keeps finding
`recommendation` where it always was, while the P5-specific evidence
(placement algorithm, segment structure, measured granularity, compound-null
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
    """How a monkey replicate re-places the observed exposure segments.

    ``SEGMENT_REPLACEMENT`` is the primary null (D4 revised 2026-08-24):
    permute the order of the exposure segments, independently permute the
    interior gap multiset among the interior slots, and split the pooled
    end budget at random between the two ends. ``CIRCULAR_ROTATION`` is an
    OPTIONAL variant kept for comparison only — it exposes just ``T``
    placements, so its Phipson-Smyth gap (`<= 0.5/T`) is NOT negligible, and a
    segment that wraps the window boundary is split in two, which breaks both
    the segment multiset and the transition-cost count. It is never the default
    and it is NOT covered by the round-trip guard.
    """

    SEGMENT_REPLACEMENT = "segment_replacement"
    CIRCULAR_ROTATION = "circular_rotation"


@dataclass(frozen=True)
class ExposureSegment:
    """One maximal run of NON-ZERO positions, kept verbatim.

    ``values`` is the internal position sequence exactly as the strategy held
    it, so a segment may contain direct reversals: `(+1, +1, -1)` is a single
    segment carrying two trades and one reversal junction. The null moves the
    segment; it never reorders or splits what is inside it.
    """

    values: Tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.values) < 1:
            raise ValueError("an exposure segment must hold at least one bar")
        if any(value not in (-1, 1) for value in self.values):
            raise ValueError(f"an exposure segment holds only -1 or 1; got {self.values}")

    @property
    def duration(self) -> int:
        """Number of in-market bars the segment occupies."""
        return len(self.values)

    @property
    def n_reversals(self) -> int:
        """Direct reversal junctions inside the segment (each costs 2 units)."""
        return sum(1 for a, b in zip(self.values, self.values[1:]) if a != b)

    @property
    def n_trades(self) -> int:
        """Trades the engine extracts from this segment: one per same-sign run."""
        return self.n_reversals + 1

    @property
    def trade_durations(self) -> Tuple[int, ...]:
        """Per-trade bar counts inside the segment, in order."""
        durations: list[int] = []
        run = 1
        for previous, current in zip(self.values, self.values[1:]):
            if current == previous:
                run += 1
            else:
                durations.append(run)
                run = 1
        durations.append(run)
        return tuple(durations)

    @property
    def long_short_bars(self) -> Tuple[int, int]:
        """``(n_long_bars, n_short_bars)`` inside the segment."""
        n_long = sum(1 for value in self.values if value == 1)
        return n_long, self.duration - n_long


@dataclass(frozen=True)
class LayoutInvariants:
    """Everything a valid re-placement must leave untouched.

    The production round-trip guard re-extracts each generated layout and
    compares THIS object against the observed one. Equality is the proof that
    the replicate is exchangeable with the observed column; a mismatch raises,
    and is never silently repaired.
    """

    segment_multiset: Tuple[Tuple[int, ...], ...]
    interior_gap_multiset: Tuple[int, ...]
    end_budget: int
    layout_bars: int
    n_trades: int
    trade_duration_multiset: Tuple[int, ...]
    long_short_bars: Tuple[int, int]
    bars_in_market: int
    transition_cost_units: int


@dataclass(frozen=True)
class SegmentDecomposition:
    """The observed layout window split into exposure segments and gaps.

    ``interior_gaps`` holds the flat runs BETWEEN consecutive segments, so it
    has ``max(n_segments - 1, 0)`` entries and every entry is at least 1 — that
    lower bound is what makes segment merges impossible. The leading and
    trailing flat runs are NOT stored separately: they are pooled into
    ``end_budget``, which each replicate re-splits between its two ends.
    """

    segments: Tuple[ExposureSegment, ...]
    interior_gaps: Tuple[int, ...]
    end_budget: int
    layout_bars: int

    def __post_init__(self) -> None:
        expected_gaps = max(len(self.segments) - 1, 0)
        if len(self.interior_gaps) != expected_gaps:
            raise ValueError(
                f"interior_gaps must have max(n_segments-1, 0)={expected_gaps} entries, got {len(self.interior_gaps)}"
            )
        if any(gap < 1 for gap in self.interior_gaps):
            raise ValueError(f"interior gaps separate segments and are at least 1 bar; got {self.interior_gaps}")
        if self.end_budget < 0:
            raise ValueError(f"end_budget must be non-negative, got {self.end_budget}")
        accounted = sum(segment.duration for segment in self.segments) + sum(self.interior_gaps) + self.end_budget
        if accounted != self.layout_bars:
            raise ValueError(f"segments and gaps account for {accounted} bars but layout_bars is {self.layout_bars}")

    @property
    def n_segments(self) -> int:
        """Number of exchangeable units the null re-places."""
        return len(self.segments)

    @property
    def n_trades(self) -> int:
        """Trades the engine extracts — segments plus their internal reversals."""
        return sum(segment.n_trades for segment in self.segments)

    @property
    def n_reversals(self) -> int:
        """Direct reversal junctions across all segments."""
        return sum(segment.n_reversals for segment in self.segments)

    @property
    def duration_multiset(self) -> Tuple[int, ...]:
        """Sorted per-TRADE durations — the multiset a re-placement preserves."""
        return tuple(sorted(duration for segment in self.segments for duration in segment.trade_durations))

    @property
    def segment_multiset(self) -> Tuple[Tuple[int, ...], ...]:
        """Sorted segment value tuples — the exchangeable units themselves."""
        return tuple(sorted(segment.values for segment in self.segments))

    @property
    def long_short_mix(self) -> Tuple[int, int]:
        """``(n_long_bars, n_short_bars)`` across the whole layout window."""
        n_long = sum(segment.long_short_bars[0] for segment in self.segments)
        return n_long, self.bars_in_market - n_long

    @property
    def bars_in_market(self) -> int:
        """Total non-flat bars across all segments."""
        return sum(segment.duration for segment in self.segments)

    @property
    def time_in_market_layout(self) -> float:
        """In-market bars over ``layout_bars`` — the LAYOUT-window fraction.

        Deliberately NOT the same denominator as ``ReturnSeries.time_in_market``,
        which divides by every aligned bar the engine scored, i.e.
        ``layout_bars + RESERVED_TRAILING_FLAT_BARS``. The two differ by the
        reserved flat bars and are therefore never interchangeable; the suffix
        exists so a reader can tell which one they are holding.
        """
        if self.layout_bars == 0:
            return 0.0
        return self.bars_in_market / self.layout_bars

    @property
    def transition_cost_units(self) -> int:
        """Cost units the engine charges: 1 per entry, 1 per exit, 2 per reversal.

        Every segment is followed by a flat bar (interior gaps are >= 1 and the
        layout window is followed by a reserved flat bar), so every trade pays
        both sides and the total collapses to ``2 * n_trades``. Constant across
        every replicate — this is the identity F2 turns on.
        """
        return 2 * self.n_trades

    @property
    def invariants(self) -> LayoutInvariants:
        """The exchangeability certificate the round-trip guard compares."""
        return LayoutInvariants(
            segment_multiset=self.segment_multiset,
            interior_gap_multiset=tuple(sorted(self.interior_gaps)),
            end_budget=self.end_budget,
            layout_bars=self.layout_bars,
            n_trades=self.n_trades,
            trade_duration_multiset=self.duration_multiset,
            long_short_bars=self.long_short_mix,
            bars_in_market=self.bars_in_market,
            transition_cost_units=self.transition_cost_units,
        )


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
    """Monkey-test result carrying the P5 exposure-segment evidence.

    Every field below has a default only because the inherited dataclass
    already declares defaulted fields; the layer populates all of them at its
    single construction site.
    """

    placement_algorithm: PlacementAlgorithm = PlacementAlgorithm.SEGMENT_REPLACEMENT
    n_segments: int = 0
    """Exposure segments re-placed. A segment may carry several trades."""
    n_trades: int = 0
    """Trades the engine extracts — segments plus their internal reversals."""
    n_reversals: int = 0
    duration_multiset: Tuple[int, ...] = ()
    """Sorted per-TRADE durations, preserved exactly by every replicate."""
    segment_multiset: Tuple[Tuple[int, ...], ...] = ()
    """The exchangeable units themselves, verbatim and sorted."""
    interior_gap_multiset: Tuple[int, ...] = ()
    end_budget: int = 0
    """Leading + trailing flat bars, pooled and re-split per replicate."""
    long_short_mix: Tuple[int, int] = (0, 0)
    """``(n_long_bars, n_short_bars)`` over the layout window."""
    time_in_market_layout: float = 0.0
    """In-market bars over ``layout_bars``. See
    ``SegmentDecomposition.time_in_market_layout`` for why the denominator is
    named — ``ReturnSeries.time_in_market`` uses a different one."""
    transition_cost_units: int = 0
    """``2 * n_trades`` — identical in the observed column and every replicate."""
    layout_bars: int = 0
    """Effective window the layout occupies: total bars minus the Contract A
    bar the engine discards, minus the reserved trailing flat bar."""
    placement_assignments: float = 0.0
    """Size of the GROUP ACTION the sampler draws from — segment orders times
    interior-gap orders times end splits. This is what the null samples, but it
    OVER-counts layouts whenever the segment or gap multisets repeat, so it is
    an UPPER bound on distinct layouts and must not drive the Phipson-Smyth
    argument (see the field below)."""
    placement_distinct_layouts_lower_bound: float = 0.0
    """Lower bound on the number of DISTINCT layouts the null can reach, with
    the multiplicity factorials divided out. This is the number the
    Phipson-Smyth gap bound `1/(m_t+1)` must be computed from: a smaller group
    means a WIDER gap, so bounding it from below is the only safe direction.
    Reported alongside the assignment count so the argument is auditable rather
    than asserted."""
    random_seed: int = 0
    """The seed the null was actually drawn from. When the execution context
    carries no `random_state`, one is derived ONCE from OS entropy and recorded
    here, so a run started without a seed is still reproducible from its own
    result — the layer never records a seed it did not use."""
    null_statistics: Tuple[float, ...] = ()
    granularity: Optional[GranularityResult] = None
    """Measured, RECORDED, never a trigger — the escalation ladder was deleted
    with the D4 revision of 2026-08-21 (SC9)."""
    compound_null_declaration: str = ""
    scoring_provenance: Optional[ScoringProvenance] = None
    p_min: float = float("nan")
    n_valid: int = 0
    n_attempted: int = 0
    trade_durations_summary: Tuple[int, int, int] = field(default=(0, 0, 0))
    """``(min, median, max)`` trade duration in bars — the compact profile P11
    renders next to the full multiset."""
