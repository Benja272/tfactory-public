"""Typed result carrying the P9 Layer 2 replicate-fidelity evidence.

DG17 requires Layer 2's null replicates to run through the SAME search
procedure and budget the original in-sample run used, read from that run's
own configuration rather than assumed or hardcoded to a grid search.
``search_procedure`` and ``search_budget`` record what was actually used, and
``compound_null_declaration`` (VT3) states the null in plain language.

DG18/M5 decomposes the observed in-sample performance into
``total = trend + training_bias + skill``, verified against the reference
decomposition in ``MCPT_TRN.CPP:357,371,385-394`` (Masters, *Testing and
Tuning Market Trading Systems*, vendored read-only at
``research/reference-implementations/``, provenance in
``MCPT_TRN.PROVENANCE.md``):

- ``trend_per_return = (close[-1] - close[0]) / (n_bars - 1)`` over the
  IN-SAMPLE window's own (unpermuted) close prices. This is permutation
  INVARIANT: every replicate Layer 2 generates is a pure reordering of the
  same bar-to-bar movements (whole-array Fisher-Yates or block shuffle), and
  summation is commutative, so the total drift over the window is identical
  for the observed run and every replicate — exactly the property
  ``MCPT_TRN.CPP:357`` relies on ("the permutation preserves it, first/last
  prices are fixed").
- ``trend_component = (n_long_bars - n_short_bars) * trend_per_return`` per
  run (``MCPT_TRN.CPP:371``): the return attributable to net directional
  exposure alone, independent of timing skill.
- ``training_bias`` is the null replicates' mean of
  ``(replicate_metric - replicate_trend_component)``
  (``MCPT_TRN.CPP:385-386``, ``mean_training_bias``): how much extra
  performance a search run on trend-preserving, pattern-broken data finds
  beyond what its own net exposure explains — pure optimization/search bias.
- ``skill = (total - training_bias) - trend`` (``MCPT_TRN.CPP:393-394``):
  the residual, so ``total == trend + training_bias + skill`` holds by
  construction whenever the decomposition is computed.

Adaptation from the oracle, recorded here rather than silently assumed:
``MCPT_TRN.CPP`` counts TRADES (``nlong``/``nshort``) taken by its own
trading-rule internals. Layer 2 only has access to each replicate's per-bar
POSITION series (``OptimizationResult.best_signals``, populated by both
``StrategyOptimizer`` and ``HybridBayesianOptimizer``), not a trade list, so
``n_long_bars``/``n_short_bars`` here count IN-MARKET BARS, not trades. The
decomposition is only on the SAME scale as ``total`` when the configured
criterion is itself a return (``MetricType.TOTAL_RETURN``);
``decomposition_metric_is_return_scale`` records which case a given result
is, so a reader never mistakes a bar-drift number for a Sharpe-scale one.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

from src.core.result_types.tester_results import PermutationResults
from src.simulation.permutation_scheme import PermutationScheme


@dataclass
class PermutationFidelityResults(PermutationResults):
    """``PermutationResults`` extended with the P9 replicate-fidelity fields.

    Every field below has a default only because the inherited dataclass
    already declares defaulted fields; the layer populates all of them at its
    single construction site.
    """

    search_procedure: str = ""
    """The optimizer class the ORIGINAL run and every replicate both ran
    through (``type(context.optimizer).__name__``) — the same object, so the
    same procedure by construction. This is always populated (the class name
    is read straight off ``context.optimizer``, regardless of whether Layer
    1's cached result is available)."""
    search_budget: Optional[int] = None
    """Evaluations the ORIGINAL in-sample run performed
    (``OptimizationResult.n_evaluations`` from Layer 1's cached result) — the
    budget every replicate mirrors because it shares the same configured
    optimizer instance. ``None`` when Layer 1's cached result is unavailable
    (the budget is genuinely UNKNOWN, never reported as ``0``)."""
    compound_null_declaration: str = ""
    """Plain-language statement of what a rejection means (VT3): genuine
    in-sample edge, OR an equally powerful search finding it anyway on
    pattern-broken data."""

    min_trades_filter_applied: bool = False
    """Whether the adaptive min-trades threshold (``min_trades_threshold``)
    was actually passed to the optimizer for every replicate. ``False`` when
    the optimizer's own ``optimize`` signature does not accept
    ``min_trades_for_metric`` (see ``_resolve_optimizer_kwargs`` in
    ``permutation_layer.py``, DG17) — in that case the filter never ran, and
    ``min_trades_threshold`` is ``None`` rather than a value that looks like
    it ran and filtered nothing."""

    trend: float = float("nan")
    training_bias: float = float("nan")
    skill: float = float("nan")
    decomposition_metric_is_return_scale: bool = False
    decomposition_definition: str = ""
    """The exact formula and adaptation actually used, or the reason the
    decomposition was not computed (degenerate null, or the original/replicate
    per-bar signal series were unavailable)."""
    trend_per_return: float = float("nan")
    original_long_bars: int = 0
    original_short_bars: int = 0


@dataclass(frozen=True)
class PortfolioPermutationLayerResult:
    """Panel Layer 2 (design §4, VDG1): the in-sample permutation test of the
    panel Layer 1 grid SEARCH, not of one parameter set.

    Every replicate is one `TIME_ALIGNED_JOINT` draw shared by every asset,
    and the FULL grid Layer 1 searched is re-evaluated on it; the replicate's
    statistic is the max over its admissible columns (log-space portfolio
    ALL_BARS TOTAL_RETURN, the same objective Layer 1 maximized).
    """

    observed_statistic: float
    """Panel Layer 1's `best_objective` (log return), read from its cached
    result — never recomputed here."""
    p_value: float
    """NaN when `degenerate_null` (the layer is then NOT_VALIDATABLE)."""
    p_min: float
    """`1 / (n_valid + 1)`, the smallest p-value this null could produce."""
    alpha: float
    is_significant: bool
    recommendation: str
    """PASS / FAIL / NOT_VALIDATABLE — resolved by the orchestrator like any
    other Layer 2 result."""
    n_valid: int
    n_invalid: int
    """Replicates with no admissible grid column (the DG22 gate invalidated
    every column): NaN in `null_statistics`, excluded from the p-value's
    denominator, counted against the attempted total."""
    invalid_fraction: float
    degenerate_null: bool
    """The shared Layer 2 degenerate-null guard fired (near-zero null spread,
    or `invalid_fraction > MAX_INVALID_PERMUTATION_FRACTION`)."""
    null_statistics: Tuple[float, ...]
    """One entry per ATTEMPTED replicate, in replicate order; NaN marks an
    invalid replicate (never 0 or -inf)."""
    selected_indices: Tuple[Optional[int], ...]
    """Grid index of each replicate's winning column; None for an invalid
    replicate."""
    grid_size: int
    min_trades_threshold: int
    scheme: PermutationScheme
    root_seed: int
    """The root every replicate seed was derived from
    (`derive_panel_l2_seed(root_seed, r)`), so the null is replayable."""
    shared_index_digests: Tuple[str, ...]
    """One sha1 per replicate of its single shared intrabar+gap index pair
    (`PortfolioPermutationEvidence.shared_index_digest`, PP2): proof that
    every asset in replicate r was permuted by ONE draw. Stored as plain
    strings rather than the engine's evidence objects, so the result stays
    independent of `monte_carlo_engine`'s class identity when pickled."""
    n_assets: int
    preserve_trend: bool
    block_size: Optional[int]
    """The shared block length when `preserve_trend` (one per run: every
    replicate permutes the same observed movements), else None."""
    n_permutations_attempted: int
    """Replicates actually run: the Besag-Clifford stop point L when sequential
    stopping fired, otherwise `n_permutations_planned`."""
    n_permutations_planned: int
    """`PermutationLayerConfig.n_permutations`, the replicate budget R."""
    sequential_stop_h: Optional[int]
    """The Besag-Clifford h, or None for the fixed-R loop (GP4)."""
    sequential_stop_reached: bool
    """True when the h-th valid exceedance occurred within R replicates, so
    `p_value = h / n_valid`; False means p = (g+1)/(n_valid+1)."""
    compound_null_declaration: str
    """Plain-language statement of what a rejection means (VT3)."""
