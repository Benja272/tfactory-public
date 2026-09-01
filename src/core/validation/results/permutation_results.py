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
from typing import Optional

from src.core.result_types.tester_results import PermutationResults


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
