"""
Layer 4: Walk-Forward Permutation Test — ONE pooled OOS verdict

Every OOS window is re-scored under a null in which the window's own bar
movements are permuted while its parameters stay fixed, and the windows are
then CONCATENATED IN PERIOD ORDER into a single pooled statistic. There is one
null, one p-value and one verdict per run, whatever the number of folds
(P4b/`DG3`).

What that replaced: K per-window p-values combined by `significance_rate > 0.5
AND mean_p < alpha`, with an optional Benjamini-Hochberg pass over them. Three
problems in one rule — a hypothesis family that grew with the fold count, a
combination criterion that is not a statistic and has no null distribution, and
an FDR correction controlling a false-DISCOVERY rate over windows, which
answers "which windows had edge" rather than the question the layer asks. All
of it is deleted, along with `WindowNullResult.p_value` and its corrected
counterpart: a window record is DESCRIPTIVE now.

The attrition and degenerate-null guards run on the POOLED replicate series,
because that is the series the verdict is computed from. Applied to a window's
display-metric statistics they could pass while the deciding series had almost
nothing left in it.

P4a made the null replicates and the observed run share one set of mechanics
on the SINGLE-ASSET path (`_run_window` / `_execute_layer`):

* the permutation basis sits on the LAST TRAINING bar, so the train->OOS
  transition is itself permuted and the boundary bar is scored on both sides
  (registry item 19, `DG5`);
* every replicate is prepended REAL, unpermuted warm-up bars as indicator
  context — never scored, never permuted — so a null trades the same bars the
  observed run traded instead of starting cold (registry item 11, `DG4`);
* each `(window, replicate)` pair draws its own permutation from a seed
  DERIVED statelessly from `(random_state, period_idx, perm_idx)`, so two
  equal-length windows no longer share one index array (registry item 17,
  `DG6`);
* the pooled p-value comes from the single `resampling_p_value` primitive over
  the VALID replicate count; a replicate that fails is excluded and never
  filled with 0.0 (`DG1`, `DG2`, follow-up F6).

The PANEL path (`_execute_panel_layer`, Slice 3b/task 3.33) shares `DG4`,
`DG6`, `DG1`/`DG2`/F6 above, but narrows `DG5`: its permutation basis sits at
`oos_start`, not `oos_start - 1`, so the carried transition bar is a shared
real value rather than a permuted observation on the null side (verified
scope, `panel_windows.BOUNDARY_CARRY_PORTED_REASON`,
`docs/STATISTICAL_FRAMEWORK.md` §6.3). Moving the panel basis to
`oos_start - 1` for full DG5 parity is a registered follow-up, not yet done.

Scoring is on `ALL_BARS` throughout (registry item 20/RS4): the observed side
is Layer 3's cached `Backtester.net_bar_returns()` output (C2/D2) and the null
side is the same accessor on a PRIVATE `Backtester`, so the pipeline's shared
matrix cache is never replaced. The autocorrelation pre-flight ladder runs on
the observed `IN_MARKET_BARS` series (RS6) before any permutation is drawn.
"""

import traceback
import warnings
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.backtest import Backtester
from src.core.metrics import calculate_performance_metrics
from src.core.portfolio_return_series import PortfolioReturnSeriesProducer
from src.core.result_types.backtest_results import PanelPositions
from src.core.result_types.tester_results import (
    OOSPeriodResult,
    PermutationInterpretation,
    WalkForwardPermutationResults,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from src.core.return_series import ReturnSeriesKind, ReturnSeriesProducer
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import WalkForwardLayerConfig, WFPermutationLayerConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.base.layer_base import BaseValidationLayer
from src.core.validation.layers.walk_forward_layer import PanelWindowSelection, pooled_panel_oos_bar_returns
from src.core.validation.panel_windows import TRANSITION_BAR_EXCLUSION_REASON, DateWindow
from src.core.validation.results.wf_permutation_results import (
    COMPOSITE_NULL_DECLARATION,
    NARROW_NULL_SCOPE,
    POOLED_STATISTIC,
    OOSWindowArtifact,
    PooledOOSPermutationResult,
    PooledOOSVerdict,
    PooledRefusalReason,
    PooledVerdict,
    WindowNullResult,
    WindowRefusalReason,
)
from src.logger_instance import validation_logger
from src.preprocessing import MetricType, MultiMarketOHLC, OHLCData
from src.simulation import MonteCarloEngine
from src.simulation.autocorr_detection import AutocorrelationGate, AutocorrLadderDecision, AutocorrTier
from src.simulation.calibration.granularity import GranularityResult, measure_granularity
from src.simulation.permutation_scheme import PermutationScheme
from src.simulation.resampling import Alternative, resampling_p_value

PANEL_MIN_NULL_STATISTIC_STD = 1e-12
"""Panel analog of `MIN_NULL_STATISTIC_STD` (below): the pooled portfolio null
must carry real spread or the verdict is uninformative regardless of the
observed value. Measured non-degenerate for the pooled ALL_BARS STRATEGY-return
statistic on real panels (Slice 3 apply's DG21 calibration gate, std orders of
magnitude above this floor) -- this constant is the safety floor, not the
expected scale."""

PANEL_MAX_INVALID_REPLICATE_FRACTION = 0.5
"""Judgment Day round 1, Block 1: panel analog of `MAX_INVALID_REPLICATE_FRACTION`
(below), same value and semantics, applied to the POOLED panel replicate
series (`null_totals`) rather than the single-asset one. When more than this
fraction of the ATTEMPTED pooled replicates are non-finite -- a window's null
replicate failed at that index, which the pooled sum then propagates as NaN
(P4b's contract) -- the surviving panel null is too thin to place the
observation in, and the run is reported NOT_VALIDATABLE rather than a
confident-looking p-value."""


@dataclass(frozen=True)
class PortfolioPooledVerdict:
    """The single panel Layer 4 verdict (DG21): one statistic, one p-value,
    one verdict over N assets and K windows -- generalizes `PooledOOSVerdict`
    without a per-asset or per-window gate anywhere in the panel path.
    """

    observed_statistic: Optional[float]
    p_value: Optional[float]
    p_min: float
    n_valid_replicates: int
    n_attempted_replicates: int
    alpha: float
    verdict: PooledVerdict
    scheme_name: str
    independent_per_asset_justification: Optional[str]
    symbols: List[str]
    as_of_date: pd.Timestamp
    n_windows: int
    shared_index_digests: List[List[str]]
    """One inner list per pooled window, holding one digest per attempted
    replicate in seed order (PP4): each digest is proof that every asset in
    that replicate shared the identical permutation draw."""
    refusal_reason: Optional[PooledRefusalReason] = None
    """Judgment Day round 1, Block 1: set exactly when `verdict` is
    NOT_VALIDATABLE, reusing the single-asset `PooledRefusalReason` enum so a
    refusal is typed and named rather than an unlabeled NOT_VALIDATABLE."""
    transition_bar_excluded: bool = True
    """Slice 3b (task 3.33): `False` when the Contract-A boundary carry
    recovered every window's own transition bar on both the observed and null
    series this run (see `BOUNDARY_CARRY_PORTED_REASON`); mirrors Layer 3's
    own declaration exactly (read from Layer 3's cache, not recomputed)."""
    transition_bar_exclusion_reason: str = TRANSITION_BAR_EXCLUSION_REASON

    @property
    def is_significant(self) -> bool:
        return self.verdict is PooledVerdict.PASS


@dataclass(frozen=True)
class PortfolioPooledResult:
    """Report-facing panel Layer 4 record carrying the verdict and its null."""

    verdict: PortfolioPooledVerdict
    null_statistics: List[float]


MAX_INVALID_REPLICATE_FRACTION = 0.5
"""Attrition floor: ONE half of the Layer 2 analog of
`MAX_INVALID_PERMUTATION_FRACTION` (the other is `MIN_NULL_STATISTIC_STD`,
Layer 2's zero-variance half — a null can lose no draws at all and still be
unusable).

Applied to the POOLED replicate series, which is the series the verdict is
computed from (P4b). When more than this fraction of the ATTEMPTED pooled
replicates are non-finite, the surviving null is too thin to place the
observation in, and the run is reported NOT_VALIDATABLE instead of carrying a
confident-looking p-value. The Phipson-Smyth denominator already widens `p_min`
as replicates fail, but it cannot say that the null it widened is no longer a
usable reference distribution — that is what this floor is for."""

MIN_NULL_STATISTIC_STD = 1e-12
"""Degenerate-null tolerance, the other half of the Layer 2 analog.

`permutation_layer.py` refuses a null whose replicate statistics have
effectively no spread, because `p = (n_better + 1) / (n_valid + 1)` then looks
arbitrarily significant for ANY observed value while the null carries no
information at all. An exact `== 0` test would miss floating-point noise like
1e-15, so the comparison is against this tolerance. Applied to the POOLED
replicate series, for the same reason the attrition floor is."""

LOWER_IS_BETTER_METRICS = frozenset({MetricType.MAX_DRAWDOWN})
"""Metrics whose GOOD direction is down.

The pooled test counts `null >= observed` (`Alternative.GREATER`), so one of
these would invert it: the deepest-drawdown run would score the smallest
p-value. `POOLED_STATISTIC` is fixed at TOTAL_RETURN and cannot be one of them
(asserted at import), but `WFPermutationLayerConfig.metric` still selects the
per-window descriptive panel, which is rendered as observed-versus-null with a
signed effect size — a lower-is-better criterion inverts the READING of that
panel exactly as it would have inverted the test."""

UNREPRODUCIBLE_METRICS = {
    MetricType.ROMAD_CAR: (
        "calculate_performance_metrics's romad_car branch (calculate_romad_car_from_returns) has no "
        "use_permutations parameter at all -- CAGR/CAR has no historical/non-stochastic analogue -- so it always "
        "re-enters the Vince Monte Carlo drawdown with an UNSEEDED random_state: the observed statistic and every "
        "replicate would each be scored against a different random sample, and no p-value derived from them is "
        "reproducible from this layer's seed. (The separate F7-c CAGR-horizon defect this metric used to also "
        "inherit is fixed; the refusal stands on the unseeded-RNG reason alone.) The metric is refused rather "
        "than silently scored"
    )
}
"""Metrics this layer refuses because scoring them is not reproducible.

Rejected here, on the CONFIGURATION the layer runs with, rather than in
`WFPermutationLayerConfig` itself: the config is a plain dataclass whose fields
`_execute_layer` also overwrites from `**layer_params`, so a `__post_init__`
guard would be bypassed by exactly the path a caller is most likely to use.
The Monkey layer refuses the same metric for the same reason (P5, Benjamin
2026-08-25); this is that precedent applied to Layer 4."""


class ReplicateAlignmentError(RuntimeError):
    """A window's scored slice does not match its declared shape.

    This is a Layer 4 invariant violation — a bug in the slicing arithmetic,
    never a property of the data — so it must escape the replicate loop's
    failure accounting instead of being tallied as one more failed replicate.
    """


def _allowed_metric_names() -> List[str]:
    """Metric names a Layer 4 guard may legitimately recommend.

    Both refusals print this list, so neither can suggest a metric the other
    one rejects — the lower-is-better guard used to recommend ROMAD_CAR."""
    return sorted(m.name for m in MetricType if m not in LOWER_IS_BETTER_METRICS and m not in UNREPRODUCIBLE_METRICS)


def derive_permutation_seed(random_state: int, period_idx: int, perm_idx: int) -> int:
    """Seed for one `(window, replicate)` permutation draw — pure and stateless.

    `SeedSequence.spawn()` MUTATES its parent's `n_children_spawned`, so seeds
    derived lazily through it become a function of CALL ORDER (the P5 lesson:
    running a subset of replicates then produced a different null than running
    all of them). Passing `spawn_key` to the constructor derives the same child
    without touching any shared state, so `derive(root, w, b)` replays exactly
    however it is reached.

    Args:
        random_state: The run's root seed.
        period_idx: 0-based walk-forward window index.
        perm_idx: 0-based replicate index within that window.

    Returns:
        A seed in `[0, 2**32)`, the domain `np.random.seed` accepts.
    """
    sequence = np.random.SeedSequence(entropy=int(random_state), spawn_key=(int(period_idx), int(perm_idx)))
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


PANEL_L2_STREAM = 2**32 - 1
"""Spawn-key stream reserved for panel Layer 2 replicates (design §4).

Layer 4 keys its draws `(period_idx, perm_idx)` with `period_idx` a 0-based
window index, so reserving the top uint32 value as panel Layer 2's first key
element keeps the two layers' key spaces disjoint for any realistic window
count."""


def derive_panel_l2_seed(random_state: int, replicate_idx: int) -> int:
    """Seed for one panel Layer 2 replicate — pure and stateless.

    Same construction as `derive_permutation_seed` (a `spawn_key` passed to
    the constructor, never `SeedSequence.spawn()`), on the `PANEL_L2_STREAM`
    key so a Layer 2 replicate never reuses a Layer 4 `(window, replicate)`
    draw. One seed yields ONE shared draw that every asset and every grid
    column of the replicate is evaluated on.

    Args:
        random_state: The run's root seed.
        replicate_idx: 0-based Layer 2 replicate index.

    Returns:
        A seed in `[0, 2**32)`.
    """
    sequence = np.random.SeedSequence(entropy=int(random_state), spawn_key=(PANEL_L2_STREAM, int(replicate_idx)))
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def pooled_descriptive_profit_factor(bar_returns: NDArray[np.float64]) -> float:
    """Gross gains over gross losses across the pooled BARS.

    Bar-level, not trade-level: the pooled stream is a concatenation of
    ALL_BARS windows and carries no trade boundaries. Log returns are converted
    to simple returns first, because a ratio of sums is only a profit factor on
    a scale where the sums are money.

    DESCRIPTIVE (4b.2). Returns `inf` when the stream never lost — a real
    statement about the sample, not a defect to be capped.
    """
    simple = np.exp(np.asarray(bar_returns, dtype=np.float64)) - 1.0
    gains = float(np.sum(simple[simple > 0.0]))
    losses = float(-np.sum(simple[simple < 0.0]))
    if losses == 0.0:
        return float("inf") if gains > 0.0 else float("nan")
    return gains / losses


def _panel_refusal(
    n_valid_count: int,
    reason: PooledRefusalReason,
    *,
    observed_total: Optional[float],
    n_attempted: int,
    config: WFPermutationLayerConfig,
    scheme: PermutationScheme,
    justification: Optional[str],
    symbols: List[str],
    universe: MultiMarketOHLC,
    n_windows: int,
    shared_digests: List[List[str]],
    transition_bar_excluded: bool,
    transition_bar_exclusion_reason: str,
) -> PortfolioPooledVerdict:
    """The NOT_VALIDATABLE pooled panel verdict for `reason` (no p-value is reported)."""
    return PortfolioPooledVerdict(
        observed_statistic=observed_total,
        p_value=None,
        p_min=1.0 / (n_valid_count + 1),
        n_valid_replicates=n_valid_count,
        n_attempted_replicates=n_attempted,
        alpha=config.alpha,
        verdict=PooledVerdict.NOT_VALIDATABLE,
        scheme_name=scheme.name,
        independent_per_asset_justification=justification,
        symbols=symbols,
        as_of_date=universe.index[-1],
        n_windows=n_windows,
        shared_index_digests=shared_digests,
        refusal_reason=reason,
        transition_bar_excluded=transition_bar_excluded,
        transition_bar_exclusion_reason=transition_bar_exclusion_reason,
    )


@dataclass(frozen=True)
class _PanelNullSetup:
    """Run-wide inputs shared by every panel null replicate."""

    universe: MultiMarketOHLC
    symbols: List[str]
    weights: Optional[Dict[str, float]]
    scheme: PermutationScheme
    justification: Optional[str]
    allow_long: bool
    allow_short: bool
    root_seed: int
    backtester: Backtester
    engine: MonteCarloEngine


@dataclass(frozen=True)
class _PanelNullWindow:
    """Per-window inputs shared by every null replicate of one admitted window."""

    period_idx: int
    strategy: Strategy
    warmup: int
    oos_universe: MultiMarketOHLC
    has_boundary_carry: bool
    has_prior_bar: bool
    warm_markets: List[OHLCData]
    prior_bars: Optional[List[OHLCData]]


@dataclass(frozen=True)
class _PanelWindowNull:
    """One window's null totals (NaN where a replicate failed), digests and failure count."""

    null_totals: NDArray[np.float64]
    digests: List[str]
    n_failed: int


@dataclass(frozen=True)
class _PanelPooledNull:
    """The pooled panel null: summed totals, per-window digests and admitted-window count."""

    null_totals: NDArray[np.float64]
    shared_digests: List[List[str]]
    n_pooled_windows: int


@dataclass(frozen=True)
class _WindowPassOutcome:
    """Everything the single-asset window pass hands to the pooled verdict."""

    permutation_results: List[dict]
    window_results: List[WindowNullResult]
    n_unscorable: int


@dataclass(frozen=True)
class _WindowReplicateNull:
    """One window's replicate statistics (NaN where unscored) and attrition counts."""

    null_statistics: NDArray[np.float64]
    null_total_returns: NDArray[np.float64]
    failed: int
    degenerate: int


class WFPermutationLayer(BaseValidationLayer):
    """
    Layer 4: Walk-Forward Permutation Test

    This layer performs walk-forward permutation testing using cached OOS data for massive speedup.
    Achieves ~40% performance improvement by:
    1. Using cached walk-forward results as baseline
    2. Only permuting OOS data, not re-running full walk-forward
    3. Leveraging cached optimal parameters per period
    4. Using OHLCData for efficient permutation operations
    """

    def __init__(self):
        super().__init__("Layer 4: Walk-Forward Permutation Test", "layer_4_wf_permutation")

    def _execute_panel_layer(
        self, context: LayerExecutionContext, config: WFPermutationLayerConfig
    ) -> PortfolioPooledResult:
        """Panel Layer 4 (DG21, PP4): ONE pooled verdict over the portfolio.

        Permutes WITHIN each OOS window with rows shared across every asset in
        that window (`generate_portfolio_permutation_batch`, Slice 1), stitches
        windows by SUMMING their contributions (log returns are additive across
        bars, so summing each window's total equals summing the concatenated
        stream), and derives exactly one p-value from the existing
        `resampling_p_value` primitive. No per-asset or per-window gate exists
        anywhere in this path.
        """
        universe = context.universe
        MultiMarketOHLC.require_aligned_universe(universe.markets)
        memory_cache = context.get_memory_cache()
        if not memory_cache.get("_panel_base_walk_forward_complete", False):
            raise RuntimeError("Layer 4 panel requires Layer 3 panel results. Run Layer 3 (panel) first.")

        windows: List[DateWindow] = memory_cache["_panel_windows"]
        symbols: List[str] = memory_cache["_panel_symbols"]
        weights: Optional[Dict[str, float]] = memory_cache["_panel_weights"]
        selections: Dict[int, PanelWindowSelection] = memory_cache["_panel_window_selections"]
        scheme: PermutationScheme = memory_cache["_panel_scheme"]
        justification: Optional[str] = memory_cache["_panel_justification"]
        allow_long: bool = memory_cache["_panel_allow_long"]
        allow_short: bool = memory_cache["_panel_allow_short"]
        warmup_bars_config: int = memory_cache["_panel_warmup_bars"]
        observed_cache: Dict[int, NDArray[np.float64]] = memory_cache["_panel_oos_bar_returns_cache"]
        # Slice 3b (task 3.33): read, never recompute -- Layer 3 already
        # decided this per-run, and the null loop below applies the identical
        # per-window `has_boundary_carry` condition to stay symmetric with it.
        panel_transition_bar_excluded: bool = memory_cache.get("_panel_transition_bar_excluded", True)
        panel_transition_bar_exclusion_reason: str = memory_cache.get(
            "_panel_transition_bar_exclusion_reason", TRANSITION_BAR_EXCLUSION_REASON
        )

        # Same pooling rule, same cache as Layer 3's `pooled_oos_total_return`
        # (PVP5): the observed criterion is Layer 3's pooled statistic.
        observed_total = float(np.sum(pooled_panel_oos_bar_returns(observed_cache))) if observed_cache else None

        backtester = Backtester(commission_type="percentage")
        engine = MonteCarloEngine(use_gpu=False)
        root_seed = self._resolve_seed(context)
        setup = _PanelNullSetup(
            universe=universe,
            symbols=symbols,
            weights=weights,
            scheme=scheme,
            justification=justification,
            allow_long=allow_long,
            allow_short=allow_short,
            root_seed=root_seed,
            backtester=backtester,
            engine=engine,
        )

        pooled = self._run_panel_pooled_null(context, setup, windows, selections, warmup_bars_config, config)
        null_totals = pooled.null_totals

        verdict = self._panel_pooled_verdict(
            observed_total,
            null_totals,
            config,
            symbols,
            universe,
            scheme,
            justification,
            pooled.n_pooled_windows,
            pooled.shared_digests,
            panel_transition_bar_excluded,
            panel_transition_bar_exclusion_reason,
        )
        validation_logger.log_progress(f"Portfolio pooled verdict: {verdict.verdict.value}")
        return PortfolioPooledResult(verdict=verdict, null_statistics=[float(x) for x in null_totals])

    def _run_panel_pooled_null(
        self,
        context: LayerExecutionContext,
        setup: _PanelNullSetup,
        windows: List[DateWindow],
        selections: Dict[int, PanelWindowSelection],
        warmup_bars_config: int,
        config: WFPermutationLayerConfig,
    ) -> _PanelPooledNull:
        """Sum every admitted window's null replicates into the pooled null."""
        n_attempted = config.n_permutations
        null_totals = np.zeros(n_attempted, dtype=np.float64)
        shared_digests: List[List[str]] = []

        n_pooled_windows = 0
        for period_idx, window in enumerate(windows):
            selection = selections[period_idx]
            if not selection.admitted:
                # Symmetric with Layer 3: a window that scored nothing on the
                # observed side contributes nothing to the null either.
                continue
            n_pooled_windows += 1
            null_window = self._build_panel_null_window(
                context, setup.universe, window, selection, period_idx, warmup_bars_config
            )
            window_null = self._run_panel_window_null(setup, null_window, config)

            # Windows sum into the pooled statistic (log returns are additive
            # across bars): one window failing at replicate `b` makes that
            # replicate's pooled total non-finite, matching the single-asset
            # pooled contract.
            null_totals += window_null.null_totals
            shared_digests.append(window_null.digests)
            if window_null.n_failed:
                validation_logger.log_progress(
                    f"Window {period_idx + 1}: {window_null.n_failed}/{n_attempted} null replicates failed "
                    "(counted, not silently dropped)"
                )
        return _PanelPooledNull(
            null_totals=null_totals, shared_digests=shared_digests, n_pooled_windows=n_pooled_windows
        )

    @staticmethod
    def _build_panel_null_window(
        context: LayerExecutionContext,
        universe: MultiMarketOHLC,
        window: DateWindow,
        selection: PanelWindowSelection,
        period_idx: int,
        warmup_bars_config: int,
    ) -> _PanelNullWindow:
        """Fix everything one admitted window's replicates share."""
        # θ̂_w is fixed before the replicate loop and never re-selected
        # inside it: the test stays conditional on θ̂_w (VDG3).
        strategy = context.strategy_class(selection.params)
        warmup = min(window.oos_start, warmup_bars_config)
        oos_universe = universe.slice_by_index(window.oos_start, window.oos_end)
        # Contract-A boundary-carry port (Slice 3b, task 3.33): mirrors
        # `OOSWindowArtifact.has_boundary_carry` exactly (same `warmup`,
        # same `oos_start`, computed identically on the observed side in
        # `walk_forward_layer.py::_execute_panel_layer`). When it holds,
        # each null replicate ALSO carries its own last-training/warm-up
        # decision (real, drawn from `warm_markets` only -- never
        # permuted) into the window's own `oos_start` bar, exactly as the
        # observed side does, preserving DG4 symmetry. `prior_bars` widens
        # from one real bar (Slice 3a's diff-anchor-only fallback) to two
        # (`oos_start - 2, oos_start`) so the carried decision AND its own
        # diff anchor both fit before the permuted replicate begins.
        has_boundary_carry = warmup >= 1 and (window.oos_start - warmup - 1) >= 0
        has_prior_bar = window.oos_start >= 1
        warm_markets = [m.slice_by_index(window.oos_start - warmup, window.oos_start) for m in universe.markets]
        prior_span = 2 if has_boundary_carry else 1
        prior_bars = (
            [m.slice_by_index(window.oos_start - prior_span, window.oos_start) for m in universe.markets]
            if has_prior_bar
            else None
        )
        return _PanelNullWindow(
            period_idx=period_idx,
            strategy=strategy,
            warmup=warmup,
            oos_universe=oos_universe,
            has_boundary_carry=has_boundary_carry,
            has_prior_bar=has_prior_bar,
            warm_markets=warm_markets,
            prior_bars=prior_bars,
        )

    def _run_panel_window_null(
        self, setup: _PanelNullSetup, null_window: _PanelNullWindow, config: WFPermutationLayerConfig
    ) -> _PanelWindowNull:
        """Draw and score every null replicate of one admitted window."""
        n_attempted = config.n_permutations
        window_null_totals = np.full(n_attempted, np.nan, dtype=np.float64)
        window_digests: List[str] = []
        window_failed = 0

        for perm_idx in range(n_attempted):
            batch = setup.engine.generate_portfolio_permutation_batch(
                null_window.oos_universe,
                n_permutations=1,
                scheme=setup.scheme,
                preserve_trend=config.preserve_trend,
                seed=derive_permutation_seed(setup.root_seed, null_window.period_idx, perm_idx),
                independent_per_asset_justification=setup.justification,
            )
            window_digests.append(batch.evidence.shared_index_digest)
            replicate_log = batch.replicates[0]
            # The engine returns log-space replicates. Each is stitched onto
            # the OBSERVED warm-up/prior bars below, so it must be in the
            # observed market's space (as in the single-asset layer and
            # panel Layer 2), or a log-space universe gets a level jump at
            # the junction.
            replicate_markets = [
                perm_m.to_price_space() if perm_m.is_log_space and not observed_m.is_log_space else perm_m
                for perm_m, observed_m in zip(replicate_log.markets, setup.universe.markets)
            ]
            replicate_total = self._score_panel_replicate(setup, null_window, replicate_markets, perm_idx)
            if replicate_total is None:
                window_failed += 1
                continue
            window_null_totals[perm_idx] = replicate_total
        return _PanelWindowNull(null_totals=window_null_totals, digests=window_digests, n_failed=window_failed)

    @staticmethod
    def _score_panel_replicate(
        setup: _PanelNullSetup, null_window: _PanelNullWindow, replicate_markets: List[OHLCData], perm_idx: int
    ) -> Optional[float]:
        """Total log return of one stitched null replicate, or None when it failed."""
        combined_markets = []
        for warm_m, perm_m in zip(null_window.warm_markets, replicate_markets):
            frame = pd.concat([warm_m.data, perm_m.data])
            combined_markets.append(OHLCData(frame, warm_m.symbol, warm_m.timeframe, is_log_space=warm_m.is_log_space))
        combined_universe = MultiMarketOHLC(combined_markets)

        panel_positions_full = null_window.strategy.resolve_universe_positions(
            combined_universe, setup.allow_long, setup.allow_short
        )
        position_start = null_window.warmup - 1 if null_window.has_boundary_carry else null_window.warmup
        null_positions = {s: panel_positions_full[s].iloc[position_start:] for s in setup.symbols}
        if null_window.has_prior_bar:
            scored_markets = [
                OHLCData(
                    pd.concat([prior_m.data, perm_m.data]),
                    prior_m.symbol,
                    prior_m.timeframe,
                    is_log_space=prior_m.is_log_space,
                )
                for prior_m, perm_m in zip(null_window.prior_bars, replicate_markets)
            ]
        else:
            scored_markets = replicate_markets
        try:
            null_result = setup.backtester.run_portfolio_backtest(
                PanelPositions(symbols=setup.symbols, positions_by_symbol=null_positions), scored_markets
            )
        except ValueError as error:
            # Only a domain refusal (ValueError: a replicate with no
            # common dates, a parameter-combination refusal, ...) is a
            # failed replicate. Programming defects (TypeError,
            # KeyError, ...) and `ReplicateAlignmentError` propagate.
            # Block 1 (Judgment Day round 1): COUNTED, not silently
            # swallowed -- the pooled attrition guard reads through
            # `null_totals`' finiteness, but the per-window count is
            # what the print below reports to a reader.
            warnings.warn(f"Panel null replicate {perm_idx} failed at window {null_window.period_idx}: {error}")
            return None
        null_all_bars = PortfolioReturnSeriesProducer.from_panel(
            null_result.per_asset_backtesters, setup.weights, ReturnSeriesKind.ALL_BARS
        )
        # The leading sacrificial bar (index 0, absolute bar
        # `oos_start` under Slice 3a's fallback, or the carried
        # `oos_start - 1` bar under the Slice 3b port) is dropped
        # identically to the observed side (L3's cache) -- symmetric
        # with the extension above either way.
        null_values = null_all_bars.values[1:] if null_window.has_prior_bar else null_all_bars.values
        return float(np.sum(null_values))

    @staticmethod
    def _panel_pooled_verdict(
        observed_total: Optional[float],
        null_totals: NDArray[np.float64],
        config: WFPermutationLayerConfig,
        symbols: List[str],
        universe: MultiMarketOHLC,
        scheme: PermutationScheme,
        justification: Optional[str],
        n_windows: int,
        shared_digests: List[List[str]],
        transition_bar_excluded: bool = True,
        transition_bar_exclusion_reason: str = TRANSITION_BAR_EXCLUSION_REASON,
    ) -> PortfolioPooledVerdict:
        """Place `T_pool_obs` in the pooled panel null and answer once (DG21)."""
        n_attempted = config.n_permutations
        n_valid = int(np.sum(np.isfinite(null_totals)))

        refuse = partial(
            _panel_refusal,
            observed_total=observed_total,
            n_attempted=n_attempted,
            config=config,
            scheme=scheme,
            justification=justification,
            symbols=symbols,
            universe=universe,
            n_windows=n_windows,
            shared_digests=shared_digests,
            transition_bar_excluded=transition_bar_excluded,
            transition_bar_exclusion_reason=transition_bar_exclusion_reason,
        )

        if observed_total is None:
            validation_logger.log_progress("Panel Layer 4: no observed windows to pool -- there is nothing to test")
            return refuse(n_valid, PooledRefusalReason.NO_TESTABLE_WINDOWS)

        # Guard 1 of 2 (Block 1a), on the POOLED panel replicate series the
        # verdict is computed from. Ordering matters and is forced exactly as
        # in the single-asset layer: n_valid == 0 makes the invalid fraction
        # 1.0, so attrition always fires before `np.std([])` could be reached
        # below.
        invalid_fraction = 1.0 - (n_valid / n_attempted) if n_attempted else 1.0
        if invalid_fraction > PANEL_MAX_INVALID_REPLICATE_FRACTION:
            validation_logger.log_progress(
                f"Only {n_valid}/{n_attempted} POOLED panel replicates survived "
                f"({invalid_fraction:.0%} lost, floor is {PANEL_MAX_INVALID_REPLICATE_FRACTION:.0%}) — "
                f"NOT_VALIDATABLE, no p-value reported"
            )
            return refuse(n_valid, PooledRefusalReason.REPLICATE_ATTRITION)

        finite_nulls = null_totals[np.isfinite(null_totals)]
        null_std = float(np.std(finite_nulls))
        if null_std < PANEL_MIN_NULL_STATISTIC_STD:
            validation_logger.log_progress(
                f"The {n_valid} surviving pooled panel replicates have no spread "
                f"(std={null_std:.3e} < {PANEL_MIN_NULL_STATISTIC_STD:.0e}) — the null carries no "
                f"information, NOT_VALIDATABLE, no p-value reported"
            )
            return refuse(n_valid, PooledRefusalReason.DEGENERATE_NULL)

        pooled = resampling_p_value(observed_total, null_totals, Alternative.GREATER, n_attempted=n_attempted)

        # Guard 2 of 2 (Block 1b): `p_min > alpha` means the smallest
        # attainable p-value already sits above the level -- the test could
        # not have rejected whatever the data said, so a reported number would
        # invite a comparison against a threshold it could never have crossed.
        if pooled.p_min > config.alpha:
            validation_logger.log_progress(
                f"p_min={pooled.p_min:.4f} > alpha={config.alpha}: {pooled.n_valid} valid panel "
                f"replicates cannot resolve the level — NOT_VALIDATABLE, no p-value reported"
            )
            return refuse(pooled.n_valid, PooledRefusalReason.INSUFFICIENT_GRANULARITY)

        verdict = PooledVerdict.PASS if pooled.p_value <= config.alpha else PooledVerdict.FAIL
        return PortfolioPooledVerdict(
            observed_statistic=observed_total,
            p_value=float(pooled.p_value),
            p_min=float(pooled.p_min),
            n_valid_replicates=pooled.n_valid,
            n_attempted_replicates=n_attempted,
            alpha=config.alpha,
            verdict=verdict,
            scheme_name=scheme.name,
            independent_per_asset_justification=justification,
            symbols=symbols,
            as_of_date=universe.index[-1],
            n_windows=n_windows,
            shared_index_digests=shared_digests,
            refusal_reason=None,
            transition_bar_excluded=transition_bar_excluded,
            transition_bar_exclusion_reason=transition_bar_exclusion_reason,
        )

    def _execute_layer(
        self, context: LayerExecutionContext, config: Optional[WFPermutationLayerConfig] = None, **layer_params
    ) -> WalkForwardPermutationResults:
        """
        Execute walk-forward permutation test with cached data.

        Args:
            context: Shared execution context
            config: WF permutation configuration
            **layer_params: Additional layer parameters

        Returns:
            WalkForwardPermutationResults with comprehensive permutation analysis
        """
        # Use provided config or create default
        if config is None:
            config = WFPermutationLayerConfig()

        # Override config with any provided layer_params
        for key, value in layer_params.items():
            if hasattr(config, key):
                setattr(config, key, value)

        # Dispatch lock (design §1): panel branch runs ONLY when a universe
        # was declared. Single-asset call path below is untouched.
        if context.universe is not None:
            return self._execute_panel_layer(context, config)

        self._reject_unreproducible_metric(config.metric, "WFPermutationLayerConfig.metric")
        self._reject_lower_is_better(config.metric, "WFPermutationLayerConfig.metric")
        # The criterion the VERDICT is computed on is fixed, so it is checked
        # once here rather than re-derived from configuration that no longer
        # exists. If POOLED_STATISTIC is ever changed, these two raise before
        # any p-value is produced.
        self._reject_unreproducible_metric(POOLED_STATISTIC, "POOLED_STATISTIC")
        self._reject_lower_is_better(POOLED_STATISTIC, "POOLED_STATISTIC")

        validation_logger.log_progress("Running walk-forward permutation test with cached data...")

        # Ensure base walk-forward has been run to populate caches
        memory_cache = context.get_memory_cache()
        if not memory_cache.get("_base_walk_forward_complete", False):
            raise RuntimeError("Layer 4 requires Layer 3 results. Run Layer 3 (walk-forward) first.")

        validation_logger.log_progress("Using cached walk-forward results...")

        # C2/RS4: the observed side is Layer 3's ALL_BARS bar-return cache, not
        # the PER_TRADE cache Layer 4 used to score against.
        artifacts = self.build_window_artifacts(context)
        optimization_cache = memory_cache.get("_optimization_cache", {})
        observed_bar_returns_cache = {a.period - 1: a.observed_bar_returns for a in artifacts}
        oos_results = self._build_oos_results_from_cache(optimization_cache, observed_bar_returns_cache, config)
        original_walk_forward = self._original_walk_forward_view(oos_results)

        outcome = self._run_permutation_windows(context, config, artifacts)
        window_results = outcome.window_results

        # ONE verdict over the concatenated stream (DG3).
        validation_logger.log_progress("Pooling the OOS windows in period order...")
        verdict = self._pooled_verdict(window_results, config, n_unscorable=outcome.n_unscorable)
        pooled_analysis = self._pooled_result(verdict, config, self.pooled_null_statistics(window_results))

        interpretation = PermutationInterpretation(
            recommendation=verdict.verdict.value,
            interpretation=self._verdict_narrative(verdict),
            # There is one hypothesis, so there is no "fraction of windows that
            # rejected" to score robustness with. The score is the strength of
            # the single result: 1 - p when it exists, and NOTHING when the test
            # could not be run. The 0.0 that used to stand in for the absence
            # reached the report as a measured rock-bottom score.
            robustness_score=(1.0 - verdict.p_value) if verdict.p_value is not None else None,
            statistical_confidence=(1.0 - verdict.p_value) if verdict.p_value is not None else None,
        )

        validation_logger.log_progress(f"Walk-forward permutation test complete: {verdict.verdict.value}")
        validation_logger.log_progress(f"{self._verdict_narrative(verdict)}")

        result = WalkForwardPermutationResults(
            original_walk_forward=original_walk_forward,
            permutation_results=outcome.permutation_results,
            # P4b: AggregateAnalysis carried the deleted composite gate and the
            # FDR-corrected p-value list. Layer 4 computes neither, so it
            # publishes neither rather than shipping an empty shell of it.
            aggregate_analysis=None,
            interpretation=interpretation,
            pooled_analysis=pooled_analysis,
            window_results=window_results,
            # RS3/RS5 (registry item 20): Layer 4 scores calendar-time bars now,
            # not per-trade returns, and the report must say so.
            series_kind=ReturnSeriesKind.ALL_BARS,
            series_label="all-bars (calendar time, flat bars included)",
        )

        # Generate Phase 4 detailed report if enabled and output directory available
        if context.enable_phase_reports and context.output_dir:
            self._attach_phase_report(context, result)

        return result

    @staticmethod
    def _original_walk_forward_view(oos_results: list) -> WalkForwardResults:
        """Layer 4's embedded view of Layer 3's windows."""
        # W6: this embedded copy is a Layer 4 VIEW of Layer 3's windows, not
        # Layer 3's own result. Its `oos_performance` values are recomputed
        # under `WFPermutationLayerConfig.metric` — this layer's DISPLAY metric
        # — so they will differ from the numbers Layer 3 reported whenever the
        # two layers are configured with different metrics (the defaults are
        # ROMAD in both, so they usually agree). Comparing them across layers is
        # only meaningful metric-for-metric.
        return WalkForwardResults(
            oos_results=oos_results,
            n_periods=len(oos_results),
            window_type="incremental",  # Default value
            summary_stats=WalkForwardSummaryStats(),
            statistical_tests=WalkForwardStatisticalTests(),
            parameter_stability=[],
            recommendation="",
        )

    def _run_permutation_windows(
        self, context: LayerExecutionContext, config: WFPermutationLayerConfig, artifacts: List[OOSWindowArtifact]
    ) -> _WindowPassOutcome:
        """Process each OOS period for permutation testing using original results."""
        validation_logger.log_progress(f"Running {config.n_permutations} permutations per OOS period...")

        permutation_results = []
        window_results: List[WindowNullResult] = []
        n_unscorable = 0

        root_seed = self._resolve_seed(context)
        oos_data = context.get_oos_data()
        # P5's `_matrix_cache` lesson: replicate scoring must NOT run on the
        # pipeline's own backtester — every other layer and the report still
        # read the single-strategy cache Layer 3 left there.
        backtester = self.private_backtester(context)
        engine = MonteCarloEngine(use_gpu=False)

        for artifact in artifacts:
            validation_logger.log_progress(f"Processing period {artifact.period}...")
            window_result = self._run_window(
                context=context,
                config=config,
                artifact=artifact,
                oos_data=oos_data,
                backtester=backtester,
                engine=engine,
                root_seed=root_seed,
            )
            if window_result is None:
                # The ONLY remaining drop: the window carries no scorable bar.
                # Counted rather than skipped in silence — an invisible drop is
                # evidence leaving the run without appearing in the accounting.
                n_unscorable += 1
                validation_logger.log_progress(
                    f"Period {artifact.period}: no scorable bars, kept OUT of the pooled stream"
                )
                continue

            window_results.append(window_result)
            permutation_results.append(self._period_report(window_result))
        return _WindowPassOutcome(
            permutation_results=permutation_results, window_results=window_results, n_unscorable=n_unscorable
        )

    def _attach_phase_report(self, context: LayerExecutionContext, result: WalkForwardPermutationResults) -> None:
        """Best-effort Phase 4 report: a failure is logged, never raised."""
        try:
            report_path = self._generate_phase_report(context, result)
            if report_path:
                result.detailed_report_path = str(report_path)
        except Exception as e:
            validation_logger.log_progress(f"Phase 4 report generation failed: {e}")
            traceback.print_exc()

    # ------------------------------------------------------------------
    # Window artifacts (4a.5) and the shared scoring path (4a.1/4a.7/4a.8)
    # ------------------------------------------------------------------

    @staticmethod
    def _reject_lower_is_better(metric: MetricType, field_name: str) -> None:
        """Refuse a metric whose good direction is DOWN.

        The window and pooled nulls are both scored with `Alternative.GREATER`.
        Handed a lower-is-better metric, that comparison does not weaken — it
        REVERSES, so the worst window in the family collects the smallest
        p-value. There is no honest number to report here, only a raise.
        """
        if metric in LOWER_IS_BETTER_METRICS:
            raise ValueError(
                f"{field_name}={metric.name} is a lower-is-better metric, but the Layer 4 "
                f"permutation test counts null >= observed (upper tail). Using it would "
                f"INVERT the test: the deepest-drawdown window would look the most "
                f"significant. Choose an upper-tail metric "
                f"({', '.join(_allowed_metric_names())}) "
                f"or add an explicit lower-tail path before testing {metric.name}."
            )

    @staticmethod
    def _reject_unreproducible_metric(metric: MetricType, field_name: str) -> None:
        """Refuse a metric whose value is not reproducible from the layer's seed.

        A permutation test's whole claim is that the observed statistic and its
        null draws were scored the same way. A criterion that re-enters an
        unseeded Monte Carlo breaks that at the root: rerunning the layer with
        the identical seed produces a different p-value.

        Both criteria are checked: the configured DISPLAY metric and the fixed
        `POOLED_STATISTIC` the verdict is computed on. The old
        `aggregation_method` / `pooled_statistic` configuration this docstring
        used to describe was deleted with the composite gate (P4b) — there is
        one pooled statistic now and it is not selectable.
        """
        if metric in UNREPRODUCIBLE_METRICS:
            raise ValueError(
                f"{field_name}={metric.name} ({metric.value}) is not an allowed Layer 4 metric: "
                f"{UNREPRODUCIBLE_METRICS[metric]}. Use one of {_allowed_metric_names()}."
            )

    # ------------------------------------------------------------------
    # The pooled verdict (4b.6/4b.7): one statistic, one p-value, one answer
    # ------------------------------------------------------------------

    @staticmethod
    def pooled_null_statistics(window_results: List[WindowNullResult]) -> NDArray[np.float64]:
        """`T_pool*_b` for every attempted replicate.

        The windows are laid END TO END in period order and their total log
        returns summed — which IS the total return of the concatenated stream,
        exactly, because log returns are additive. Windows the pre-flight ladder
        refused contribute nothing: no legal null exists for them, so they are
        not in the stream at all.

        A replicate is valid only when EVERY pooled window contributed a finite
        total at that index. The pooled statistic is a sum across windows, so
        one window failing at index `b` makes replicate `b` unusable rather than
        partially usable, and `np.sum` propagates the NaN that says so.
        """
        pooled = [w for w in window_results if w.refusal_reason is None]
        if not pooled:
            return np.empty(0, dtype=np.float64)
        matrix = np.vstack([np.asarray(w.null_total_returns, dtype=np.float64) for w in pooled])
        return np.sum(matrix, axis=0)

    def _pooled_verdict(
        self, window_results: List[WindowNullResult], config: WFPermutationLayerConfig, n_unscorable: int = 0
    ) -> PooledOOSVerdict:
        """Place `T_pool_obs` in the pooled null and answer once (`DG3`).

        `n_unscorable` counts the windows that never became a record at all
        because they carried no scorable bar; they belong in the verdict's
        accounting even though they have no `WindowNullResult` to be found in.
        """
        pooled_windows = [w for w in window_results if w.refusal_reason is None]
        n_refused = len(window_results) - len(pooled_windows)
        n_attempted = config.n_permutations
        alpha = config.alpha

        observed_bars = (
            np.concatenate([w.artifact.observed_bar_returns for w in pooled_windows])
            if pooled_windows
            else np.empty(0, dtype=np.float64)
        )
        # No pooled window means no stream, and `np.sum([])` is 0.0 — a number
        # that reads as a measured flat result. There is nothing to report here.
        observed_statistic = float(np.sum(observed_bars)) if pooled_windows else None
        null_statistics = self.pooled_null_statistics(window_results)
        n_valid = int(np.sum(np.isfinite(null_statistics))) if null_statistics.size else 0

        # Only the FINITE draws are counted, and `b` is the count they came
        # from. A failed replicate produced no achievable value at all, and
        # `measure_granularity` counts distinct entries with `set(...)`: every
        # non-finite entry is a SEPARATE member (`nan != nan`, and each is its
        # own object), so passing the NaN-preserving array adds one phantom
        # "achievable value" per failure — inflating the measured resolution of
        # the null exactly when the evidence is thinnest.
        finite_nulls = null_statistics[np.isfinite(null_statistics)]
        granularity = measure_granularity(
            finite_nulls,
            window_bars=int(len(observed_bars)),
            b=int(finite_nulls.size),
            alpha=alpha,
            generator_id="layer4_pooled_oos",
            seed=0,
        )

        refuse = partial(
            self._refusal_verdict,
            observed_statistic=observed_statistic,
            observed_bars=observed_bars,
            n_attempted=n_attempted,
            config=config,
            granularity=granularity,
            pooled_windows=pooled_windows,
            n_refused=n_refused,
            n_unscorable=n_unscorable,
        )

        if not pooled_windows:
            if not window_results:
                validation_logger.log_progress(
                    "Layer 3 produced no validatable OOS window — there is nothing to pool and nothing was refused"
                )
                return refuse(PooledRefusalReason.NO_TESTABLE_WINDOWS, 0)
            validation_logger.log_progress(
                f"All {len(window_results)} windows were refused by the autocorrelation "
                f"pre-flight ladder (DG8) — there is no legal pooled stream to test"
            )
            return refuse(PooledRefusalReason.ALL_WINDOWS_REFUSED, 0)

        # Guard 1 of 2, on the POOLED replicate series the verdict is computed
        # from. Ordering matters and is forced: n_valid == 0 makes the invalid
        # fraction 1.0, so attrition always fires before `np.std([])` could be
        # reached below.
        invalid_fraction = 1.0 - (n_valid / n_attempted) if n_attempted else 1.0
        if invalid_fraction > MAX_INVALID_REPLICATE_FRACTION:
            validation_logger.log_progress(
                f"Only {n_valid}/{n_attempted} POOLED replicates survived "
                f"({invalid_fraction:.0%} lost, floor is {MAX_INVALID_REPLICATE_FRACTION:.0%}) — "
                f"NOT_VALIDATABLE, no p-value reported"
            )
            return refuse(PooledRefusalReason.REPLICATE_ATTRITION, n_valid)

        # Guard 2 of 2: replicates can all survive, all be finite, and still
        # carry no information — every one of them landing on the same value.
        null_std = float(np.std(null_statistics[np.isfinite(null_statistics)]))
        if null_std < MIN_NULL_STATISTIC_STD:
            validation_logger.log_progress(
                f"The {n_valid} surviving pooled replicates have no spread "
                f"(std={null_std:.3e} < {MIN_NULL_STATISTIC_STD:.0e}) — the null carries no "
                f"information, NOT_VALIDATABLE, no p-value reported"
            )
            return refuse(PooledRefusalReason.DEGENERATE_NULL, n_valid)

        pooled = resampling_p_value(observed_statistic, null_statistics, Alternative.GREATER, n_attempted=n_attempted)

        # Granularity degradation (4b.5). `p_min > alpha` means the smallest
        # attainable p-value already sits above the level: the test could not
        # have rejected whatever the data said, so reporting a number invites a
        # comparison against a threshold it could never have crossed.
        if pooled.p_min > alpha:
            validation_logger.log_progress(
                f"p_min={pooled.p_min:.4f} > alpha={alpha}: {pooled.n_valid} valid replicates "
                f"cannot resolve the level — NOT_VALIDATABLE, no p-value reported"
            )
            return refuse(PooledRefusalReason.INSUFFICIENT_GRANULARITY, pooled.n_valid)

        return self._build_verdict(
            observed_statistic=observed_statistic,
            observed_bars=observed_bars,
            p_value=float(pooled.p_value),
            p_min=float(pooled.p_min),
            n_valid=pooled.n_valid,
            n_attempted=n_attempted,
            config=config,
            granularity=granularity,
            pooled_windows=pooled_windows,
            n_refused=n_refused,
            n_unscorable=n_unscorable,
            # `p <= alpha`, not `<`: see `PooledOOSVerdict.is_significant`.
            verdict=PooledVerdict.PASS if pooled.p_value <= alpha else PooledVerdict.FAIL,
            refusal_reason=None,
        )

    def _refusal_verdict(
        self,
        reason: PooledRefusalReason,
        n_valid_count: int,
        *,
        observed_statistic: Optional[float],
        observed_bars: NDArray[np.float64],
        n_attempted: int,
        config: WFPermutationLayerConfig,
        granularity: GranularityResult,
        pooled_windows: List[WindowNullResult],
        n_refused: int,
        n_unscorable: int,
    ) -> PooledOOSVerdict:
        """The NOT_VALIDATABLE pooled verdict for `reason` (no p-value is reported)."""
        return self._build_verdict(
            observed_statistic=observed_statistic,
            observed_bars=observed_bars,
            p_value=None,
            p_min=1.0 / (n_valid_count + 1),
            n_valid=n_valid_count,
            n_attempted=n_attempted,
            config=config,
            granularity=granularity,
            pooled_windows=pooled_windows,
            n_refused=n_refused,
            n_unscorable=n_unscorable,
            verdict=PooledVerdict.NOT_VALIDATABLE,
            refusal_reason=reason,
        )

    @staticmethod
    def _build_verdict(
        observed_statistic: Optional[float],
        observed_bars: NDArray[np.float64],
        p_value: Optional[float],
        p_min: float,
        n_valid: int,
        n_attempted: int,
        config: WFPermutationLayerConfig,
        granularity,
        pooled_windows: List[WindowNullResult],
        n_refused: int,
        n_unscorable: int,
        verdict: PooledVerdict,
        refusal_reason: Optional[PooledRefusalReason],
    ) -> PooledOOSVerdict:
        """Assemble the frozen verdict, including its descriptive companions."""
        descriptive_sharpe = (
            float(calculate_performance_metrics(observed_bars, MetricType.SHARPE_RATIO, "log", use_permutations=False))
            if observed_bars.size
            else float("nan")
        )
        return PooledOOSVerdict(
            observed_statistic=observed_statistic,
            p_value=p_value,
            p_min=p_min,
            n_valid_replicates=n_valid,
            n_attempted_replicates=n_attempted,
            alpha=config.alpha,
            verdict=verdict,
            series_kind=ReturnSeriesKind.ALL_BARS,
            granularity=granularity,
            autocorr_decisions=tuple(w.autocorr_decision for w in pooled_windows),
            composite_null_declaration=COMPOSITE_NULL_DECLARATION,
            null_scope=NARROW_NULL_SCOPE,
            statistic_name=POOLED_STATISTIC.value,
            n_windows_pooled=len(pooled_windows),
            n_windows_refused=n_refused,
            pooled_bars=int(observed_bars.size),
            descriptive_sharpe=descriptive_sharpe,
            descriptive_profit_factor=pooled_descriptive_profit_factor(observed_bars),
            refusal_reason=refusal_reason,
            n_windows_unscorable=n_unscorable,
        )

    @staticmethod
    def _pooled_result(
        verdict: PooledOOSVerdict,
        config: WFPermutationLayerConfig,
        null_statistics: NDArray[np.float64],
    ) -> PooledOOSPermutationResult:
        """The report-facing pooled record carrying the verdict.

        Produced for every run, refused ones included. This object is how the
        verdict reaches the orchestrator and the report; returning `None` for
        ALL_WINDOWS_REFUSED made a verdict that HAD been computed unrecoverable,
        and left the Phase 4 template with no verdict to render at all. The
        refusal is expressed in the FIELDS — no observed statistic, no p-value —
        rather than by deleting the record that states it.
        """
        return PooledOOSPermutationResult(
            observed_statistic=verdict.observed_statistic,
            # `None`, not 1.0. This is pickled into the persistent cache, and a
            # placeholder p-value there outlives the run that invented it.
            pooled_p_value=verdict.p_value,
            n_permutations=config.n_permutations,
            pooled_statistic_name=verdict.statistic_name,
            n_windows=verdict.n_windows_pooled,
            is_significant=verdict.is_significant,
            # The pooled null itself, so the report can show the reader the
            # distribution the observed statistic was placed in rather than
            # only the number that came out of it. Failed replicates travel as
            # the non-finite entries they are.
            null_statistics=[float(x) for x in null_statistics],
            n_valid_permutations=verdict.n_valid_replicates,
            n_attempted_permutations=verdict.n_attempted_replicates,
            p_min=verdict.p_min,
            series_kind=verdict.series_kind,
            autocorr_decisions=list(verdict.autocorr_decisions),
            verdict=verdict,
        )

    @staticmethod
    def _verdict_narrative(verdict: PooledOOSVerdict) -> str:
        """One sentence a reader can act on, naming what was and was not tested."""
        scope = (
            f"{verdict.n_windows_pooled} pooled window(s), {verdict.pooled_bars} bars"
            + (f", {verdict.n_windows_refused} refused by the pre-flight ladder" if verdict.n_windows_refused else "")
            # Every window that left the run is named here. A drop nobody can
            # see is a smaller body of evidence than the reader believes.
            + (f", {verdict.n_windows_unscorable} unscorable" if verdict.n_windows_unscorable else "")
        )
        if verdict.verdict is PooledVerdict.NOT_VALIDATABLE:
            return f"Pooled OOS verdict NOT_VALIDATABLE ({verdict.refusal_reason.value}): no p-value reported ({scope})"
        direction = "is" if verdict.verdict is PooledVerdict.PASS else "is not"
        return (
            f"Pooled OOS {verdict.statistic_name} {direction} significant: "
            f"p_pool={verdict.p_value:.4f} (p_min={verdict.p_min:.4f}, "
            f"{verdict.n_valid_replicates}/{verdict.n_attempted_replicates} valid replicates, {scope})"
        )

    @staticmethod
    def _resolve_walk_forward_config(context: LayerExecutionContext) -> WalkForwardLayerConfig:
        """The Layer 3 configuration whose warm-up and direction flags produced
        the cached windows.

        `_optimization_cache` carries neither `warmup_bars` nor the direction
        flags, and `walk_forward_layer.py` is outside this phase's manifest, so
        it cannot be made to. `LayerExecutionContext.walk_forward_config` is
        the carrier: the orchestrator publishes the instance it runs Layer 3
        with, and that instance is authoritative here. It is still `None` when
        Layer 3 was driven directly rather than through the orchestrator, and
        the orchestrator's own default is then reconstructed — which is exactly
        what a default pipeline run used. `_run_window` verifies the choice by
        replaying the observed window and comparing it against Layer 3's cache,
        so a wrong warm-up fails loudly instead of quietly desynchronising the
        null from the observation.
        """
        carried = context.walk_forward_config
        if carried is None:
            return WalkForwardLayerConfig()
        if not isinstance(carried, WalkForwardLayerConfig):
            raise TypeError(
                f"context.walk_forward_config must be a WalkForwardLayerConfig, got {type(carried).__name__}"
            )
        return carried

    @staticmethod
    def _resolve_seed(context: LayerExecutionContext) -> int:
        """The root seed every permutation is derived from, always a real number.

        When the context carries no `random_state`, one is drawn ONCE from OS
        entropy so the derivation stays reproducible WITHIN the run (P5's
        lesson: a `None` root made two windows silently share a stream).
        """
        if context.random_state is not None:
            return int(context.random_state)
        return int(np.random.SeedSequence().entropy) % (2**32)

    @staticmethod
    def private_backtester(context: LayerExecutionContext) -> Backtester:
        """A PRIVATE backtester carrying the pipeline's exact cost configuration.

        Replicates must be charged the same costs as the observed run, so the
        cost fields are cloned from the pipeline's own OOS backtester. It must
        NOT be that object: every replicate replaces the instance's matrix
        cache, and the report plus Layer 5 still read the single-strategy cache
        Layer 3 left there.
        """
        source = context.backtester_oos if context.backtester_oos is not None else context.backtester_insample
        if source is None:
            raise ValueError(
                "WFPermutationLayer needs a Backtester on the execution context "
                "(backtester_oos or backtester_insample); both are None"
            )
        return Backtester(
            initial_capital=source.initial_capital,
            estimated_trade_size_pct=source.estimated_trade_size_pct,
            slippage=source.slippage,
            commission=source.commission,
            commission_type=source.commission_type,
            fixed_cost_per_trade=source.fixed_cost_per_trade,
            dynamic_stepping=source.dynamic_stepping,
        )

    def build_window_artifacts(self, context: LayerExecutionContext) -> List[OOSWindowArtifact]:
        """Turn Layer 3's caches into typed `OOSWindowArtifact`s (4a.5)."""
        memory_cache = context.get_memory_cache()
        optimization_cache = memory_cache.get("_optimization_cache", {})
        bar_returns_cache = memory_cache.get("_oos_bar_returns_cache")
        if not bar_returns_cache:
            raise RuntimeError(
                "Layer 4 scores ALL_BARS and needs Layer 3's `_oos_bar_returns_cache` "
                "(C2/D2: Backtester.net_bar_returns output). Run Layer 3 with "
                "WalkForwardLayerConfig.cache_oos_bar_returns=True."
            )
        wf_config = self._resolve_walk_forward_config(context)
        # Layer 3 signals "this window is not validatable" (below
        # `min_trades_per_oos_period`, or no trades at all) by caching an EMPTY
        # trade-return list for it — its own comment calls that the marker
        # downstream layers skip on. Layer 4 scores ALL_BARS now, and the
        # bar-return cache is written for those windows too, so the marker has
        # to be read explicitly or Layer 3's filter would stop reaching here.
        trade_returns_cache = memory_cache.get("_oos_trade_returns_cache", {})

        artifacts: List[OOSWindowArtifact] = []
        for period_idx in sorted(optimization_cache.keys()):
            if len(trade_returns_cache.get(period_idx, [])) == 0:
                continue
            cached = optimization_cache[period_idx]
            best_params = cached["best_params"]
            strategy = context.strategy_class(best_params)
            oos_start = cached["oos_start"]
            artifacts.append(
                OOSWindowArtifact(
                    period=period_idx + 1,
                    train_start=cached["train_start"],
                    train_end=cached["train_end"],
                    oos_start=oos_start,
                    oos_end=cached["oos_end"],
                    # Same clamp Layer 3 applies: a window near the series origin
                    # cannot be given more context than exists before it.
                    warmup_bars=min(oos_start, wf_config.warmup_bars),
                    best_params=best_params,
                    allow_long=(wf_config.allow_long if wf_config.allow_long is not None else strategy.ALLOW_LONG),
                    allow_short=(wf_config.allow_short if wf_config.allow_short is not None else strategy.ALLOW_SHORT),
                    observed_bar_returns=np.asarray(bar_returns_cache.get(period_idx, []), dtype=np.float64),
                )
            )
        return artifacts

    @staticmethod
    def observed_frame(oos_data: OHLCData, artifact: OOSWindowArtifact) -> OHLCData:
        """The real, unpermuted bars the observed run was scored over."""
        lead = 1 if artifact.has_boundary_carry else 0
        return oos_data.slice_by_index(artifact.oos_start - artifact.warmup_bars - lead, artifact.oos_end)

    @staticmethod
    def replicate_frame(
        oos_data: OHLCData,
        artifact: OOSWindowArtifact,
        engine: MonteCarloEngine,
        period_idx: int,
        perm_idx: int,
        random_state: int,
        preserve_trend: bool = False,
        autocorr_decision: Optional[AutocorrLadderDecision] = None,
    ) -> OHLCData:
        """One null replicate's bars: REAL warm-up ++ permuted window.

        The permutation source starts at the BASIS bar — the last training bar
        `oos_start - 1` whenever the window has one (`DG5`). `OHLCData`'s
        permutation keeps bar 0 of its input fixed and permutes the movements
        after it, so putting the basis there makes the change INTO `oos_start`
        the first permuted change, exactly as registry item 19 requires. Bars
        before the basis are spliced back in verbatim: they are indicator
        context, never evidence (`DG4`).
        """
        carry = artifact.has_boundary_carry
        basis = artifact.oos_start - 1 if carry else artifact.oos_start
        prefix_start = artifact.oos_start - artifact.warmup_bars - (1 if carry else 0)

        permuted = engine.generate_permutation_batch(
            ohlc_data=oos_data.slice_by_index(basis, artifact.oos_end),
            n_permutations=1,
            preserve_trend=preserve_trend,
            seed=derive_permutation_seed(random_state, period_idx, perm_idx),
            autocorr_decision=autocorr_decision,
        )
        if not permuted:
            raise RuntimeError(f"Permutation generation returned nothing for period {artifact.period}")
        # The engine always emits log space; bring it back to the space the
        # strategy is fed everywhere else in the pipeline.
        window = permuted[0] if oos_data.is_log_space else permuted[0].to_price_space()

        prefix = oos_data.slice_by_index(prefix_start, basis).data
        frame = pd.concat([prefix, window.data]) if len(prefix) else window.data
        return OHLCData(frame, oos_data.symbol, oos_data.timeframe, is_log_space=oos_data.is_log_space)

    @staticmethod
    def score_frame(
        strategy_class: type,
        artifact: OOSWindowArtifact,
        window: OHLCData,
        backtester: Backtester,
    ) -> NDArray[np.float64]:
        """Score one window (observed or null) and return its ALL_BARS returns.

        Mirrors Layer 3's own OOS scoring bar for bar: positions are resolved
        over the warm-up plus window range, the scored slice is extended back by
        the one decided-position bar Contract A executes at `oos_start` (P1's
        boundary carry), and the bar returns come from the D2 accessor — never
        from a second copy of `position * log_return - cost` (C2).
        """
        lead = 1 if artifact.has_boundary_carry else 0
        strategy = strategy_class(artifact.best_params)
        positions = strategy.resolve_positions(window.data.iloc[lead:], artifact.allow_long, artifact.allow_short)
        scored_positions = positions.iloc[artifact.warmup_bars - lead :]

        n_returns = artifact.oos_size + 1 if lead else artifact.oos_size - 1
        if n_returns <= 0:
            # `iloc[-0:]` is the WHOLE series, not an empty one, so a one-bar
            # window with no boundary carry would silently score its warm-up
            # prefix as if it were the window. There is no scorable bar here:
            # without a carry, bar `oos_start` has no decided position, which
            # leaves nothing at all in a one-bar window.
            raise ReplicateAlignmentError(
                f"Period {artifact.period}: oos_size={artifact.oos_size} with no boundary carry leaves "
                f"{n_returns} scorable bars — the window is too short to score on either side"
            )
        scored_returns = window.compute_log_returns().iloc[-n_returns:]
        if len(scored_positions) != artifact.oos_size + lead:
            raise ReplicateAlignmentError(
                f"Period {artifact.period}: scored {len(scored_positions)} positions, "
                f"expected {artifact.oos_size + lead} — window slicing is out of alignment"
            )

        backtester.run_backtest(scored_positions, scored_returns, signals_are_events=False)
        # Drop the leading (always-flat, unscored) boundary bar so the series
        # covers exactly [oos_start, oos_end) with bar oos_start's return kept.
        return backtester.net_bar_returns(0)[lead:]

    def _run_window(
        self,
        context: LayerExecutionContext,
        config: WFPermutationLayerConfig,
        artifact: OOSWindowArtifact,
        oos_data: OHLCData,
        backtester: Backtester,
        engine: MonteCarloEngine,
        root_seed: int,
    ) -> Optional[WindowNullResult]:
        """Build one window's null replicates. NO p-value, NO verdict (P4b).

        The window's contribution to the decision is `null_total_returns`: one
        total log return per replicate, which the pooled statistic sums across
        windows. Everything else on the record is descriptive.

        Returns None ONLY when the window carries no scorable bar (Layer 3
        already marked it not validatable). An undefined DISPLAY statistic does
        not remove a window: see `observed_statistic` below.
        """
        self._reject_unreproducible_metric(config.metric, "WFPermutationLayerConfig.metric")
        self._reject_lower_is_better(config.metric, "WFPermutationLayerConfig.metric")
        n_attempted = config.n_permutations
        if artifact.observed_bar_returns.size == 0:
            return None
        observed_statistic = self._observed_display_statistic(artifact, config)

        # Replay the OBSERVED window through the very path the replicates take.
        # This is the symmetry guarantee (DG4): if the two disagree, the null is
        # being compared against a differently-scored observation.
        replayed = self.score_frame(
            context.strategy_class, artifact, self.observed_frame(oos_data, artifact), backtester
        )
        self._verify_observed_symmetry(artifact, replayed)

        # RS6/DG8: the pre-flight ladder is defined on IN_MARKET_BARS, and the
        # observed run is the series whose serial structure decides whether a
        # plain permutation is legal at all.
        decision = AutocorrelationGate.evaluate(
            ReturnSeriesProducer.from_backtest(backtester, 0, ReturnSeriesKind.IN_MARKET_BARS),
            significance_level=config.alpha,
        )

        if decision.tier is AutocorrTier.NOT_VALIDATABLE:
            validation_logger.log_progress(
                f"Period {artifact.period}: autocorrelation pre-flight refused the window "
                f"(NOT_VALIDATABLE) — no permutation run, the window is kept OUT of the pooled stream"
            )
            return WindowNullResult(
                artifact=artifact,
                observed_statistic=observed_statistic,
                null_statistics=np.full(n_attempted, np.nan, dtype=np.float64),
                # Always populated: this IS the window's contribution to `T_pool*`, and
                # the pooled statistic is TOTAL_RETURN by construction (P4b). It is no
                # longer conditional on `config.metric` differing from it.
                null_total_returns=np.full(n_attempted, np.nan, dtype=np.float64),
                autocorr_decision=decision,
                series_kind=ReturnSeriesKind.ALL_BARS,
                failed_replicates=0,
                degenerate_replicates=0,
                refusal_reason=WindowRefusalReason.AUTOCORRELATION_PREFLIGHT,
            )

        null = self._run_window_replicates(context, config, artifact, oos_data, backtester, engine, root_seed, decision)

        # NO window-level attrition or degeneracy guard, and no p-value: both
        # guards moved onto the POOLED replicate series, which is the series the
        # verdict is computed from (P4b). A window that lost most of its
        # replicates propagates those losses into the pooled sum, where the
        # floor sees them; a window-level floor applied to `config.metric`
        # statistics would be measuring a series no verdict depends on.
        n_valid = int(np.sum(np.isfinite(null.null_total_returns)))
        validation_logger.log_progress(
            f"Period {artifact.period}: {n_valid}/{n_attempted} replicates contributed to the "
            f"pooled stream (ladder={decision.tier.value}, {null.failed} failed, {null.degenerate} degenerate "
            f"under the display metric)"
        )
        return WindowNullResult(
            artifact=artifact,
            observed_statistic=observed_statistic,
            null_statistics=null.null_statistics,
            null_total_returns=null.null_total_returns,
            autocorr_decision=decision,
            series_kind=ReturnSeriesKind.ALL_BARS,
            failed_replicates=null.failed,
            degenerate_replicates=null.degenerate,
        )

    @staticmethod
    def _observed_display_statistic(artifact: OOSWindowArtifact, config: WFPermutationLayerConfig) -> Optional[float]:
        """The window's DISPLAY statistic, or None (logged) when it is undefined."""
        # `use_permutations=False` on EVERY metric evaluation in this layer.
        # The permutation-based branch routes the drawdown of ROMAD and
        # MAX_DRAWDOWN through `vince_drawdown_risk`, which draws from the
        # UNSEEDED global RNG: the criterion of a seeded permutation test would
        # then be a random variable of its own, and the observed statistic and
        # its null draws would each be scored against a different sample.
        display_statistic = float(
            calculate_performance_metrics(artifact.observed_bar_returns, config.metric, "log", use_permutations=False)
        )
        # An undefined DISPLAY statistic is a missing description, not a missing
        # window. The pooled verdict is computed from this window's BARS, so
        # dropping it here would take a real (possibly winning) window out of
        # the evidence because a ratio the test never uses came out undefined —
        # and the drop would be invisible to `n_windows_refused`. The replicate
        # loop below already keeps such a replicate for exactly this reason.
        observed_statistic = display_statistic if np.isfinite(display_statistic) else None
        if observed_statistic is None:
            validation_logger.log_progress(
                f"Period {artifact.period}: {config.metric.name} is undefined on the observed window — "
                f"the window STAYS in the pooled stream, its display statistic is reported as absent"
            )
        return observed_statistic

    def _run_window_replicates(
        self,
        context: LayerExecutionContext,
        config: WFPermutationLayerConfig,
        artifact: OOSWindowArtifact,
        oos_data: OHLCData,
        backtester: Backtester,
        engine: MonteCarloEngine,
        root_seed: int,
        decision: AutocorrLadderDecision,
    ) -> _WindowReplicateNull:
        """Draw and score every null replicate of one window."""
        period_idx = artifact.period - 1
        n_attempted = config.n_permutations
        null_statistics = np.full(n_attempted, np.nan, dtype=np.float64)
        null_total_returns = np.full(n_attempted, np.nan, dtype=np.float64)

        failed = 0
        degenerate = 0
        for perm_idx in range(n_attempted):
            try:
                replicate = self.replicate_frame(
                    oos_data,
                    artifact,
                    engine,
                    period_idx=period_idx,
                    perm_idx=perm_idx,
                    random_state=root_seed,
                    preserve_trend=config.preserve_trend,
                    autocorr_decision=decision,
                )
                bar_returns = self.score_frame(context.strategy_class, artifact, replicate, backtester)
            except ReplicateAlignmentError:
                # A broken window shape is a bug in THIS layer, not a replicate
                # the data refused. Counting it as one more failure would turn
                # a systematic defect into a silently thinner null.
                raise
            except Exception as error:
                failed += 1
                if perm_idx < 5:  # Only warn for the first few failures
                    warnings.warn(f"Permutation {perm_idx} failed for period {artifact.period}: {error}")
                continue

            # The window's CONTRIBUTION to the pooled statistic. A total log
            # return is finite whenever the replicate scored at all, so it is
            # written unconditionally — a display metric that came out
            # undefined (ROMAD on a null that never drew down) does not
            # invalidate the bars themselves.
            null_total_returns[perm_idx] = float(np.sum(bar_returns))
            statistic = float(calculate_performance_metrics(bar_returns, config.metric, "log", use_permutations=False))
            if np.isfinite(statistic):
                null_statistics[perm_idx] = statistic
            else:
                degenerate += 1
        return _WindowReplicateNull(
            null_statistics=null_statistics,
            null_total_returns=null_total_returns,
            failed=failed,
            degenerate=degenerate,
        )

    @staticmethod
    def _verify_observed_symmetry(artifact: OOSWindowArtifact, replayed: NDArray[np.float64]) -> None:
        """Fail loudly when the replicate scoring path does not reproduce Layer 3."""
        cached = artifact.observed_bar_returns
        if replayed.shape == cached.shape and np.allclose(replayed, cached, rtol=0.0, atol=1e-10):
            return
        detail = (
            f"max abs diff {float(np.max(np.abs(replayed - cached))):.3e}"
            if replayed.shape == cached.shape
            else f"length {replayed.shape} vs cached {cached.shape}"
        )
        raise RuntimeError(
            f"Period {artifact.period}: replaying the OBSERVED window through Layer 4's "
            f"replicate scoring path did not reproduce Layer 3's cached ALL_BARS series "
            f"({detail}). The null would then be compared against a differently-scored "
            f"observation, which is exactly the asymmetry DG4 forbids. The usual cause is "
            f"a warm-up mismatch: Layer 4 resolved warmup_bars={artifact.warmup_bars}; attach "
            f"the WalkForwardLayerConfig Layer 3 actually ran with to the execution context "
            f"as `walk_forward_config`."
        )

    @staticmethod
    def _period_report(window: WindowNullResult) -> dict:
        """The report-facing per-window DESCRIPTIVE record.

        No `p_value`, no `is_significant`, no `corrected_p_value`: those keys
        were the per-window gate, and P4b removed the gate rather than blanking
        the fields. What remains describes the window — its observed value under
        the display metric, what its replicates did, how much of the pooled
        stream it contributed, and whether the pre-flight ladder let it in.
        """
        valid = window.null_statistics[np.isfinite(window.null_statistics)]
        # `None` whenever the standardised distance is not computable: the
        # display metric was undefined on the observed window, or the null has
        # no surviving replicate to stand it against (every refused window: its
        # replicates are all NaN), or those replicates carry no spread. The 0.0
        # that used to fill those cases rendered as a measured null effect.
        effect_size = None
        if window.observed_statistic is not None and valid.size and float(np.std(valid)) > 0:
            effect_size = float((window.observed_statistic - float(np.mean(valid))) / float(np.std(valid)))

        return {
            "period": window.artifact.period,
            "original_oos_performance": window.observed_statistic,
            "permuted_performances": list(window.null_statistics),
            "permuted_mean": float(np.mean(valid)) if valid.size else float("nan"),
            "permuted_std": float(np.std(valid)) if valid.size else float("nan"),
            "effect_size": effect_size,
            "refusal_reason": window.refusal_reason,
            "n_permutations": len(window.null_statistics),
            "n_valid_permutations": int(np.sum(np.isfinite(window.null_total_returns))),
            "failed_permutations": window.failed_replicates,
            "degenerate_permutations": window.degenerate_replicates,
            "oos_size": window.artifact.oos_size,
            "observed_total_return": window.observed_total_return,
            "permuted_total_returns": list(window.null_total_returns),
            "series_kind": window.series_kind,
            "autocorr_decision": window.autocorr_decision,
            "autocorr_tier": window.autocorr_decision.tier.value,
            "composite_null_declaration": COMPOSITE_NULL_DECLARATION,
            "window_result": window,
        }

    def _build_oos_results_from_cache(
        self,
        optimization_cache: dict,
        oos_returns_cache: dict,
        config: WFPermutationLayerConfig,
    ) -> list:
        """Rebuild per-period OOS results from Layer 3's in-memory cache.

        `oos_returns_cache` maps `period_idx` to the window's observed return
        series. Layer 4 feeds it the ALL_BARS bar-return cache (C2/registry item
        20); an empty entry still means "not validatable" and yields NaN.

        W6: `oos_performance` is recomputed under `WFPermutationLayerConfig`'s
        metric, NOT under the metric Layer 3 reported with. These rows are the
        comparison basis for THIS layer's p-values, so they must be on this
        layer's scale; read them alongside Layer 3's own result metric-for-
        metric rather than as the same number.

        Returns real ``OOSPeriodResult`` instances (NOT an anonymous ``type()``
        class). The list is embedded in ``WalkForwardResults`` which the persistent
        cache pickles; pickle serializes by class reference, so every element must
        be an importable, module-level type or the cache write/read crashes.
        """
        oos_results = []
        for period_idx in sorted(optimization_cache.keys()):
            cached_opt = optimization_cache[period_idx]

            cached_oos_returns = oos_returns_cache.get(period_idx, [])
            if len(cached_oos_returns) > 0:
                oos_performance = calculate_performance_metrics(
                    np.array(cached_oos_returns), config.metric, "log", use_permutations=False
                )
            else:
                oos_performance = np.nan

            oos_results.append(
                OOSPeriodResult(
                    period=period_idx + 1,
                    train_start=cached_opt["train_start"],
                    train_end=cached_opt["train_end"],
                    oos_start=cached_opt["oos_start"],
                    oos_end=cached_opt["oos_end"],
                    train_size=cached_opt["train_end"] - cached_opt["train_start"],
                    oos_size=cached_opt["oos_end"] - cached_opt["oos_start"],
                    best_params=cached_opt["best_params"],
                    oos_performance=oos_performance,
                    train_performance=cached_opt["best_metric_value"],
                )
            )

        return oos_results

    def _generate_phase_report(
        self, context: "LayerExecutionContext", wf_perm_result: WalkForwardPermutationResults
    ) -> Optional[Path]:
        """
        Generate detailed Phase 4 walk-forward permutation report.

        Args:
            context: Execution context with strategy info and output_dir
            wf_perm_result: Results from walk-forward permutation testing

        Returns:
            Path to generated report or None if failed
        """
        try:
            from src.visualization.generators.phase_generators.wf_permutation_report_generator import (
                WFPermutationReportGenerator,
            )

            report_generator = WFPermutationReportGenerator()

            strategy_info = {
                "name": context.strategy_name or "Unknown Strategy",
                "description": "Phase 4 walk-forward permutation significance testing",
                "parameters": {},
            }

            strategy_safe_name = strategy_info["name"].replace(" ", "_").lower()
            if context.output_dir is None:
                raise ValueError("Output directory is not set")
            report_path = context.output_dir / f"{strategy_safe_name}_phase4_wf_permutation.html"

            generated_path = report_generator.generate_phase_report(
                wf_permutation_results=wf_perm_result,
                output_path=report_path,
                strategy_info=strategy_info,
                title=f"{strategy_info['name']} - Phase 4: Walk-Forward Permutation Test",
            )

            validation_logger.log_progress(f"Generated Phase 4 report: {generated_path.name}")
            return generated_path

        except Exception as e:
            validation_logger.log_progress(f"DEBUG: Exception in _generate_phase_report (layer 4): {e}")
            traceback.print_exc()
            return None

    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        # Rough estimate: 0.02s per permutation per period
        return 10 * 1000 * 0.02  # Default for 10 periods with 1000 permutations each
