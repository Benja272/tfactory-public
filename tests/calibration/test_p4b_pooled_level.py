"""P4b calibration study: empirical level of the POOLED Layer 4 verdict.

Ground truth lives OUTSIDE the implementation being judged. Here it is N1 (IID
Gaussian log returns) rendered into OHLC bars whose only degree of freedom is
the bar's own log return: opens sit exactly on the previous close, so every
"gap" movement is zero and permuting the relative movements is EXACTLY
permuting the bar returns. Under that pairing every window's movements are
exchangeable by construction and a strategy that reads only past closes is a
measurable function of them, so the pooled permutation test is EXACT and must
reject at its nominal level and no more (SC2).

What P4a could only measure per window, P4b measures ONCE: the layer now emits
a single verdict over the concatenated OOS stream, so the thing under test is a
single level rather than a composite rule with no null distribution. The study
drives the REAL pooled entry points (`WFPermutationLayer._run_window` for the
replicates and `WFPermutationLayer._pooled_verdict` for the decision), not a
re-implementation.

Two measurements are recorded (4b.5 / SC9):

* the empirical size of the pooled verdict under N1, asserted to contain alpha
  in its Clopper-Pearson interval;
* the pooled null's GRANULARITY at 60-150-bar windows — how many distinct
  achievable values the null carries. Recorded, never asserted as a gate; the
  only degradation the verdict applies is the `p_min > alpha` one.

Both randomness streams are spawned ONCE, at module scope, into fixed tuples
the study indexes. `SeedSequence.spawn` MUTATES its parent's
`n_children_spawned`, so deriving seeds lazily would make the sample a function
of how pytest happened to order the calls, and the disjointness check would
then certify seeds no study ever used.

See openspec/changes/statistical-calibration-audit/tasks.md 4b.5.
"""

import dataclasses
import time

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.optimization import StrategyOptimizer
from src.core.strategies import MovingAverageCrossStrategy
from src.core.validation.base.config_classes import WFPermutationLayerConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.wf_permutation_layer import WFPermutationLayer
from src.core.validation.results.wf_permutation_results import (
    OOSWindowArtifact,
    PooledRefusalReason,
    PooledVerdict,
)
from src.preprocessing import MetricType, OHLCData
from src.simulation.autocorr_detection import AutocorrTier
from src.simulation.calibration.assertions import assert_size_contains_alpha
from src.simulation.calibration.null_generators import N1IIDGaussian
from src.simulation.calibration.report_types import Verdict
from src.simulation.calibration.tiers import CALIBRATION_DEEP, CALIBRATION_FAST
from src.simulation.monte_carlo_engine import MonteCarloEngine

_SIGMA = 0.01
_LOOKBACK = 20
"""Slow moving-average window: the indicator lookback, in bars."""
_WARMUP_BARS = 20
"""Real pre-OOS bars fed to the strategy as context. Equal to the lookback, so
a replicate that did NOT receive them would be flat for its first 20 scored bars."""
_OOS_BARS = 60
"""Bottom of the project's real OOS window range (60-150 bars)."""
_N_WINDOWS = 3
"""Windows per pooled replicate. More than one — the whole claim under test is
that CONCATENATING windows still attains the nominal level — and few enough
that the DEEP tier stays runnable."""
_LEAD_BARS = _WARMUP_BARS + 1
"""Bars before each window's `oos_start`: the warm-up plus the one basis bar
the boundary carry needs, so `has_boundary_carry` is True for every window."""
_ALLOW_SHORT = True
"""Both directions, via the same `WalkForwardLayerConfig.allow_short` override
production exposes. Long-only leaves too few in-market bars per 60-bar window
to clear the pre-flight ladder's Ljung-Box minimum reliably, and the study
would then be measuring how often Layer 4 degrades rather than whether its
pooled p-value is calibrated (measured on this fixture during P4a)."""

_ROOT = np.random.SeedSequence(20260827)
_DATA_PARENT, _PERM_PARENT = _ROOT.spawn(2)
_DATA_SEEDS = tuple(int(child.generate_state(1, dtype=np.uint32)[0]) for child in _DATA_PARENT.spawn(1500))
_PERM_SEEDS = tuple(int(child.generate_state(1, dtype=np.uint32)[0]) for child in _PERM_PARENT.spawn(1500))


def _ohlc_from_log_returns(log_returns: np.ndarray) -> OHLCData:
    """Bars whose ONLY degree of freedom is the bar's own log return.

    `Open[i] == Close[i-1]`, so `compute_relative_movements`'s gap array is
    identically zero and the close-relative-to-open movement carries the whole
    return. High and Low bracket the bar by a fixed epsilon on the side the
    return did not reach, so `High >= max(Open, Close)` and
    `Low <= min(Open, Close)` hold for every permuted arrangement too (the
    three intrabar movements travel together under one index).
    """
    close = np.cumsum(log_returns)
    open_ = np.concatenate([[close[0] - log_returns[0]], close[:-1]])
    epsilon = 1e-6
    high = open_ + np.maximum(log_returns, 0.0) + epsilon
    low = open_ + np.minimum(log_returns, 0.0) - epsilon
    frame = pd.DataFrame(
        {
            "Open": np.exp(open_),
            "High": np.exp(high),
            "Low": np.exp(low),
            "Close": np.exp(close),
            "Volume": np.full(len(log_returns), 1000.0),
        },
        index=pd.date_range("2020-01-01", periods=len(log_returns), freq="B"),
    )
    return OHLCData(frame, symbol="N1", timeframe="1d", is_log_space=False)


def _build_context(oos_data: OHLCData) -> LayerExecutionContext:
    backtester = Backtester(commission_type="percentage")
    return LayerExecutionContext(
        data=oos_data,
        strategy_class=MovingAverageCrossStrategy,
        optimizer=StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid={"fast_window": [5], "slow_window": [_LOOKBACK]},
            backtester=backtester,
            objective_metric=MetricType.TOTAL_RETURN,
        ),
        backtester_insample=backtester,
        backtester_oos=backtester,
        enable_logging=False,
    )


def _window_artifacts(n_windows: int, oos_bars: int) -> list:
    """`n_windows` consecutive windows laid end to end in one series.

    Each window gets its own warm-up plus basis lead, so every one of them
    exercises the boundary-carry path and none of them borrows the previous
    window's context.
    """
    stride = _LEAD_BARS + oos_bars
    artifacts = []
    for w in range(n_windows):
        oos_start = w * stride + _LEAD_BARS
        artifacts.append(
            OOSWindowArtifact(
                period=w + 1,
                train_start=w * stride,
                train_end=oos_start,
                oos_start=oos_start,
                oos_end=oos_start + oos_bars,
                warmup_bars=_WARMUP_BARS,
                best_params={"fast_window": 5, "slow_window": _LOOKBACK},
                allow_long=True,
                allow_short=_ALLOW_SHORT,
                observed_bar_returns=np.array([], dtype=np.float64),
            )
        )
    return artifacts


def _one_pooled_verdict(sim_idx: int, b: int, alpha: float, oos_bars: int = _OOS_BARS, n_windows: int = _N_WINDOWS):
    """One replicate of the study: draw a null series, run the REAL pooled path.

    Returns the layer's own `PooledOOSVerdict`, so what is measured is the
    object production ships rather than a p-value recomputed here.
    """
    stride = _LEAD_BARS + oos_bars
    n_obs = stride * n_windows
    generator = N1IIDGaussian(sigma=_SIGMA)
    log_returns = generator.generate(n_obs=n_obs, n_series=1, seed=_DATA_SEEDS[sim_idx]).values[:, 0]
    oos_data = _ohlc_from_log_returns(log_returns)

    context = _build_context(oos_data)
    layer = WFPermutationLayer()
    backtester = layer.private_backtester(context)
    engine = MonteCarloEngine(use_gpu=False)
    config = WFPermutationLayerConfig(
        n_permutations=b,
        metric=MetricType.TOTAL_RETURN,
        alpha=alpha,
        enable_cache=False,
    )

    window_results = []
    for skeleton in _window_artifacts(n_windows, oos_bars):
        assert skeleton.has_boundary_carry, "the fixture must exercise the boundary-carry path"
        # The observed side is produced by the SAME scoring path the replicates
        # use — that symmetry is a property under test, so the study must not
        # build it a second, differently-shaped way.
        observed = layer.score_frame(
            MovingAverageCrossStrategy, skeleton, layer.observed_frame(oos_data, skeleton), backtester
        )
        artifact = dataclasses.replace(skeleton, observed_bar_returns=observed)
        window = layer._run_window(
            context=context,
            config=config,
            artifact=artifact,
            oos_data=oos_data,
            backtester=backtester,
            engine=engine,
            root_seed=_PERM_SEEDS[sim_idx],
        )
        if window is not None:
            window_results.append(window)

    return layer._pooled_verdict(window_results, config)


def _run_size_study(tier, label: str):
    """Measure the pooled verdict's empirical size under N1 at `tier`."""
    started = time.time()
    rejections = 0
    refusals: dict = {}
    all_proceed = 0
    distinct_counts = []
    for sim_idx in range(tier.n_sim):
        verdict = _one_pooled_verdict(sim_idx, b=tier.b, alpha=tier.alpha)
        rejections += int(verdict.verdict is PooledVerdict.PASS)
        if verdict.refusal_reason is not None:
            refusals[verdict.refusal_reason] = refusals.get(verdict.refusal_reason, 0) + 1
        if all(d.tier is AutocorrTier.PROCEED for d in verdict.autocorr_decisions):
            all_proceed += 1
        distinct_counts.append(verdict.granularity.distinct_count)
    elapsed = time.time() - started

    size = assert_size_contains_alpha(
        n_reject=rejections,
        n_sim=tier.n_sim,
        alpha=tier.alpha,
        generator_id="N1",
        method=f"l4_pooled_oos_total_return_{label}",
        seed=int(_DATA_SEEDS[0]),
        b=tier.b,
    )
    print(
        f"\n   L4 POOLED size (N1, TOTAL_RETURN, B={tier.b}, n_sim={tier.n_sim}, "
        f"K={_N_WINDOWS} windows x {_OOS_BARS} bars)\n"
        f"   n_reject={rejections}/{tier.n_sim}, size={size.measured_size:.4f}, "
        f"CP[level=0.001]=({size.ci_lower:.4f}, {size.ci_upper:.4f}), alpha={tier.alpha}\n"
        f"   all-windows-PROCEED runs: {all_proceed}/{tier.n_sim}\n"
        f"   pooled refusals: { ({r.value: c for r, c in refusals.items()}) }\n"
        f"   pooled null distinct values: median={int(np.median(distinct_counts))}, "
        f"min={int(np.min(distinct_counts))}, max={int(np.max(distinct_counts))}\n"
        f"   wall clock: {elapsed:.1f}s"
    )
    return size, elapsed


@pytest.mark.calibration_deep
def test_empirical_size_contains_alpha_under_n1_fast_tier_resolution():
    """The FAST tier's B and n_sim, but NOT on the FAST tier's time budget.

    Marked `calibration_deep` deliberately. `CALIBRATION_FAST` promises a
    CI-runnable study under 60 seconds; this one measures 310 seconds, because
    a pooled simulation costs `K x B` window backtests rather than `B`. The
    honest response is to move the study off CI rather than to quietly ship a
    "fast" marker over a five-minute test — the marker is a budget, and a
    budget nobody enforces is not a budget.

    Recorded 2026-08-27: n_reject = 9/200, size = 0.0450,
    CP[level=0.001] = (0.0113, 0.1144), which contains alpha = 0.05. All three
    windows proceeded on the plain permutation in 166 of the 200 runs, and no
    run was refused at the pooled level.
    """
    size, _ = _run_size_study(CALIBRATION_FAST, "fast_resolution")
    assert size.verdict is Verdict.PASS
    assert size.asserted is True


class TestPooledLevelCheap:
    """The parts of 4b.5 that ARE CI-budgeted: granularity and degradation."""

    pytestmark = pytest.mark.calibration_fast

    def test_seed_streams_are_disjoint(self):
        assert not (set(_DATA_SEEDS) & set(_PERM_SEEDS)), (
            "the data stream and the permutation stream share a seed — the null "
            "would be correlated with the sample it is testing"
        )

    def test_granularity_is_measured_across_the_real_window_range(self):
        """SC9: recorded at 60-150 bars, never used as a gate.

        The pooled statistic is a SUM over K windows of a continuous total log
        return, so its null is effectively continuous — the granularity concern
        that motivated SC9 bites the small-window monkey test, not this one.
        The measurement is taken anyway, because "we assumed it was fine" is
        exactly what the audit exists to stop.
        """
        rows = []
        for oos_bars in (60, 90, 120, 150):
            verdict = _one_pooled_verdict(0, b=CALIBRATION_FAST.b, alpha=CALIBRATION_FAST.alpha, oos_bars=oos_bars)
            rows.append((oos_bars, verdict.granularity.distinct_count, verdict.granularity.resolves_alpha))
        print(
            "\n   pooled null granularity at the real window sizes "
            f"(B={CALIBRATION_FAST.b}, K={_N_WINDOWS}, alpha={CALIBRATION_FAST.alpha}):\n"
            + "\n".join(
                f"   {bars}-bar windows: {distinct} distinct values, resolves_alpha={resolves}"
                for bars, distinct, resolves in rows
            )
        )
        for bars, distinct, resolves in rows:
            assert resolves, (
                f"{bars}-bar windows gave only {distinct} distinct pooled values at B={CALIBRATION_FAST.b} — "
                "the pooled null cannot resolve alpha and the verdict would have to degrade"
            )

    def test_insufficient_granularity_degrades_instead_of_reporting_a_p_value(self):
        """`p_min > alpha` must produce a refusal, on the real path.

        B=9 gives `p_min = 0.1 > 0.05`: the test cannot reject at any
        observation, and the layer must say so rather than print a number.
        """
        verdict = _one_pooled_verdict(1, b=9, alpha=0.05, n_windows=2)
        assert verdict.p_min > 0.05
        assert verdict.verdict is PooledVerdict.NOT_VALIDATABLE
        assert verdict.refusal_reason is PooledRefusalReason.INSUFFICIENT_GRANULARITY
        assert verdict.p_value is None


@pytest.mark.calibration_deep
def test_empirical_size_contains_alpha_under_n1_deep():
    """DEEP tier (B=999, n_sim=1420): detects a 1.3x inflation.

    Deselected by default via `pytest.ini`'s `-m "not calibration_deep"`; run
    on demand with `-m calibration_deep`. Measured cost: the same study at the
    FAST tier's resolution takes 310s, and DEEP is (999/99) x (1420/200) = 71.6
    times larger, so budget roughly SIX HOURS on one core. Each simulation
    scores `K x B` window backtests, and that product is what the pooled
    re-posing buys its single measurable level with.
    """
    size, elapsed = _run_size_study(CALIBRATION_DEEP, "deep")
    assert size.verdict is Verdict.PASS
    assert size.asserted is True
    print(f"   DEEP tier wall clock: {elapsed / 60:.1f} min")
