"""P4a calibration study: empirical size of the Layer 4 per-window verdict.

Ground truth lives OUTSIDE the implementation being judged. Here it is N1 (IID
Gaussian log returns) rendered into OHLC bars whose only degree of freedom is
the bar's own log return: opens sit exactly on the previous close, so every
"gap" movement is zero and permuting the relative movements is EXACTLY
permuting the bar returns. Under that pairing the window's movements are
exchangeable by construction and a strategy that reads only past closes is a
measurable function of them, so the Layer 4 permutation test is EXACT and must
reject at its nominal level and no more (SC2).

The fixture sits ON the failure classes P4a removes rather than safely away
from them:

* the OOS window is preceded by REAL warm-up bars and the indicator lookback is
  long enough that a cold-started replicate would be flat for a third of the
  window — so a broken warm-up shows up as size distortion, not just as a
  different number;
* the permutation basis is the last training bar, so the train->OOS transition
  is inside the exchangeable block on BOTH sides — a basis left on the first
  OOS bar would leave one non-exchangeable change in every replicate;
* the study drives the REAL per-window entry point (`WFPermutationLayer._run_window`),
  including the autocorrelation pre-flight ladder, not a re-implementation.

Both randomness streams are spawned ONCE, at module scope, into fixed tuples
the study indexes. `SeedSequence.spawn` MUTATES its parent's
`n_children_spawned`, so deriving seeds lazily would make the sample a function
of how pytest happened to order the calls, and the disjointness check would
then certify seeds no study ever used.

See openspec/changes/statistical-calibration-audit/tasks.md 4a.12.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.optimization import StrategyOptimizer
from src.core.strategies import MovingAverageCrossStrategy
from src.core.validation.base.config_classes import WFPermutationLayerConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.wf_permutation_layer import WFPermutationLayer
from src.core.validation.results.wf_permutation_results import OOSWindowArtifact, PooledVerdict
from src.preprocessing import MetricType, OHLCData
from src.simulation.autocorr_detection import AutocorrTier
from src.simulation.calibration.assertions import assert_size_contains_alpha
from src.simulation.calibration.null_generators import N1IIDGaussian
from src.simulation.calibration.report_types import Verdict
from src.simulation.calibration.tiers import CALIBRATION_FAST
from src.simulation.monte_carlo_engine import MonteCarloEngine

pytestmark = pytest.mark.calibration_fast

_SIGMA = 0.01
_LOOKBACK = 20
"""Slow moving-average window: the indicator lookback, in bars."""
_WARMUP_BARS = 20
"""Real pre-OOS bars fed to the strategy as context. Equal to the lookback, so
a replicate that did NOT receive them would be flat for its first 20 scored bars."""
_OOS_BARS = 60
"""Inside the project's real OOS window range (60-150 bars)."""
_LEAD_BARS = _WARMUP_BARS + 1
"""Bars before `oos_start`: the warm-up plus the one basis bar the boundary
carry needs. `oos_start` is placed here so `has_boundary_carry` is True."""
_ALLOW_SHORT = True
"""Both directions, via the same `WalkForwardLayerConfig.allow_short` override
production exposes. Measured on this fixture, the long-only variant leaves a
median of 17 in-market bars per 60-bar window and drops BELOW the pre-flight
ladder's 15-observation Ljung-Box minimum in 7 of 20 windows — the study would
then be measuring how often Layer 4 degrades, not whether its p-value is
calibrated. Long/short leaves a median of 48 (minimum 23 over 20 draws)."""

_ROOT = np.random.SeedSequence(20260825)
_DATA_PARENT, _PERM_PARENT = _ROOT.spawn(2)
_DATA_SEEDS = tuple(int(child.generate_state(1, dtype=np.uint32)[0]) for child in _DATA_PARENT.spawn(400))
_PERM_SEEDS = tuple(int(child.generate_state(1, dtype=np.uint32)[0]) for child in _PERM_PARENT.spawn(400))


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


def _one_window_verdict(metric: MetricType, sim_idx: int) -> tuple:
    """One replicate of the study: draw a null window, run the real Layer 4
    path over it, and return `(rejected, tier, n_valid)`.

    RE-POSED BY P4b. The per-window verdict this study was written against no
    longer exists — Layer 4 emits one pooled verdict — so the study now drives
    `_run_window` followed by `_pooled_verdict` over that ONE window. At K = 1
    the pooled statistic IS the window's total return, so the measurement is
    the same exactness claim on the same fixture, and it complements
    `tests/calibration/test_p4b_pooled_level.py`, which measures K = 3: if
    concatenating windows distorted the level, the two would disagree.
    """
    generator = N1IIDGaussian(sigma=_SIGMA)
    n_obs = _LEAD_BARS + _OOS_BARS
    log_returns = generator.generate(n_obs=n_obs, n_series=1, seed=_DATA_SEEDS[sim_idx]).values[:, 0]
    oos_data = _ohlc_from_log_returns(log_returns)

    context = _build_context(oos_data)
    layer = WFPermutationLayer()
    backtester = layer.private_backtester(context)
    config = WFPermutationLayerConfig(
        n_permutations=CALIBRATION_FAST.b,
        metric=metric,
        alpha=CALIBRATION_FAST.alpha,
        enable_cache=False,
    )

    skeleton = OOSWindowArtifact(
        period=1,
        train_start=0,
        train_end=_LEAD_BARS,
        oos_start=_LEAD_BARS,
        oos_end=n_obs,
        warmup_bars=_WARMUP_BARS,
        best_params={"fast_window": 5, "slow_window": _LOOKBACK},
        allow_long=True,
        allow_short=_ALLOW_SHORT,
        observed_bar_returns=np.array([], dtype=np.float64),
    )
    assert skeleton.has_boundary_carry, "the fixture must exercise the boundary-carry path"
    # The observed side is produced by the SAME scoring path the replicates use
    # — that symmetry is the property under test, so the study must not build it
    # a second, differently-shaped way.
    observed = layer.score_frame(
        MovingAverageCrossStrategy, skeleton, layer.observed_frame(oos_data, skeleton), backtester
    )
    artifact = dataclasses.replace(skeleton, observed_bar_returns=observed)

    result = layer._run_window(
        context=context,
        config=config,
        artifact=artifact,
        oos_data=oos_data,
        backtester=backtester,
        engine=MonteCarloEngine(use_gpu=False),
        root_seed=_PERM_SEEDS[sim_idx],
    )
    if result is None:
        return False, None, 0
    verdict = layer._pooled_verdict([result], config)
    rejected = verdict.verdict is PooledVerdict.PASS
    return rejected, result.autocorr_decision.tier, verdict.n_valid_replicates


class TestLayer4PerWindowSize:
    """SC2: the verdict over a SINGLE window rejects at its nominal level under N1."""

    def test_seed_streams_are_disjoint(self):
        assert not (set(_DATA_SEEDS) & set(_PERM_SEEDS)), (
            "the data stream and the permutation stream share a seed — the null "
            "would be correlated with the sample it is testing"
        )

    def test_empirical_size_contains_alpha_under_n1(self):
        """Size of the EXACT test, measured on the windows that actually run it.

        The PRIMARY assertion is CONDITIONAL ON PROCEED. Only the PROCEED
        subset runs the plain permutation whose exactness is the claim under
        test: ESCALATE_BLOCK runs a block permutation, which is approximate by
        construction, and NOT_VALIDATABLE runs nothing at all and can never
        reject. Pooling the three measures a MIXTURE whose size is pulled below
        alpha by the two degraded branches — a conservative number that would
        pass the assertion for the wrong reason and would hide a genuinely
        anti-conservative plain permutation behind them.

        Re-measured 2026-08-26: the 200 windows split 159 PROCEED /
        27 ESCALATE_BLOCK / 14 NOT_VALIDATABLE, and the 8 rejections split
        7 PROCEED / 1 ESCALATE_BLOCK / 0 NOT_VALIDATABLE. The PRIMARY,
        conditional size is therefore 7/159 = 0.0440, CP[level=0.001] =
        (0.0086, 0.1244), which contains alpha = 0.05. The mixture
        (8/200 = 0.0400) stays DOCUMENTED below, printed and characterized,
        because it is what the gate as shipped delivers — but it is not the
        exactness claim.

        The escalation rate itself is a separate finding, registered as
        WS.P4a-DG8: the ladder decides on the MINIMUM Ljung-Box p-value across
        10 lags with no multiplicity correction, so it over-rejects on any
        exchangeable series.
        """
        n_sim = CALIBRATION_FAST.n_sim
        alpha = CALIBRATION_FAST.alpha

        rejections = 0
        tiers: dict = {}
        tier_rejections: dict = {}
        n_valid_seen = []
        for sim_idx in range(n_sim):
            rejected, tier, n_valid = _one_window_verdict(MetricType.TOTAL_RETURN, sim_idx)
            rejections += int(rejected)
            tiers[tier] = tiers.get(tier, 0) + 1
            tier_rejections[tier] = tier_rejections.get(tier, 0) + int(rejected)
            if n_valid:
                n_valid_seen.append(n_valid)

        n_proceed = tiers.get(AutocorrTier.PROCEED, 0)
        n_proceed_reject = tier_rejections.get(AutocorrTier.PROCEED, 0)
        assert n_proceed > n_sim * 0.5, (
            f"only {n_proceed}/{n_sim} windows ran the exact plain permutation — "
            "the conditional measurement has too little support to be the primary claim"
        )

        # PRIMARY: the exact test, on the windows that ran it.
        conditional = assert_size_contains_alpha(
            n_reject=n_proceed_reject,
            n_sim=n_proceed,
            alpha=alpha,
            generator_id="N1",
            method="l4_per_window_permutation_total_return_proceed_only",
            seed=int(_DATA_SEEDS[0]),
            b=CALIBRATION_FAST.b,
        )
        # DOCUMENTED, not asserted: the shipped gate is a tier MIXTURE, and its
        # size is conservative by construction rather than exact.
        mixture_size = rejections / n_sim
        print(
            f"\n   L4 per-window size (N1, TOTAL_RETURN, B={CALIBRATION_FAST.b}, n_sim={n_sim})\n"
            f"   PRIMARY  conditional on PROCEED: n_reject={n_proceed_reject}/{n_proceed}, "
            f"size={conditional.measured_size:.4f}, "
            f"CP[level=0.001]=({conditional.ci_lower:.4f}, {conditional.ci_upper:.4f}), alpha={alpha}\n"
            f"   DOCUMENTED tier mixture as shipped: n_reject={rejections}/{n_sim}, size={mixture_size:.4f}\n"
            f"   ladder tiers: { ({tier.value if tier else None: count for tier, count in tiers.items()}) }\n"
            f"   rejections by tier: "
            f"{ ({tier.value if tier else None: count for tier, count in tier_rejections.items()}) }"
        )
        assert conditional.verdict is Verdict.PASS
        assert conditional.asserted is True
        # `mixture_size <= conditional.measured_size` is NOT asserted. It holds
        # on this seed, but it is a seed coincidence rather than an invariant:
        # the ESCALATE_BLOCK branch is approximate, not provably conservative,
        # so under a reseed it can reject often enough to lift the mixture above
        # the exact subset (with 27 escalated windows at a nominal 0.05, the
        # probability of 2 or more escalated rejections — which is what it takes
        # here — is roughly 0.39). Asserting it would make the study fail for a
        # reason that says nothing about calibration.
        print(
            f"   DIAGNOSTIC (seed-conditional, not asserted): mixture {mixture_size:.4f} "
            f"{'<=' if mixture_size <= conditional.measured_size else '>'} "
            f"conditional {conditional.measured_size:.4f}"
        )

        # Every replicate that ran was legal: no window was permuted after the
        # pre-flight ladder refused it, and none was silently dropped.
        assert tiers.get(AutocorrTier.NOT_VALIDATABLE, 0) < n_sim * 0.10, (
            f"the ladder refused {tiers.get(AutocorrTier.NOT_VALIDATABLE, 0)}/{n_sim} windows — "
            "the study is measuring degradation, not the test"
        )
        assert n_valid_seen and min(n_valid_seen) == CALIBRATION_FAST.b, (
            "TOTAL_RETURN is finite for every replicate, so none may be excluded"
        )

    def test_replicate_mechanics_hold_on_the_study_fixture(self):
        """Structural guards on the very windows the size study measures."""
        generator = N1IIDGaussian(sigma=_SIGMA)
        n_obs = _LEAD_BARS + _OOS_BARS
        oos_data = _ohlc_from_log_returns(generator.generate(n_obs=n_obs, n_series=1, seed=_DATA_SEEDS[0]).values[:, 0])
        context = _build_context(oos_data)
        layer = WFPermutationLayer()
        backtester = layer.private_backtester(context)
        engine = MonteCarloEngine(use_gpu=False)
        artifact = OOSWindowArtifact(
            period=1,
            train_start=0,
            train_end=_LEAD_BARS,
            oos_start=_LEAD_BARS,
            oos_end=n_obs,
            warmup_bars=_WARMUP_BARS,
            best_params={"fast_window": 5, "slow_window": _LOOKBACK},
            allow_long=True,
            allow_short=_ALLOW_SHORT,
            observed_bar_returns=np.array([], dtype=np.float64),
        )
        observed_window = layer.observed_frame(oos_data, artifact)
        observed = layer.score_frame(MovingAverageCrossStrategy, artifact, observed_window, backtester)
        assert len(observed) == _OOS_BARS, "the boundary bar must be scored on the observed side"

        nulls = []
        index_arrays = []
        for perm_idx in range(4):
            window = layer.replicate_frame(
                oos_data,
                artifact,
                engine,
                period_idx=0,
                perm_idx=perm_idx,
                random_state=_PERM_SEEDS[0],
            )
            null = layer.score_frame(MovingAverageCrossStrategy, artifact, window, backtester)
            assert len(null) == _OOS_BARS, "the boundary bar must be scored on the null side too"
            assert np.all(np.isfinite(null)), "no scored null bar may be a zero-filled placeholder"
            nulls.append(null)
            # Warm-up bars are context, not evidence: identical to the real path.
            pd.testing.assert_frame_equal(
                window.data.iloc[:_WARMUP_BARS],
                observed_window.data.iloc[:_WARMUP_BARS],
                check_exact=False,
                atol=1e-12,
            )
            index_arrays.append(np.argsort(np.argsort(null)))

        assert not any(np.array_equal(a, b) for a, b in zip(index_arrays, index_arrays[1:])), (
            "consecutive replicates produced the same arrangement — the per-replicate seed derivation is not varying"
        )

        # A window's null must differ from the window next to it at the SAME
        # replicate index (DG6): equal-length windows no longer share a draw.
        other = layer.replicate_frame(oos_data, artifact, engine, period_idx=1, perm_idx=0, random_state=_PERM_SEEDS[0])
        first = layer.replicate_frame(oos_data, artifact, engine, period_idx=0, perm_idx=0, random_state=_PERM_SEEDS[0])
        assert not np.allclose(other.data["Close"].to_numpy(), first.data["Close"].to_numpy()), (
            "two windows drew the identical permutation at replicate 0"
        )

    def test_series_convention_is_all_bars(self):
        rejected, tier, n_valid = _one_window_verdict(MetricType.TOTAL_RETURN, 0)
        assert tier is not None
        assert n_valid == CALIBRATION_FAST.b
