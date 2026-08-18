"""P0 global RED / baseline B0.

Measures the empirical level of existing production validation gates on the
as-shipped (pre-contract) engine, under the harness's own N1 (exchangeable by
construction) null, and persists the result as ``tests/calibration/baselines/B0.json``
with ``engine_contract_id="pre_contract"``. This is the change's "before" record
(SC10, SC11) — B1 (P1, causal engine) is the reference every later phase compares
against.

Scope (extended 2026-08-18 per Benjamin's decision): Layers 2, 3 and 4 are
measured end-to-end. Layers 1 and 5 are recorded as explicit
``UnmeasuredGateNote`` entries — not silently omitted — because neither exposes
a gate this framework can measure:

- Layer 1 (in-sample optimization) has no formal PASS/FAIL verdict on
  ``OptimizationResult`` today (P10 will add PSR/DSR deflation later).
- Layer 5 (position sizing) has a PASS/FAIL recommendation, but it is a
  feasibility threshold (``max_dd_threshold``) with no nominal ``alpha`` — there
  is no natural "this should equal alpha under a true null" claim to test, so
  the Clopper-Pearson-vs-alpha framework used for L2/L3/L4 does not apply
  without inventing an artificial significance level.

Layer 3's ``recommendation`` and Layer 4's ``interpretation.recommendation`` are
both measured from the SAME replicate loop (L3 runs as L4's dependency), so
adding L3 costs no extra wall-clock time beyond the L4 study.

Honest tier disclosure (corrected 2026-08-18, surgical fix round): this module
carries the ``calibration_deep`` pytest MARKER purely as its opt-in/deselection
mechanism (``-m calibration_deep`` is how CI and developers choose to skip this
slow study) — the marker does NOT mean the study runs at
``src.simulation.calibration.tiers.CALIBRATION_DEEP``'s contract (B=999,
n_sim>=1420). This study is smaller and is recorded with the honest,
study-specific tier label ``"b0_baseline_study"`` on every persisted
``GateMeasurement``, never ``"calibration_deep"``. Actual per-gate config:

- Layer 2 (``layer_2_in_sample_permutation``): B=99 resamples/replicate,
  n_sim=150 study replicates.
- Layer 3 (``layer_3_consistency_ttest``) and Layer 4
  (``layer_4_wf_permutation_composite``): B=39 resamples/replicate, n_sim=100
  study replicates each (shared replicate loop, see above).

Effective detection power: this study comfortably detects the measured size
inflation on L3/L4 (L3: level 0.21 at alpha=0.05, a 4.2x inflation; L4: level
0.15, a 3.0x inflation) — a much coarser distortion than CALIBRATION_DEEP's
documented ~1.3x detection target — and the Clopper-Pearson CP[0.999]
intervals reported alongside each gate are computed against the ACTUAL n_sim
(150 or 100), so they remain valid regardless of the tier label. B1 (P1, the
causal-engine baseline) MUST inherit this exact study config (same B, same
n_sim, same generator/sigma) — B0 vs B1 is only a valid comparison at matched
resample and replicate counts.
"""

import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.optimization import StrategyOptimizer
from src.core.strategies import MovingAverageCrossStrategy
from src.core.validation import ValidationOrchestrator
from src.core.validation.base.config_classes import (
    PermutationLayerConfig,
    WalkForwardLayerConfig,
    WFPermutationLayerConfig,
    WindowType,
)
from src.preprocessing import MetricType, create_ohlc_data
from src.simulation.calibration.assertions import clopper_pearson_interval
from src.simulation.calibration.baselines import (
    BaselineArtifact,
    GateMeasurement,
    UnmeasuredGateNote,
    load_baseline,
    save_baseline,
)
from src.simulation.calibration.granularity import measure_granularity
from src.simulation.calibration.null_generators import N1IIDGaussian

pytestmark = pytest.mark.calibration_deep

B0_PATH = Path(__file__).parent / "baselines" / "B0.json"
GIT_SHA = "6236202c746d7860d46ff67ce9cb0c32e1fb1bf5"

_GRID_PARAM_GRID = {"fast_window": [3, 5], "slow_window": [10, 15]}
_ALPHA = 0.05
_MASTER_SEED = 2026_08_18

# Honest tier label: this study is NOT src.simulation.calibration.tiers.CALIBRATION_DEEP
# (see module docstring). The calibration_deep pytest marker is selection-only.
_STUDY_TIER = "b0_baseline_study"

# Independent, documented per-gate seeds (surgical fix round 2026-08-18): each
# gate's replicate seeds are derived from ITS OWN default_rng(seed), so the
# recorded `seed` field regenerates exactly that gate's replicate set. Before
# this fix, L3/L4's recorded seeds (_MASTER_SEED+1/+2) were display labels only
# — the true replicates came from a single sequential stream seeded with
# _MASTER_SEED, which re-seeding with the recorded value could not reproduce.
_L2_GATE_SEED = _MASTER_SEED
_L3_L4_GATE_SEED = _MASTER_SEED + 1

_L2_N_PERMUTATIONS = 99
_L2_N_OBS = 500
_SIGMA = 0.02

_L4_N_OBS = 900
_L4_N_PERMUTATIONS = 39
_L4_INSAMPLE_RATIO = 0.40


def _log_returns_to_ohlc(log_returns: np.ndarray, start: str = "2020-01-01"):
    prices = 100.0 * np.exp(np.cumsum(log_returns))
    dates = pd.date_range(start, periods=len(prices), freq="D")
    df = pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.001,
            "Low": prices * 0.999,
            "Close": prices,
            "Volume": 10000,
        },
        index=dates,
    )
    return create_ohlc_data(df, symbol="CAL_B0", timeframe="1d", log_space=True)


def _build_orchestrator(log_returns: np.ndarray, seed: int) -> ValidationOrchestrator:
    ohlc_data = _log_returns_to_ohlc(log_returns)
    backtester = Backtester(initial_capital=10000.0, slippage=0.0, commission=0.0, commission_type="percentage")
    optimizer = StrategyOptimizer(
        strategy_class=MovingAverageCrossStrategy,
        param_grid=_GRID_PARAM_GRID,
        backtester=backtester,
        objective_metric=MetricType.SHARPE_RATIO,
        random_state=seed,
    )
    return ValidationOrchestrator(
        data=ohlc_data,
        strategy_class=MovingAverageCrossStrategy,
        optimizer=optimizer,
        enable_persistent_cache=False,
        random_state=seed,
    )


def _run_l2_replicate(seed: int) -> str:
    """One Layer 2 (in-sample permutation) run under an N1 null. Returns the
    layer's own ``recommendation`` field: "PASS", "FAIL" or "NOT_VALIDATABLE"."""
    generator = N1IIDGaussian(sigma=_SIGMA)
    sample = generator.generate(n_obs=_L2_N_OBS, n_series=1, seed=seed)
    orchestrator = _build_orchestrator(sample.values[:, 0], seed)
    orchestrator.configure_data_boundaries(insample_ratio=0.60, oos_start_ratio=0.60)
    result = orchestrator.run_layer(
        2,
        config=PermutationLayerConfig(n_permutations=_L2_N_PERMUTATIONS, alpha=_ALPHA, metric=MetricType.SHARPE_RATIO),
    )
    return result.recommendation


def _run_l3_l4_replicate(seed: int) -> tuple:
    """One Layer 3 (walk-forward) + Layer 4 (walk-forward permutation) run under
    an N1 null. Layer 3 runs as Layer 4's dependency, so both verdicts come from
    the same replicate at no extra cost. Returns (l3_recommendation,
    l4_recommendation) — each "PASS", "FAIL" or "NOT_VALIDATABLE".

    train_size=150 / step_size=80 / min_oos_size=60 are the project defaults;
    n_obs=900 with insample_ratio=0.40 gives an OOS segment of 540 bars, which
    the default walk-forward config resolves into 5 valid folds (verified:
    the previous n_obs=500 / insample_ratio=0.60 combination gave an OOS segment
    of only 200 bars — 10 bars short of the 210-bar minimum for even one fold).
    """
    generator = N1IIDGaussian(sigma=_SIGMA)
    sample = generator.generate(n_obs=_L4_N_OBS, n_series=1, seed=seed)
    orchestrator = _build_orchestrator(sample.values[:, 0], seed)
    orchestrator.configure_data_boundaries(insample_ratio=_L4_INSAMPLE_RATIO, oos_start_ratio=_L4_INSAMPLE_RATIO)

    wf_config = WalkForwardLayerConfig(
        train_size=150,
        step_size=80,
        min_oos_size=60,
        window_type=WindowType.INCREMENTAL,
        metric=MetricType.SHARPE_RATIO,
        min_trades_per_oos_period=1,
    )
    l3_result = orchestrator.run_layer(3, config=wf_config)
    l4_result = orchestrator.run_layer(
        4,
        config=WFPermutationLayerConfig(
            n_permutations=_L4_N_PERMUTATIONS, alpha=_ALPHA, metric=MetricType.SHARPE_RATIO
        ),
    )
    return l3_result.recommendation, l4_result.interpretation.recommendation


def _run_granularity_replicate(window_bars: int, seed: int) -> float:
    """One single-strategy (fixed params, no optimization) total_return on a
    fresh N1 null of the given window size — the cheap criterion used to measure
    permutation-null granularity at the project's real OOS window sizes."""
    generator = N1IIDGaussian(sigma=_SIGMA)
    sample = generator.generate(n_obs=window_bars, n_series=1, seed=seed)
    log_returns = sample.values[:, 0]
    ohlc_data = _log_returns_to_ohlc(log_returns)

    strategy = MovingAverageCrossStrategy({"fast_window": 3, "slow_window": 10})
    signals = strategy.generate_signals(ohlc_data.to_price_space())
    signals_df = pd.DataFrame({"strategy_0": signals})

    backtester = Backtester(initial_capital=10000.0, slippage=0.0, commission=0.0, commission_type="percentage")
    log_return_series = pd.Series(log_returns, index=ohlc_data.data.index)
    result = backtester.run_backtest(signals_df, log_return_series)[0]
    return float(result.total_return)


def _gate_from_recommendations(
    gate_name: str, recommendations: list, seed: int, n_declared: int, b: Optional[int]
) -> GateMeasurement:
    n_not_validatable = sum(1 for r in recommendations if r == "NOT_VALIDATABLE")
    valid = [r for r in recommendations if r != "NOT_VALIDATABLE"]
    n_valid = len(valid)
    assert n_valid > n_declared * 0.5, (
        f"{gate_name}: too many degenerate replicates ({n_not_validatable}/{n_declared} "
        f"NOT_VALIDATABLE) — study is not measuring the gate's real behavior"
    )
    n_reject = sum(1 for r in valid if r == "PASS")
    measured_level = n_reject / n_valid
    ci_lower, ci_upper = clopper_pearson_interval(n_reject, n_valid, confidence=0.999)
    excludes_alpha = not (ci_lower <= _ALPHA <= ci_upper)
    return GateMeasurement(
        gate_name=gate_name,
        verdict="MISCALIBRATED" if excludes_alpha else "WITHIN_CP_INTERVAL",
        p_value=None,
        measured_level=measured_level,
        n_reject=n_reject,
        n_sim=n_valid,
        seed=seed,
        tier=_STUDY_TIER,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        alpha=_ALPHA,
        b=b,
        n_attempted=n_declared,
        n_not_validatable=n_not_validatable,
    )


class TestP0BaselineB0:
    """Global RED: measure Layers 2, 3 and 4's empirical level on the as-shipped
    engine, record Layers 1 and 5 as explicitly unmeasured, and persist B0 with
    the null-granularity measurement at the project's real OOS window sizes."""

    def test_b0_gates_are_measured_and_persisted(self):
        t0 = time.time()
        l2_rng = np.random.default_rng(_L2_GATE_SEED)
        l2_seeds = l2_rng.integers(0, 2**31 - 1, size=150)
        l2_recommendations = [_run_l2_replicate(int(s)) for s in l2_seeds]
        l2_elapsed = time.time() - t0
        l2_gate = _gate_from_recommendations(
            "layer_2_in_sample_permutation", l2_recommendations, _L2_GATE_SEED, 150, _L2_N_PERMUTATIONS
        )

        t1 = time.time()
        l3_l4_rng = np.random.default_rng(_L3_L4_GATE_SEED)
        l4_seeds = l3_l4_rng.integers(0, 2**31 - 1, size=100)
        l3_l4_pairs = [_run_l3_l4_replicate(int(s)) for s in l4_seeds]
        l3_l4_elapsed = time.time() - t1
        l3_recommendations = [pair[0] for pair in l3_l4_pairs]
        l4_recommendations = [pair[1] for pair in l3_l4_pairs]
        l3_gate = _gate_from_recommendations(
            # L3 is a parametric stats.ttest_1samp — no resample count to report.
            "layer_3_consistency_ttest",
            l3_recommendations,
            _L3_L4_GATE_SEED,
            100,
            None,
        )
        l4_gate = _gate_from_recommendations(
            "layer_4_wf_permutation_composite", l4_recommendations, _L3_L4_GATE_SEED, 100, _L4_N_PERMUTATIONS
        )

        t2 = time.time()
        granularity_results = []
        for window_bars in (60, 90, 120, 150):
            window_rng = np.random.default_rng(_MASTER_SEED + window_bars)
            window_seeds = window_rng.integers(0, 2**31 - 1, size=99)
            criterion_values = np.array([_run_granularity_replicate(window_bars, int(s)) for s in window_seeds])
            granularity_results.append(
                measure_granularity(
                    criterion_values,
                    window_bars=window_bars,
                    b=99,
                    alpha=_ALPHA,
                    generator_id="N1",
                    seed=_MASTER_SEED + window_bars,
                )
            )
        granularity_elapsed = time.time() - t2

        artifact = BaselineArtifact(
            engine_contract_id="pre_contract",
            git_sha=GIT_SHA,
            created_at="2026-08-18T00:00:00Z",
            gates=(l2_gate, l3_gate, l4_gate),
            granularity=tuple(granularity_results),
            unmeasured_gates=(
                UnmeasuredGateNote(
                    gate_name="layer_1_optimization",
                    reason="no formal PASS/FAIL gate exists on OptimizationResult today "
                    "— P10 will add PSR/DSR deflation, nothing to measure yet",
                ),
                UnmeasuredGateNote(
                    gate_name="layer_5_position_sizing",
                    reason="PASS/FAIL is a feasibility threshold (max_dd_threshold), not a "
                    "null-hypothesis test — PositionSizingLayerConfig has no alpha field, so "
                    "there is no nominal level to compare a measured level against",
                ),
            ),
        )
        save_baseline(artifact, B0_PATH)

        # Structural proof of persistence: round-trip the exact measured numbers.
        assert B0_PATH.exists()
        reloaded = load_baseline(B0_PATH)
        assert {g.gate_name for g in reloaded.gates} == {
            "layer_2_in_sample_permutation",
            "layer_3_consistency_ttest",
            "layer_4_wf_permutation_composite",
        }
        assert len(reloaded.unmeasured_gates) == 2
        assert len(reloaded.granularity) == 4

        any_excludes_alpha = any(g.verdict == "MISCALIBRATED" for g in artifact.gates)
        headline = (
            "\nB0 HEADLINE (premise check: does at least one measured gate's CP interval "
            f"EXCLUDE alpha={_ALPHA}? -> {any_excludes_alpha})\n"
            + "\n".join(
                f"  {g.gate_name}: level={g.measured_level:.4f} (n_reject={g.n_reject}/{g.n_sim}), "
                f"CP[0.999]=({g.ci_lower:.4f}, {g.ci_upper:.4f}), verdict={g.verdict}"
                for g in artifact.gates
            )
            + f"\n  unmeasured: {[u.gate_name for u in artifact.unmeasured_gates]}"
            + "\n  granularity: "
            + ", ".join(
                f"{g.window_bars}b={g.distinct_count}/99 (resolves_alpha={g.resolves_alpha})"
                for g in granularity_results
            )
            + f"\n  wall-clock: L2={l2_elapsed:.1f}s, L3+L4={l3_l4_elapsed:.1f}s, granularity={granularity_elapsed:.1f}s"
        )
        print(headline)
