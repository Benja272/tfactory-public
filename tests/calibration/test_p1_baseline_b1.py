"""P1 baseline B1 — the causal-engine "after" record (SC10).

Re-runs the EXACT B0 study (see ``tests/calibration/test_p0_baseline_b0.py``'s
module docstring, which documents that this study config is inherited
byte-identically) on the post-D1 causal engine, and persists
``tests/calibration/baselines/B1.json`` with
``engine_contract_id="contract_a_v1"``. Every later phase compares against
B1, never B0 (SC10) — this module also emits ``compare_baselines(B0, B1)``
as the isolated, attributable cost of the lookahead fix.

Nothing in this file diverges from ``test_p0_baseline_b0.py`` except:
  - the persisted ``engine_contract_id``
  - the output path (``B1.json``)
  - the recorded git SHA
  - the headline printed at the end, which also loads B0 and reports the delta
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
    compare_baselines,
    load_baseline,
    save_baseline,
)
from src.simulation.calibration.granularity import measure_granularity
from src.simulation.calibration.null_generators import N1IIDGaussian

pytestmark = pytest.mark.calibration_deep

B0_PATH = Path(__file__).parent / "baselines" / "B0.json"
B1_PATH = Path(__file__).parent / "baselines" / "B1.json"
GIT_SHA = "38fc154c6a963b81a6f67e219b15b98bc8eac147"  # HEAD at the time this baseline was recorded

_GRID_PARAM_GRID = {"fast_window": [3, 5], "slow_window": [10, 15]}
_ALPHA = 0.05
_MASTER_SEED = 2026_08_18

# Honest tier label: this study is NOT src.simulation.calibration.tiers.CALIBRATION_DEEP
# (see test_p0_baseline_b0.py's module docstring). Inherited byte-identically from B0
# so B0 vs B1 is a valid comparison at matched resample and replicate counts.
_STUDY_TIER = "b0_baseline_study"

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
    return create_ohlc_data(df, symbol="CAL_B1", timeframe="1d", log_space=True)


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


class TestP1BaselineB1:
    """B1: measure Layers 2, 3 and 4's empirical level on the CAUSAL (contract_a_v1)
    engine, at the exact B0 study config, and emit the B0->B1 delta — the isolated
    cost of the Contract A execution-timing fix (registry item 10)."""

    def test_b1_gates_are_measured_and_persisted_and_delta_is_reported(self):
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
            "layer_3_consistency_ttest", l3_recommendations, _L3_L4_GATE_SEED, 100, None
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
            engine_contract_id="contract_a_v1",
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
        save_baseline(artifact, B1_PATH)

        # Structural proof of persistence: round-trip the exact measured numbers.
        assert B1_PATH.exists()
        reloaded = load_baseline(B1_PATH)
        assert reloaded.engine_contract_id == "contract_a_v1"
        assert {g.gate_name for g in reloaded.gates} == {
            "layer_2_in_sample_permutation",
            "layer_3_consistency_ttest",
            "layer_4_wf_permutation_composite",
        }
        assert len(reloaded.unmeasured_gates) == 2
        assert len(reloaded.granularity) == 4

        # SC10: compare against B0 — never a bare "after" number on its own.
        assert B0_PATH.exists(), "B0.json must exist (P0) before B1 can report a delta"
        b0 = load_baseline(B0_PATH)
        delta = compare_baselines(b0, artifact)

        headline = (
            "\nB0 -> B1 DELTA (isolated cost of the Contract A execution-timing fix, registry item 10)\n"
            + "\n".join(
                f"  {gd.gate_name}: level_before={gd.level_before:.4f} -> level_after={gd.level_after:.4f} "
                f"(delta={gd.delta:+.4f}, {'toward alpha' if abs(gd.level_after - _ALPHA) < abs(gd.level_before - _ALPHA) else 'AWAY from alpha'})"
                for gd in delta.gate_deltas
            )
            + f"\n  only_in_before={delta.only_in_before}, only_in_after={delta.only_in_after}"
            + "\n  B1 per-gate CP[0.999] intervals: "
            + ", ".join(
                f"{g.gate_name}: level={g.measured_level:.4f} (n_reject={g.n_reject}/{g.n_sim}), "
                f"CP=({g.ci_lower:.4f}, {g.ci_upper:.4f}), verdict={g.verdict}"
                for g in artifact.gates
            )
            + "\n  B1 granularity: "
            + ", ".join(
                f"{g.window_bars}b={g.distinct_count}/99 (resolves_alpha={g.resolves_alpha})"
                for g in granularity_results
            )
            + f"\n  wall-clock: L2={l2_elapsed:.1f}s, L3+L4={l3_l4_elapsed:.1f}s, granularity={granularity_elapsed:.1f}s"
        )
        print(headline)
