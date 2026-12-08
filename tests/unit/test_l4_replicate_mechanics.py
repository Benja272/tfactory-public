"""P4a — Layer 4 walk-forward permutation replicate mechanics. Strict TDD, RED first.

Every test here compares the OBSERVED walk-forward run against its own null
replicates and asserts they were produced by the SAME mechanics. The four
defects this phase removes all break that symmetry in a different place:

* registry item 11 (`DG4`) — replicates got a cold indicator, so their first
  ~lookback bars could not trade while the observed run's could;
* registry item 17 (`DG6`) — the per-period seed was overwritten by a
  period-independent one, so two equal-length windows drew the SAME
  permutation index array;
* registry item 19 (`DG5`) — the permutation basis sat on the FIRST OOS bar,
  so the train->OOS transition was never permuted (and, composed with the P1
  boundary carry, never scored on the null side);
* `DG1`/`DG2`/`F6` — two inline `(n+1)/(B+1)` formulas using the ATTEMPTED
  replicate count, with failed replicates zero-filled into the null.

The fixture runs the REAL Layer 3 first, so the caches under test
(`_optimization_cache`, `_oos_bar_returns_cache`) are exactly what production
writes — no hand-built stand-in that could drift from the producer.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.metrics import calculate_performance_metrics
from src.core.optimization import StrategyOptimizer
from src.core.return_series import ReturnSeriesKind
from src.core.strategies import MovingAverageCrossStrategy
from src.core.validation.base.config_classes import (
    WalkForwardLayerConfig,
    WFPermutationLayerConfig,
    WindowType,
)
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.walk_forward_layer import WalkForwardLayer
from src.core.validation.layers.wf_permutation_layer import WFPermutationLayer
from src.core.validation.results.wf_permutation_results import PooledVerdict, WindowRefusalReason
from src.preprocessing import MetricType, create_ohlc_data
from src.simulation.autocorr_detection import AutocorrLadderDecision, AutocorrTier
from src.simulation.monte_carlo_engine import MonteCarloEngine

LOOKBACK = 20
"""Slow moving-average window — the strategy's indicator lookback in bars."""

OOS_WINDOW_BARS = 60
"""`min_oos_size`; every fold in these fixtures is exactly this long."""


# ---------------------------------------------------------------------------
# Fixture: a real Layer 3 run, so the caches are the producer's own output
# ---------------------------------------------------------------------------


def _make_ohlc_data(n: int, seed: int = 0):
    """Deterministic price-space OHLC. No network."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    close = np.cumprod(1 + rng.normal(0.0002, 0.01, n)) * 100.0
    df = pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.001, n)),
            "High": close * (1 + np.abs(rng.normal(0, 0.002, n))),
            "Low": close * (1 - np.abs(rng.normal(0, 0.002, n))),
            "Close": close,
            "Volume": rng.integers(1000, 10000, n),
        },
        index=dates,
    )
    return create_ohlc_data(df, symbol="TEST", timeframe="1d", log_space=False)


def _run_layer3(n_data: int = 600, seed: int = 0, random_state: int = 7):
    """Run the real WalkForwardLayer and return (context, wf_config).

    `warmup_bars == LOOKBACK` and `min_oos_size == OOS_WINDOW_BARS` give the
    DG4 scenario verbatim: a 60-bar OOS window fed by a 20-bar indicator
    lookback.
    """
    ohlc = _make_ohlc_data(n_data, seed)
    backtester_is = Backtester(commission_type="percentage")
    backtester_oos = Backtester(commission_type="percentage")
    optimizer = StrategyOptimizer(
        strategy_class=MovingAverageCrossStrategy,
        param_grid={"fast_window": [5], "slow_window": [LOOKBACK]},
        backtester=backtester_is,
        objective_metric=MetricType.TOTAL_RETURN,
        random_state=42,
    )
    wf_config = WalkForwardLayerConfig(
        train_size=90,
        step_size=OOS_WINDOW_BARS,
        min_oos_size=OOS_WINDOW_BARS,
        window_type=WindowType.INCREMENTAL,
        warmup_bars=LOOKBACK,
        min_trades_per_oos_period=1,
        cache_oos_bar_returns=True,
        enable_bootstrap_test=False,
        enable_cache=False,
    )
    context = LayerExecutionContext(
        data=ohlc,
        strategy_class=MovingAverageCrossStrategy,
        optimizer=optimizer,
        backtester_insample=backtester_is,
        backtester_oos=backtester_oos,
        strategy_name="MovingAverageCrossStrategy",
        enable_logging=False,
        random_state=random_state,
        # Published exactly as the orchestrator publishes it, BEFORE Layer 3
        # runs: `_optimization_cache` carries neither the warm-up nor the
        # direction flags, so Layer 4 reads the instance itself from here.
        walk_forward_config=wf_config,
    )
    total_rows = len(ohlc.data)
    oos_start = total_rows // 2
    context.data_boundaries = {
        "total_rows": total_rows,
        "insample_start": 0,
        "insample_end": oos_start,
        "oos_start": oos_start,
        "oos_end": total_rows,
    }
    WalkForwardLayer().execute(context=context, config=wf_config)
    return context, wf_config


@pytest.fixture(scope="module")
def l3_context():
    """Three 60-bar folds. Module-scoped: Layer 3 costs ~0.5s."""
    context, _ = _run_layer3(n_data=600)
    return context


@pytest.fixture(scope="module")
def l3_context_many_folds():
    """>= 10 folds of 60 OOS bars, for the per-fold boundary assertions (4a.4)."""
    context, _ = _run_layer3(n_data=1600, seed=3)
    return context


def _artifacts(context):
    layer = WFPermutationLayer()
    return layer.build_window_artifacts(context)


def _run_layer4(context, **overrides):
    config = WFPermutationLayerConfig(
        n_permutations=overrides.pop("n_permutations", 8),
        metric=overrides.pop("metric", MetricType.TOTAL_RETURN),
        enable_cache=False,
        **overrides,
    )
    layer = WFPermutationLayer()
    # `BaseValidationLayer.execute` memoizes by layer name alone, so a second
    # run against the same context would replay the first config's result.
    context.get_memory_cache().pop(layer.cache_key, None)
    return layer.execute(context=context, config=config), config


# ---------------------------------------------------------------------------
# 4a.5 — OOSWindowArtifact replaces the internal per-period dicts
# ---------------------------------------------------------------------------


class TestOOSWindowArtifact:
    def test_artifact_is_frozen_and_carries_the_designed_fields(self, l3_context):
        from src.core.validation.results.wf_permutation_results import OOSWindowArtifact

        artifacts = _artifacts(l3_context)
        assert artifacts, "Layer 3 produced no windows — fixture is broken"
        art = artifacts[0]
        assert isinstance(art, OOSWindowArtifact)
        for field in (
            "period",
            "train_start",
            "train_end",
            "oos_start",
            "oos_end",
            "warmup_bars",
            "best_params",
            "allow_long",
            "allow_short",
            "observed_bar_returns",
        ):
            assert hasattr(art, field), f"OOSWindowArtifact is missing {field!r}"
        with pytest.raises(Exception):
            art.period = 99  # frozen

    def test_observed_bar_returns_is_the_layer3_all_bars_cache_including_the_boundary(self, l3_context):
        """`observed_bar_returns` is ALL_BARS and includes the boundary bar.

        Layer 3 caches `net_bar_returns(0)[1:]` — the scored window
        `[oos_start, oos_end)` WITH bar `oos_start` recovered by the P1
        boundary carry. The artifact must be that exact array, not a
        recomputation and not the PER_TRADE series.
        """
        cache = l3_context.get_memory_cache()["_oos_bar_returns_cache"]
        for art in _artifacts(l3_context):
            cached = np.asarray(cache[art.period - 1], dtype=np.float64)
            np.testing.assert_array_equal(art.observed_bar_returns, cached)
            assert len(art.observed_bar_returns) == art.oos_size, (
                f"period {art.period}: expected {art.oos_size} ALL_BARS returns "
                f"(boundary bar carried), got {len(art.observed_bar_returns)}"
            )

    def test_warmup_and_direction_flags_come_from_the_layer3_config(self, l3_context):
        for art in _artifacts(l3_context):
            assert art.warmup_bars == min(art.oos_start, LOOKBACK)
            assert art.allow_long is True
            assert art.allow_short is False


# ---------------------------------------------------------------------------
# 4a.1 / 4a.2 / 4a.8 — warm-up symmetry (DG4)
# ---------------------------------------------------------------------------


class TestWarmupSymmetry:
    def test_null_replicate_scores_exactly_the_same_bars_as_the_observed_run(self, l3_context):
        """DG4 "Warm-up symmetry": same 60 scored bars, no NaN-dead prefix."""
        layer = WFPermutationLayer()
        oos_data = l3_context.get_oos_data()
        backtester = layer.private_backtester(l3_context)
        engine = MonteCarloEngine(use_gpu=False)

        for art in _artifacts(l3_context):
            observed = layer.score_frame(
                l3_context.strategy_class, art, layer.observed_frame(oos_data, art), backtester
            )
            np.testing.assert_allclose(observed, art.observed_bar_returns, atol=1e-12)
            for perm_idx in range(3):
                frame = layer.replicate_frame(
                    oos_data,
                    art,
                    engine,
                    period_idx=art.period - 1,
                    perm_idx=perm_idx,
                    random_state=l3_context.random_state,
                )
                null = layer.score_frame(l3_context.strategy_class, art, frame, backtester)
                assert len(null) == len(observed) == art.oos_size, (
                    f"period {art.period} replicate {perm_idx}: null scored {len(null)} bars, "
                    f"observed scored {len(observed)}, window is {art.oos_size} bars"
                )
                assert np.all(np.isfinite(null)), "a scored null bar return must never be NaN"

    def test_null_replicate_can_trade_inside_the_indicator_lookback(self, l3_context):
        """A cold-started replicate cannot hold a position in its first
        `LOOKBACK` scored bars; a warm one can. Across replicates, at least one
        must be non-flat there, or the warm-up is not reaching the indicator.
        """
        layer = WFPermutationLayer()
        oos_data = l3_context.get_oos_data()
        backtester = layer.private_backtester(l3_context)
        engine = MonteCarloEngine(use_gpu=False)
        art = _artifacts(l3_context)[0]

        traded_early = 0
        for perm_idx in range(8):
            frame = layer.replicate_frame(
                oos_data,
                art,
                engine,
                period_idx=art.period - 1,
                perm_idx=perm_idx,
                random_state=l3_context.random_state,
            )
            null = layer.score_frame(l3_context.strategy_class, art, frame, backtester)
            if np.any(null[:LOOKBACK] != 0.0):
                traded_early += 1
        assert traded_early > 0, (
            "no replicate held a position within its first 20 scored bars — the "
            "indicator is starting cold, i.e. warm-up bars are not prepended"
        )

    def test_warmup_bars_are_real_and_unpermuted(self, l3_context):
        """DG4 "Warm-up is context, not evidence": every bar before the
        permutation basis is byte-identical to the real series.
        """
        layer = WFPermutationLayer()
        oos_data = l3_context.get_oos_data()
        engine = MonteCarloEngine(use_gpu=False)
        for art in _artifacts(l3_context):
            observed_frame = layer.observed_frame(oos_data, art)
            frame = layer.replicate_frame(
                oos_data, art, engine, period_idx=art.period - 1, perm_idx=0, random_state=l3_context.random_state
            )
            assert len(frame.data) == len(observed_frame.data)
            n_context = art.warmup_bars  # rows strictly before the basis bar
            pd.testing.assert_frame_equal(
                frame.data.iloc[:n_context], observed_frame.data.iloc[:n_context], check_exact=False, atol=1e-12
            )

    def test_no_warmup_bar_contributes_to_the_score(self, l3_context):
        """The scored series starts at bar `oos_start`, never earlier."""
        layer = WFPermutationLayer()
        oos_data = l3_context.get_oos_data()
        backtester = layer.private_backtester(l3_context)
        index = oos_data.data.index
        for art in _artifacts(l3_context):
            layer.score_frame(l3_context.strategy_class, art, layer.observed_frame(oos_data, art), backtester)
            scored_index = backtester._matrix_cache.aligned_index[-art.oos_size :]
            assert scored_index[0] == index[art.oos_start]
            assert scored_index[-1] == index[art.oos_end - 1]


# ---------------------------------------------------------------------------
# 4a.3 / 4a.6 — independent permutation draws per window (DG6)
# ---------------------------------------------------------------------------


class TestPerWindowSeeding:
    def test_derive_is_a_pure_function_of_root_window_and_replicate(self):
        from src.core.validation.layers.wf_permutation_layer import derive_permutation_seed

        assert derive_permutation_seed(7, 0, 3) == derive_permutation_seed(7, 0, 3)
        assert derive_permutation_seed(7, 0, 3) != derive_permutation_seed(7, 1, 3)
        assert derive_permutation_seed(7, 0, 3) != derive_permutation_seed(7, 0, 4)
        assert derive_permutation_seed(7, 0, 3) != derive_permutation_seed(8, 0, 3)

    def test_derive_does_not_mutate_shared_state(self):
        """The P5 lesson: `SeedSequence.spawn` MUTATES its parent, so a lazily
        spawned seed becomes a function of call ORDER. `derive` must be stateless.
        """
        from src.core.validation.layers.wf_permutation_layer import derive_permutation_seed

        forward = [derive_permutation_seed(7, w, b) for w in range(3) for b in range(4)]
        backward = [derive_permutation_seed(7, w, b) for w in reversed(range(3)) for b in reversed(range(4))]
        assert sorted(forward) == sorted(backward)
        assert len(set(forward)) == len(forward), "derived seeds must be pairwise distinct"

    def test_two_equal_length_windows_draw_different_permutation_index_arrays(self, l3_context):
        """`wf_permutation_layer.py:188`'s per-period seed was overwritten at
        `:199` by `random_state + perm_idx`, so two windows of equal length got
        IDENTICAL index arrays at the same replicate. Recover the arrays from
        the permuted close-relative movements and assert they differ.
        """
        from src.core.validation.layers.wf_permutation_layer import derive_permutation_seed

        artifacts = _artifacts(l3_context)
        assert len({a.oos_size for a in artifacts}) == 1, "fixture windows must be equal length"
        oos_data = l3_context.get_oos_data()
        engine = MonteCarloEngine(use_gpu=False)
        source = oos_data.slice_by_index(artifacts[0].oos_start - 1, artifacts[0].oos_end)
        original = source.to_log_space().compute_relative_movements()["close"]

        def indices_for(period_idx: int, perm_idx: int) -> np.ndarray:
            seed = derive_permutation_seed(l3_context.random_state, period_idx, perm_idx)
            permuted = engine.generate_permutation_batch(source, 1, seed=seed)[0]
            moved = permuted.to_log_space().compute_relative_movements()["close"]
            return np.argsort(np.argsort(moved)) - np.argsort(np.argsort(original))

        first = indices_for(0, 3)
        second = indices_for(1, 3)
        assert not np.array_equal(first, second), (
            "two equal-length windows produced the SAME permutation at replicate 3"
        )
        np.testing.assert_array_equal(first, indices_for(0, 3), err_msg="same (root, window, b) must replay exactly")

    def test_the_layer_seeds_every_window_replicate_pair_distinctly(self, l3_context_many_folds, monkeypatch):
        import src.core.validation.layers.wf_permutation_layer as module

        seen = []
        original = module.derive_permutation_seed

        def spy(random_state, period_idx, perm_idx):
            seen.append((period_idx, perm_idx))
            return original(random_state, period_idx, perm_idx)

        monkeypatch.setattr(module, "derive_permutation_seed", spy)
        _run_layer4(l3_context_many_folds, n_permutations=4)
        assert seen, "the layer never derived a per-(window, replicate) seed"
        assert len(seen) == len(set(seen)), "a (window, replicate) pair was seeded twice"
        assert len({w for w, _ in seen}) > 1, "seeds did not vary across windows"


# ---------------------------------------------------------------------------
# 4a.4 / 4a.7 — permutation basis at the last training bar (DG5)
# ---------------------------------------------------------------------------


class TestPermutationBasis:
    def test_basis_bar_is_unpermuted_and_the_first_oos_bar_is_permuted(self, l3_context):
        layer = WFPermutationLayer()
        oos_data = l3_context.get_oos_data()
        engine = MonteCarloEngine(use_gpu=False)
        for art in _artifacts(l3_context):
            assert art.has_boundary_carry, "fixture windows must all carry the boundary"
            observed_frame = layer.observed_frame(oos_data, art)
            frame = layer.replicate_frame(
                oos_data, art, engine, period_idx=art.period - 1, perm_idx=0, random_state=l3_context.random_state
            )
            basis_row = art.warmup_bars  # position of bar oos_start-1 inside the frame
            pd.testing.assert_series_equal(
                frame.data.iloc[basis_row], observed_frame.data.iloc[basis_row], check_exact=False, atol=1e-12
            )
            assert not np.allclose(
                frame.data.iloc[basis_row + 1][["Open", "High", "Low", "Close"]].to_numpy(dtype=float),
                observed_frame.data.iloc[basis_row + 1][["Open", "High", "Low", "Close"]].to_numpy(dtype=float),
            ), (
                f"period {art.period}: bar oos_start is IDENTICAL to the real bar — the "
                "permutation basis is still sitting on the first OOS bar, so the "
                "train->OOS transition is never permuted"
            )

    def test_the_transition_bar_is_scored_in_every_fold_on_both_sides(self, l3_context_many_folds):
        """`DG5`: across >= 10 folds, bar `oos_start` carries a scored return on
        the observed AND the null side (length `oos_size`, not `oos_size - 1`).
        """
        context = l3_context_many_folds
        layer = WFPermutationLayer()
        oos_data = context.get_oos_data()
        backtester = layer.private_backtester(context)
        engine = MonteCarloEngine(use_gpu=False)
        artifacts = _artifacts(context)
        assert len(artifacts) >= 10, f"need >= 10 folds, fixture produced {len(artifacts)}"
        for art in artifacts:
            observed = layer.score_frame(context.strategy_class, art, layer.observed_frame(oos_data, art), backtester)
            assert len(observed) == art.oos_size
            frame = layer.replicate_frame(
                oos_data, art, engine, period_idx=art.period - 1, perm_idx=1, random_state=context.random_state
            )
            null = layer.score_frame(context.strategy_class, art, frame, backtester)
            assert len(null) == art.oos_size, (
                f"period {art.period}: null scored {len(null)} bars but the observed "
                f"run scored {art.oos_size} — the boundary bar is missing on the null side"
            )


# ---------------------------------------------------------------------------
# 4a.9 / 4a.10a — resampling_p_value everywhere, failures excluded (DG1/DG2/F6)
# ---------------------------------------------------------------------------


class TestFailedReplicatesAreExcludedNotFilled:
    """P4b rerouted these: the per-window p-value they were written against is
    deleted, but the CLAIM they assert — a failed replicate is excluded from
    both the comparison and the denominator, never filled with 0.0 — now lives
    on the pooled series, which is where the denominator that matters is."""

    def test_a_failed_replicate_is_carried_as_non_finite_not_as_zero(self, l3_context, monkeypatch):
        """DG2: the window's contribution array must show the loss.

        Zero-filling a failed replicate invents a null draw at exactly "no
        return", which is close to the centre of the pooled null and therefore
        pulls the whole distribution toward the observation.
        """
        original = WFPermutationLayer.score_frame
        n_fail = 3
        seen: dict = {}

        def failing(strategy_class, artifact, window, backtester):
            # The first call per window is the OBSERVED run; fail the next `n_fail`.
            seen[artifact.period] = seen.get(artifact.period, 0) + 1
            if 1 < seen[artifact.period] <= n_fail + 1:
                raise RuntimeError("synthetic replicate failure")
            return original(strategy_class, artifact, window, backtester)

        monkeypatch.setattr(WFPermutationLayer, "score_frame", staticmethod(failing))
        B = 10
        result, _ = _run_layer4(l3_context, n_permutations=B)
        pooled_windows = [w for w in result.window_results if w.refusal_reason is None]
        assert pooled_windows, "no window reached the pooled stream"
        for window in pooled_windows:
            contributions = np.asarray(window.null_total_returns, dtype=np.float64)
            assert len(contributions) == B, "every ATTEMPTED replicate must have an entry"
            assert int(np.sum(~np.isfinite(contributions))) == n_fail
            assert not np.any(contributions[~np.isfinite(contributions)] == 0.0)
            assert window.failed_replicates == n_fail

    def test_the_pooled_denominator_uses_the_valid_count(self, l3_context, monkeypatch):
        """F6/DG1: `p = (n_better + 1) / (n_valid + 1)`, and `p_min` RISES.

        Measured through the real pooled path rather than a hand-built dict:
        one failing window at replicate index b voids pooled replicate b, and
        the denominator has to follow.
        """
        original = WFPermutationLayer.score_frame
        n_fail = 3
        seen: dict = {}

        def failing(strategy_class, artifact, window, backtester):
            seen[artifact.period] = seen.get(artifact.period, 0) + 1
            if artifact.period == 1 and 1 < seen[artifact.period] <= n_fail + 1:
                raise RuntimeError("synthetic replicate failure")
            return original(strategy_class, artifact, window, backtester)

        monkeypatch.setattr(WFPermutationLayer, "score_frame", staticmethod(failing))
        B = 10
        result, config = _run_layer4(l3_context, n_permutations=B, alpha=0.5)
        verdict = result.pooled_verdict
        nulls = np.asarray(result.pooled_analysis.null_statistics, dtype=np.float64)

        assert int(np.sum(~np.isfinite(nulls))) == n_fail, (
            "one window's failed replicate must void the whole pooled replicate — the pooled "
            "statistic is a sum across windows"
        )
        n_valid = B - n_fail
        assert verdict.n_valid_replicates == n_valid
        assert verdict.n_attempted_replicates == B
        n_above = int(np.sum(nulls[np.isfinite(nulls)] >= verdict.observed_statistic))
        assert verdict.p_value == pytest.approx((n_above + 1) / (n_valid + 1), abs=1e-12)
        assert verdict.p_min == pytest.approx(1.0 / (n_valid + 1), abs=1e-12)
        assert verdict.p_min > 1.0 / (B + 1), "p_min must RISE when replicates fail"
        assert config.alpha == 0.5, "alpha is raised so the granularity guard does not pre-empt this measurement"

    def test_every_window_presents_one_entry_per_attempted_replicate(self, l3_context):
        """The invariant that replaced the length check `_compute_pooled_analysis`
        used to enforce.

        Pooling sums windows position by position, so a short array would
        silently pair replicate `b` of one window with replicate `b+1` of
        another. The arrays are allocated at `n_attempted` and written by index,
        which makes the mismatch unrepresentable rather than merely detected.
        """
        B = 7
        result, _ = _run_layer4(l3_context, n_permutations=B)
        for window in result.window_results:
            assert len(window.null_total_returns) == B
            assert len(window.null_statistics) == B
        pooled = WFPermutationLayer.pooled_null_statistics(result.window_results)
        assert len(pooled) == B


# ---------------------------------------------------------------------------
# 4a.10 — C2 compliance and the ALL_BARS series convention
# ---------------------------------------------------------------------------


class TestSeriesConventions:
    def test_result_declares_all_bars(self, l3_context):
        result, _ = _run_layer4(l3_context, n_permutations=4)
        assert result.series_kind is ReturnSeriesKind.ALL_BARS
        for period in result.permutation_results:
            assert period["series_kind"] is ReturnSeriesKind.ALL_BARS

    def test_observed_statistic_comes_from_the_bar_cache_not_the_trade_cache(self, l3_context):
        """C2/registry item 20: L4 scores ALL_BARS. The PER_TRADE value it used
        to report is a DIFFERENT number, so this is not a vacuous assertion.
        """
        cache = l3_context.get_memory_cache()
        result, config = _run_layer4(l3_context, n_permutations=4, metric=MetricType.TOTAL_RETURN)
        differed = 0
        for period in result.permutation_results:
            idx = period["period"] - 1
            bars = np.asarray(cache["_oos_bar_returns_cache"][idx], dtype=np.float64)
            trades = np.asarray(cache["_oos_trade_returns_cache"][idx], dtype=np.float64)
            expected = calculate_performance_metrics(bars, config.metric, "log")
            assert period["original_oos_performance"] == pytest.approx(expected, abs=1e-12)
            if len(trades) and not np.isclose(float(np.sum(bars)), float(np.sum(trades)), atol=1e-9):
                differed += 1
        assert differed > 0, "ALL_BARS and PER_TRADE agreed everywhere — pick a fixture where they differ"

    def test_the_shared_oos_backtester_is_not_clobbered(self):
        """P5's `_matrix_cache` lesson: replicate scoring runs on a PRIVATE
        Backtester, so the pipeline's own cached run survives the layer.

        This runs its OWN Layer 3 rather than reusing the module fixture: the
        guard is only meaningful against a backtester no earlier Layer 4 call
        has already overwritten.
        """
        context, _ = _run_layer3(n_data=600)
        before = context.backtester_oos.net_bar_returns(0).copy()
        _run_layer4(context, n_permutations=4)
        np.testing.assert_array_equal(context.backtester_oos.net_bar_returns(0), before)


# ---------------------------------------------------------------------------
# 4a.10b — autocorrelation pre-flight ladder wired into the L4 null (DG8)
# ---------------------------------------------------------------------------


class TestAutocorrelationLadder:
    def test_every_window_records_a_typed_ladder_decision(self, l3_context):
        result, _ = _run_layer4(l3_context, n_permutations=4)
        assert result.permutation_results, "the layer produced no window results"
        for period in result.permutation_results:
            assert isinstance(period["autocorr_decision"], AutocorrLadderDecision)
            assert isinstance(period["window_result"].autocorr_decision, AutocorrLadderDecision)

    def test_the_decision_is_passed_to_the_permutation_generator(self, l3_context_many_folds, monkeypatch):
        captured = []
        original = MonteCarloEngine.generate_permutation_batch

        def spy(self, *args, **kwargs):
            captured.append(kwargs.get("autocorr_decision"))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(MonteCarloEngine, "generate_permutation_batch", spy)
        _run_layer4(l3_context_many_folds, n_permutations=4)
        assert captured, "generate_permutation_batch was never called"
        assert all(isinstance(d, AutocorrLadderDecision) for d in captured), (
            "the ladder decision was not forwarded to the permutation generator"
        )
        assert all(d.tier is not AutocorrTier.NOT_VALIDATABLE for d in captured), (
            "a NOT_VALIDATABLE window was still permuted — an illegal test was run"
        )

    def test_not_validatable_window_degrades_typed_without_a_p_value(self, l3_context):
        """The fixture contains a window whose in-market series is below the
        Ljung-Box testable minimum. It must yield NO p-value, not a fabricated one.
        """
        result, _ = _run_layer4(l3_context, n_permutations=4)
        degraded = [
            p for p in result.permutation_results if p["autocorr_decision"].tier is AutocorrTier.NOT_VALIDATABLE
        ]
        assert degraded, "fixture no longer contains a NOT_VALIDATABLE window"
        for period in degraded:
            # P4b: no per-window p-value exists to withhold. The refusal now
            # keeps the window OUT of the pooled stream, which is the stronger
            # statement — an illegal null contributes nothing at all rather
            # than contributing a suppressed number.
            assert period["refusal_reason"] is WindowRefusalReason.AUTOCORRELATION_PREFLIGHT
            assert period["n_valid_permutations"] == 0
        pooled_periods = {p["period"] for p in result.permutation_results if p["refusal_reason"] is None}
        assert not ({p["period"] for p in degraded} & pooled_periods)
        assert result.pooled_verdict.n_windows_refused == len(degraded)


# ---------------------------------------------------------------------------
# 4a.11 — cache token
# ---------------------------------------------------------------------------


def test_p4a_algo_token_is_registered():
    from src.core.cache.algo_registry import registered_tokens

    tokens = {t.name: t.version for t in registered_tokens()}
    # v3 (P4b): the layer answers with ONE pooled verdict. Per-window p-values
    # are gone, the composite gate and the FDR branch with them, and the
    # attrition/degeneracy guards moved onto the pooled replicate series. A v2
    # cache entry replays verdicts this code cannot reconstruct.
    #
    # v4 (judge round 1): a window whose DISPLAY metric is undefined now STAYS
    # in the pooled stream instead of being dropped, so which windows the pool
    # contains — and therefore the statistic, the null and the verdict — differ
    # for unchanged inputs.
    assert tokens.get("l4_replicate_mechanics") == "v5"


# ---------------------------------------------------------------------------
# Window record coverage
#
# P4b DELETED `TestCorrectedPValueAlignment`'s other three tests along with
# their subject. Those tests asserted that each window's multiplicity-corrected
# p-value travelled on its own record instead of being indexed positionally out
# of the aggregate's list — a real defect, correctly fixed in P4a round 1, and
# now unrepresentable: there is no per-window p-value to correct, no FDR-BH
# family, and no aggregate list to index into. Only the length invariant below
# survives, because "one record per artifact, whatever tier it landed in" is
# still a property of the layer.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def l4_result_with_a_refused_window(l3_context_many_folds):
    """One Layer 4 run over a fixture that MIXES ladder tiers."""
    result, _ = _run_layer4(l3_context_many_folds, n_permutations=8)
    return result


class TestWindowRecordCoverage:
    def test_every_artifact_produces_exactly_one_window_record(
        self, l4_result_with_a_refused_window, l3_context_many_folds
    ):
        """Length invariant: the record list covers the windows one-for-one no
        matter which ladder tier each of them landed in.
        """
        artifacts = _artifacts(l3_context_many_folds)
        records = l4_result_with_a_refused_window.permutation_results
        assert [r["period"] for r in records] == [a.period for a in artifacts]
        assert len({r["autocorr_tier"] for r in records}) > 1, "fixture must mix ladder tiers"


# ---------------------------------------------------------------------------
# Judgment Day round 1 — replicate attrition floor
# ---------------------------------------------------------------------------


def _fail_replicates(monkeypatch, n_fail: int):
    """Make the first `n_fail` REPLICATE scorings of every window raise.

    The first `score_frame` call per window is the observed replay, which must
    keep working — only the replicates after it fail.
    """
    original = WFPermutationLayer.score_frame
    seen: dict = {}

    def failing(strategy_class, artifact, window, backtester):
        seen[artifact.period] = seen.get(artifact.period, 0) + 1
        if 1 < seen[artifact.period] <= n_fail + 1:
            raise RuntimeError("synthetic replicate failure")
        return original(strategy_class, artifact, window, backtester)

    monkeypatch.setattr(WFPermutationLayer, "score_frame", staticmethod(failing))


class TestReplicateAttritionGuard:
    def test_the_floor_matches_the_layer_2_analog(self):
        from src.core.validation.layers.permutation_layer import MAX_INVALID_PERMUTATION_FRACTION
        from src.core.validation.layers.wf_permutation_layer import MAX_INVALID_REPLICATE_FRACTION

        assert MAX_INVALID_REPLICATE_FRACTION == MAX_INVALID_PERMUTATION_FRACTION

    def test_below_the_valid_floor_the_POOLED_verdict_reports_no_p_value(self, l3_context, monkeypatch):
        """8 of 10 replicates failing leaves a pooled null of 2 draws.

        P4b moved this guard onto the pooled series — the series the verdict is
        computed from. Reporting a confident p-value off two draws is worse
        than reporting none.
        """
        from src.core.validation.results.wf_permutation_results import PooledRefusalReason, PooledVerdict

        _fail_replicates(monkeypatch, n_fail=8)
        result, _ = _run_layer4(l3_context, n_permutations=10)
        verdict = result.pooled_verdict

        assert verdict.p_value is None, "a 2-draw pooled null must not produce a p-value"
        assert verdict.verdict is PooledVerdict.NOT_VALIDATABLE
        assert verdict.refusal_reason is PooledRefusalReason.REPLICATE_ATTRITION
        assert verdict.n_valid_replicates == 2

    def test_above_the_floor_the_POOLED_verdict_still_reports_its_p_value(self, l3_context, monkeypatch):
        """3 of 10 failing is attrition the p-value's denominator already
        absorbs — the guard must not fire there.
        """
        _fail_replicates(monkeypatch, n_fail=3)
        # alpha is raised so the granularity degradation (`p_min = 1/8 = 0.125`)
        # does not pre-empt the attrition measurement this test is about.
        result, _ = _run_layer4(l3_context, n_permutations=10, alpha=0.5)
        verdict = result.pooled_verdict
        assert verdict.refusal_reason is None, "the guard fired at an invalid fraction of 0.3"
        assert verdict.p_value is not None
        assert verdict.n_valid_replicates == 7


# ---------------------------------------------------------------------------
# Judgment Day round 1 — aggregate denominators
#
# `TestAggregateDenominators` is DELETED with its subject. It asserted that the
# `{n_significant}/{total}` line counted significant windows and validatable
# windows on the same base; P4b removed the per-window verdict that produced
# the numerator and the composite rule that consumed it, so there is no
# denominator left to get wrong. The pooled verdict's own accounting
# (`n_windows_pooled` + `n_windows_refused` == every window) is asserted in
# `tests/unit/test_pooled_oos_verdict.py`.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Judgment Day round 1 — the no-boundary-carry branch
# ---------------------------------------------------------------------------


class TestNoBoundaryCarryBranch:
    def test_observed_and_null_score_the_same_bars_without_a_carry(self, l3_context):
        """A window with no room for a basis bar (the default case for the
        FIRST walk-forward window) takes the other branch of every frame
        helper, and both sides must still agree.
        """
        layer = WFPermutationLayer()
        oos_data = l3_context.get_oos_data()
        backtester = layer.private_backtester(l3_context)
        engine = MonteCarloEngine(use_gpu=False)

        base = _artifacts(l3_context)[0]
        art = dataclasses.replace(base, warmup_bars=base.oos_start)
        assert not art.has_boundary_carry, "the fixture artifact must exercise the NO-carry branch"

        observed_frame = layer.observed_frame(oos_data, art)
        assert len(observed_frame.data) == art.warmup_bars + art.oos_size, (
            "without a carry the frame is warm-up ++ window, with no basis bar spliced in"
        )
        observed = layer.score_frame(l3_context.strategy_class, art, observed_frame, backtester)

        frame = layer.replicate_frame(oos_data, art, engine, period_idx=0, perm_idx=0, random_state=11)
        assert len(frame.data) == len(observed_frame.data)
        null = layer.score_frame(l3_context.strategy_class, art, frame, backtester)
        assert len(null) == len(observed) == art.oos_size - 1, (
            "with no prior bar to carry, bar oos_start has no decided position and is not scored"
        )
        assert np.all(np.isfinite(null))
        pd.testing.assert_frame_equal(
            frame.data.iloc[: art.warmup_bars],
            observed_frame.data.iloc[: art.warmup_bars],
            check_exact=False,
            atol=1e-12,
        )


# ---------------------------------------------------------------------------
# Judgment Day round 1 — direction of the test, and a deterministic criterion
# ---------------------------------------------------------------------------


class TestLowerIsBetterMetricGuard:
    def test_max_drawdown_as_the_window_metric_is_refused(self, l3_context):
        """Layer 4 tests the UPPER tail. A lower-is-better metric would invert
        the test rather than measure it, so it must raise, not report.
        """
        with pytest.raises(ValueError, match="MAX_DRAWDOWN"):
            _run_layer4(l3_context, n_permutations=4, metric=MetricType.MAX_DRAWDOWN)

    def test_the_pooled_statistic_cannot_be_lower_is_better(self):
        """P4b fixed the pooled statistic, so this is an INVARIANT, not a config
        check: `POOLED_STATISTIC` is TOTAL_RETURN and the layer re-asserts that
        on every run, so changing the constant to a lower-is-better metric
        raises before any p-value is produced rather than silently inverting
        the test.
        """
        from src.core.validation.layers.wf_permutation_layer import LOWER_IS_BETTER_METRICS, WFPermutationLayer
        from src.core.validation.results.wf_permutation_results import POOLED_STATISTIC

        assert POOLED_STATISTIC not in LOWER_IS_BETTER_METRICS
        with pytest.raises(ValueError, match="MAX_DRAWDOWN"):
            WFPermutationLayer._reject_lower_is_better(MetricType.MAX_DRAWDOWN, "POOLED_STATISTIC")


class TestCriterionIsDeterministic:
    def test_every_metric_evaluation_disables_permutation_based_drawdown(self, l3_context, monkeypatch):
        """`calculate_performance_metrics(..., use_permutations=True)` routes
        ROMAD's drawdown through `vince_drawdown_risk`, which draws from the
        UNSEEDED global RNG — the criterion of a seeded permutation test must
        not be a random variable of its own.
        """
        import src.core.validation.layers.wf_permutation_layer as module

        original = module.calculate_performance_metrics
        seen = []

        def spy(returns, metric, return_type, **kwargs):
            seen.append(kwargs.get("use_permutations"))
            return original(returns, metric, return_type, **kwargs)

        monkeypatch.setattr(module, "calculate_performance_metrics", spy)
        _run_layer4(l3_context, n_permutations=4, metric=MetricType.ROMAD)
        assert seen, "the layer never evaluated its metric"
        assert all(flag is False for flag in seen), "a metric evaluation still allowed the Monte Carlo drawdown path"


class TestReplicateFailureScope:
    def test_a_structural_alignment_bug_is_not_swallowed_as_a_failed_replicate(self, l3_context, monkeypatch):
        """`except Exception` around the replicate loop counted Layer 4's own
        window-slicing invariant violation as "one more failed replicate".
        """
        from src.core.validation.layers.wf_permutation_layer import ReplicateAlignmentError

        original = WFPermutationLayer.score_frame
        seen: dict = {}

        def failing(strategy_class, artifact, window, backtester):
            seen[artifact.period] = seen.get(artifact.period, 0) + 1
            if seen[artifact.period] > 1:
                raise ReplicateAlignmentError("synthetic alignment invariant violation")
            return original(strategy_class, artifact, window, backtester)

        monkeypatch.setattr(WFPermutationLayer, "score_frame", staticmethod(failing))
        with pytest.raises(ReplicateAlignmentError):
            _run_layer4(l3_context, n_permutations=4)


# ---------------------------------------------------------------------------
# Judgment Day round 1 — walk_forward_config is a real typed context field
# ---------------------------------------------------------------------------


def _bare_context(**kwargs) -> LayerExecutionContext:
    ohlc = _make_ohlc_data(120)
    backtester = Backtester(commission_type="percentage")
    return LayerExecutionContext(
        data=ohlc,
        strategy_class=MovingAverageCrossStrategy,
        optimizer=StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid={"fast_window": [5], "slow_window": [LOOKBACK]},
            backtester=backtester,
            objective_metric=MetricType.TOTAL_RETURN,
        ),
        backtester_insample=backtester,
        backtester_oos=backtester,
        enable_logging=False,
        **kwargs,
    )


class _RecordingLayer:
    """Stand-in for a real layer: the orchestrator wiring is what is under test."""

    def __init__(self, name: str):
        self.layer_name = name
        self.seen_config = None

    def execute(self, context, config=None, **layer_params):
        self.seen_config = config
        return "executed"

    def _estimate_computation_time(self) -> float:
        return 0.0


class TestWalkForwardConfigIsATypedContextField:
    def test_the_context_declares_the_field_and_defaults_it_to_none(self):
        assert "walk_forward_config" in LayerExecutionContext.__dataclass_fields__, (
            "walk_forward_config is still a dynamically attached attribute, not a field"
        )
        assert _bare_context().walk_forward_config is None

    def test_the_field_is_settable_through_the_constructor(self):
        config = WalkForwardLayerConfig(warmup_bars=17)
        assert _bare_context(walk_forward_config=config).walk_forward_config is config

    def test_layer4_resolves_the_carried_config_and_rejects_a_foreign_type(self):
        config = WalkForwardLayerConfig(warmup_bars=17)
        context = _bare_context(walk_forward_config=config)
        assert WFPermutationLayer._resolve_walk_forward_config(context) is config

        context.walk_forward_config = "not a config"
        with pytest.raises(TypeError, match="WalkForwardLayerConfig"):
            WFPermutationLayer._resolve_walk_forward_config(context)

    def test_a_non_default_warmup_survives_into_layer4(self):
        """The bridge had no writer, so Layer 4 always rebuilt the DEFAULT
        `WalkForwardLayerConfig` (`warmup_bars=250`) and any supported Layer 3
        override made the symmetry check abort the layer.
        """
        context, wf_config = _run_layer3(n_data=600)
        assert wf_config.warmup_bars != WalkForwardLayerConfig().warmup_bars, (
            "the fixture must run Layer 3 with a NON-default warm-up"
        )
        assert context.walk_forward_config is wf_config
        for artifact in _artifacts(context):
            assert artifact.warmup_bars == min(artifact.oos_start, wf_config.warmup_bars)


class TestOrchestratorPublishesTheLayer3Config:
    def _orchestrator(self):
        from src.core.validation.orchestrator import ValidationOrchestrator

        ohlc = _make_ohlc_data(200)
        backtester = Backtester(commission_type="percentage")
        orchestrator = ValidationOrchestrator(
            data=ohlc,
            strategy_class=MovingAverageCrossStrategy,
            optimizer=StrategyOptimizer(
                strategy_class=MovingAverageCrossStrategy,
                param_grid={"fast_window": [5], "slow_window": [LOOKBACK]},
                backtester=backtester,
                objective_metric=MetricType.TOTAL_RETURN,
            ),
            enable_persistent_cache=False,
            random_state=3,
        )
        orchestrator.layers = {n: _RecordingLayer(f"Layer {n}") for n in range(1, 7)}
        return orchestrator

    def test_an_explicit_layer_3_config_lands_on_the_context(self):
        orchestrator = self._orchestrator()
        config = WalkForwardLayerConfig(warmup_bars=17, min_trades_per_oos_period=4)
        orchestrator._execute_single_layer(3, config=config)
        assert orchestrator.context.walk_forward_config is config

    def test_a_default_layer_3_run_publishes_the_instance_it_actually_used(self):
        orchestrator = self._orchestrator()
        orchestrator._execute_single_layer(3)
        published = orchestrator.context.walk_forward_config
        assert isinstance(published, WalkForwardLayerConfig)
        assert published is orchestrator.layers[3].seen_config, (
            "the context must carry the very instance Layer 3 ran with, not a second default"
        )

    def test_running_another_layer_does_not_publish_a_walk_forward_config(self):
        orchestrator = self._orchestrator()
        orchestrator._execute_single_layer(2, config=None)
        assert orchestrator.context.walk_forward_config is None


# ---------------------------------------------------------------------------
# Judgment Day round 2 — the Phase 4 report survives a refused window
# ---------------------------------------------------------------------------


class TestPhase4ReportSurvivesARefusedWindow:
    def test_the_report_is_written_end_to_end_when_a_window_is_refused(self, l4_result_with_a_refused_window, tmp_path):
        """A refused window used to reach the chart builders as `p_value=None`:
        the bar chart's axis-range `max()` compared None against a float, and
        the scatter compared `None < alpha`. `_generate_phase_report` swallows
        the exception, so the run lost its Phase 4 report without failing.

        P4b removed the p-value that was None; the refusal itself survives, and
        so does the requirement that the HTML name it rather than drop it.
        """
        from src.visualization.generators.phase_generators.wf_permutation_report_generator import (
            REFUSED_LABEL,
            WFPermutationReportGenerator,
        )

        records = l4_result_with_a_refused_window.permutation_results
        assert any(r["refusal_reason"] is not None for r in records), "fixture no longer contains a refused window"

        generated = WFPermutationReportGenerator().generate_phase_report(
            wf_permutation_results=l4_result_with_a_refused_window,
            output_path=tmp_path / "phase4_wf_permutation.html",
            strategy_info={"name": "TestStrategy", "description": "", "parameters": {}},
        )

        assert generated.exists(), "no Phase 4 HTML was produced for a run containing a refused window"
        html = generated.read_text(encoding="utf-8")
        assert len(html) > 0
        assert REFUSED_LABEL in html, (
            "the refused window was dropped silently — it must be rendered as its own labelled category"
        )

    def test_the_layer_publishes_the_report_path_on_a_run_with_a_refused_window(self, l3_context_many_folds, tmp_path):
        """The layer's own report hook, not just the generator: `_generate_phase_report`
        catches every exception, so a crash there shows up ONLY as a missing path.
        """
        context = l3_context_many_folds
        original_output_dir = context.output_dir
        original_flag = context.enable_phase_reports
        context.output_dir = tmp_path
        context.enable_phase_reports = True
        try:
            result, _ = _run_layer4(context, n_permutations=4)
        finally:
            context.output_dir = original_output_dir
            context.enable_phase_reports = original_flag

        assert any(r["refusal_reason"] is not None for r in result.permutation_results), (
            "fixture no longer contains a refused window"
        )
        assert result.detailed_report_path is not None, "Phase 4 report generation failed and was swallowed"
        assert Path(result.detailed_report_path).exists()


# ---------------------------------------------------------------------------
# Judgment Day round 2 — ROMAD_CAR is not a reproducible Layer 4 criterion
# ---------------------------------------------------------------------------


class TestRomadCarIsRefused:
    def test_romad_car_as_the_window_metric_is_refused(self, l3_context):
        """`calculate_performance_metrics` is the one dispatcher branch that does
        NOT forward `use_permutations` to its metric, so a ROMAD_CAR criterion
        re-enters the UNSEEDED Vince Monte Carlo: the p-value is not reproducible
        from the layer's seed. The Monkey layer already refuses it (P5); Layer 4
        accepted it unguarded.
        """
        with pytest.raises(ValueError, match="romad_car"):
            _run_layer4(l3_context, n_permutations=4, metric=MetricType.ROMAD_CAR)

    def test_the_pooled_statistic_cannot_be_unreproducible(self):
        """Same invariant, other guard: `POOLED_STATISTIC` is checked on every
        run, so it can never become a criterion whose value is not reproducible
        from the layer's seed.
        """
        from src.core.validation.layers.wf_permutation_layer import UNREPRODUCIBLE_METRICS, WFPermutationLayer
        from src.core.validation.results.wf_permutation_results import POOLED_STATISTIC

        assert POOLED_STATISTIC not in UNREPRODUCIBLE_METRICS
        with pytest.raises(ValueError, match="romad_car"):
            WFPermutationLayer._reject_unreproducible_metric(MetricType.ROMAD_CAR, "POOLED_STATISTIC")

    def test_the_lower_is_better_guard_does_not_recommend_a_refused_metric(self, l3_context):
        """The MAX_DRAWDOWN refusal prints the metrics that ARE allowed. It
        listed ROMAD_CAR among them while another guard refuses it.
        """
        with pytest.raises(ValueError, match="MAX_DRAWDOWN") as excinfo:
            _run_layer4(l3_context, n_permutations=4, metric=MetricType.MAX_DRAWDOWN)
        assert "ROMAD_CAR" not in str(excinfo.value), (
            "the guard recommends ROMAD_CAR, which the unreproducible-criterion guard refuses"
        )


# ---------------------------------------------------------------------------
# Judgment Day round 2 — the rejection rule is p <= alpha
# ---------------------------------------------------------------------------


class TestRejectionRuleIsInclusive:
    def test_a_pooled_verdict_whose_p_value_equals_alpha_is_a_rejection(self, l3_context):
        """`(b+1)/(B+1)` is a lattice, and `tiers.py` only guarantees an EXACT
        attained level when `alpha*(B+1)` is an integer — i.e. when the p-value
        that lands exactly ON alpha rejects. Under the strict rule B=999 attains
        0.049, not 0.05, and the calibration study (which counts `<=`) was
        describing a rule the layer did not ship.

        Rerouted from the per-window verdict P4b deleted onto the pooled one,
        which is now the only place the rule is applied.
        """
        # First run only measures WHERE the observation lands on the lattice.
        probe, _ = _run_layer4(l3_context, n_permutations=19, alpha=0.9)
        attained = probe.pooled_verdict.p_value
        assert attained is not None, "fixture produced no pooled p-value"

        # Re-run the REAL layer with alpha set exactly ON that lattice point.
        on_alpha, _ = _run_layer4(l3_context, n_permutations=19, alpha=attained)
        assert on_alpha.pooled_verdict.p_value == pytest.approx(attained, abs=1e-15), (
            "the two runs drew different nulls — the seed derivation is not reproducible"
        )
        assert on_alpha.pooled_verdict.verdict is PooledVerdict.PASS, (
            f"p == alpha ({attained}) was not counted as a rejection — the attained level is below nominal"
        )

        below_alpha, _ = _run_layer4(l3_context, n_permutations=19, alpha=attained - 1e-12)
        assert below_alpha.pooled_verdict.verdict is PooledVerdict.FAIL


# ---------------------------------------------------------------------------
# Judgment Day round 2 — the attrition guard's variance half
# ---------------------------------------------------------------------------


def _zero_replicates(monkeypatch):
    """Every REPLICATE scores an all-zero bar-return series.

    The first `score_frame` call per window is the observed replay and stays
    real — only the replicates after it are flattened, so the null carries
    exactly zero information while the observation does not.
    """
    original = WFPermutationLayer.score_frame
    seen: dict = {}

    def flattened(strategy_class, artifact, window, backtester):
        seen[artifact.period] = seen.get(artifact.period, 0) + 1
        real = original(strategy_class, artifact, window, backtester)
        return real if seen[artifact.period] == 1 else np.zeros_like(real)

    monkeypatch.setattr(WFPermutationLayer, "score_frame", staticmethod(flattened))


class TestDegenerateNullGuard:
    def test_a_zero_variance_pooled_null_refuses_the_verdict(self, l3_context, monkeypatch):
        """Every replicate finite and identical passes the invalid-fraction
        floor untouched, so the run reported `p = 1/(n_valid+1)` — an
        arbitrarily "significant" number off a null with no information in it.
        Layer 2 has both halves of this guard (`permuted_std < 1e-12`).

        P4b moved the guard onto the POOLED series: the per-window version
        inspected the display metric's statistics, which is not the series the
        verdict is computed from (P4a review, follow-up 2).
        """
        from src.core.validation.results.wf_permutation_results import PooledRefusalReason

        _zero_replicates(monkeypatch)
        result, _ = _run_layer4(l3_context, n_permutations=8, metric=MetricType.TOTAL_RETURN)
        verdict = result.pooled_verdict

        assert verdict.p_value is None, "a zero-variance pooled null must not produce a p-value"
        assert verdict.verdict is PooledVerdict.NOT_VALIDATABLE
        assert verdict.refusal_reason is PooledRefusalReason.DEGENERATE_NULL

    def test_the_tolerance_matches_the_layer_2_analog(self):
        from src.core.validation.layers.wf_permutation_layer import MIN_NULL_STATISTIC_STD

        assert MIN_NULL_STATISTIC_STD == 1e-12


# ---------------------------------------------------------------------------
# Judgment Day round 2 — degenerate window shapes and the real no-carry path
# ---------------------------------------------------------------------------


class TestDegenerateWindowShape:
    def test_a_single_bar_window_without_a_carry_raises_instead_of_scoring_the_prefix(self, l3_context):
        """`n_returns = oos_size - 1` is 0 for a one-bar window with no carry,
        and `iloc[-0:]` is the WHOLE series — the warm-up prefix would be scored
        as if it were the window.
        """
        from src.core.validation.layers.wf_permutation_layer import ReplicateAlignmentError

        layer = WFPermutationLayer()
        oos_data = l3_context.get_oos_data()
        backtester = layer.private_backtester(l3_context)

        base = _artifacts(l3_context)[0]
        art = dataclasses.replace(base, warmup_bars=base.oos_start, oos_end=base.oos_start + 1)
        assert not art.has_boundary_carry and art.oos_size == 1

        with pytest.raises(ReplicateAlignmentError):
            layer.score_frame(l3_context.strategy_class, art, layer.observed_frame(oos_data, art), backtester)


@pytest.fixture(scope="module")
def l3_context_non_carry():
    """A real Layer 3 run whose FIRST windows take the no-boundary-carry branch.

    Production defaults put `warmup_bars` (250) far above the first windows'
    `oos_start`, so `min(oos_start, warmup_bars)` clamps to `oos_start` and
    there is no prior bar left to carry. That is the branch every default
    pipeline run takes for its first windows, and it had never been exercised
    through a real Layer 3 -> Layer 4 run.
    """
    ohlc = _make_ohlc_data(900, seed=5)
    backtester_is = Backtester(commission_type="percentage")
    backtester_oos = Backtester(commission_type="percentage")
    optimizer = StrategyOptimizer(
        strategy_class=MovingAverageCrossStrategy,
        param_grid={"fast_window": [5], "slow_window": [LOOKBACK]},
        backtester=backtester_is,
        objective_metric=MetricType.TOTAL_RETURN,
        random_state=42,
    )
    wf_config = WalkForwardLayerConfig(
        train_size=150,
        step_size=OOS_WINDOW_BARS,
        min_oos_size=OOS_WINDOW_BARS,
        window_type=WindowType.INCREMENTAL,
        warmup_bars=250,
        min_trades_per_oos_period=1,
        cache_oos_bar_returns=True,
        enable_bootstrap_test=False,
        enable_cache=False,
    )
    context = LayerExecutionContext(
        data=ohlc,
        strategy_class=MovingAverageCrossStrategy,
        optimizer=optimizer,
        backtester_insample=backtester_is,
        backtester_oos=backtester_oos,
        strategy_name="MovingAverageCrossStrategy",
        enable_logging=False,
        random_state=7,
        walk_forward_config=wf_config,
    )
    total_rows = len(ohlc.data)
    oos_start = total_rows // 2
    context.data_boundaries = {
        "total_rows": total_rows,
        "insample_start": 0,
        "insample_end": oos_start,
        "oos_start": oos_start,
        "oos_end": total_rows,
    }
    WalkForwardLayer().execute(context=context, config=wf_config)
    return context


class TestNoBoundaryCarryThroughARealRun:
    def test_production_like_defaults_put_the_first_windows_on_the_no_carry_branch(self, l3_context_non_carry):
        artifacts = _artifacts(l3_context_non_carry)
        assert len(artifacts) >= 3, "fixture must produce enough windows to mix both branches"
        assert not artifacts[0].has_boundary_carry and not artifacts[1].has_boundary_carry, (
            "windows 1-2 no longer take the no-carry branch — the fixture stopped covering it"
        )
        assert any(a.has_boundary_carry for a in artifacts), "fixture must also cover the carry branch"

    def test_the_observed_symmetry_check_holds_on_the_no_carry_branch(self, l3_context_non_carry):
        """`_verify_observed_symmetry` aborts the WHOLE layer when the replicate
        scoring path does not reproduce Layer 3's cached series. On the no-carry
        branch that had only ever been checked against a hand-modified artifact,
        never against the cache a real Layer 3 run wrote.
        """
        result, _ = _run_layer4(l3_context_non_carry, n_permutations=4)
        artifacts = _artifacts(l3_context_non_carry)
        assert [r["period"] for r in result.permutation_results] == [a.period for a in artifacts]

        non_carry = {a.period for a in artifacts if not a.has_boundary_carry}
        scored = [
            r
            for r in result.permutation_results
            if r["period"] in non_carry and r["refusal_reason"] is None and r["n_valid_permutations"] > 0
        ]
        assert scored, "no no-carry window reached the pooled stream — the branch is still untested end to end"
