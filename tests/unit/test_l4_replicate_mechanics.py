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
    context = LayerExecutionContext(
        data=ohlc,
        strategy_class=MovingAverageCrossStrategy,
        optimizer=optimizer,
        backtester_insample=backtester_is,
        backtester_oos=backtester_oos,
        strategy_name="MovingAverageCrossStrategy",
        enable_logging=False,
        random_state=random_state,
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
    WalkForwardLayer().execute(context=context, config=wf_config)
    # Gate decision (a): the L3 configuration travels on the execution context,
    # because `_optimization_cache` carries neither the warm-up nor the
    # direction flags and `walk_forward_layer.py` is out of P4a's manifest.
    context.walk_forward_config = wf_config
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
        aggregation_method=overrides.pop("aggregation_method", "both"),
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
    def test_per_period_p_value_denominator_uses_the_valid_count(self, l3_context, monkeypatch):
        """F6/DG2: with k replicates failing, the denominator is `n_valid + 1`,
        NOT `B + 1`, and `p_min` rises accordingly. The inline
        `(n_above + 1) / (B + 1)` fails this.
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
        scored = [p for p in result.permutation_results if p["p_value"] is not None]
        assert scored, "no window produced a permutation result"
        for period in scored:
            nulls = np.asarray(period["permuted_performances"], dtype=np.float64)
            assert len(nulls) == B
            assert int(np.sum(~np.isfinite(nulls))) == n_fail, "failed replicates must be NaN, not 0.0"
            assert not np.any(nulls[~np.isfinite(nulls)] == 0.0)
            n_valid = int(np.sum(np.isfinite(nulls)))
            assert period["n_valid_permutations"] == n_valid == B - n_fail
            n_better = int(np.sum(nulls[np.isfinite(nulls)] >= period["original_oos_performance"]))
            assert period["p_value"] == pytest.approx((n_better + 1) / (n_valid + 1), abs=1e-12)
            assert period["p_min"] == pytest.approx(1.0 / (n_valid + 1), abs=1e-12)
            assert period["p_min"] > 1.0 / (B + 1), "p_min must RISE when replicates fail"

    def test_pooled_p_value_denominator_uses_the_valid_count(self):
        """`wf_permutation_layer.py:618` computed `(n_above + 1) / (B + 1)` from
        the ATTEMPTED B. With NaN replicates present the pooled denominator must
        drop to `n_valid + 1`.
        """
        B = 10
        n_fail = 4
        tr_w1 = [0.05] * B
        tr_w2 = [0.04] * B
        for i in range(n_fail):
            tr_w1[i] = float("nan")
        observed_cache = {0: np.array([0.12]), 1: np.array([0.10])}
        period_results = [
            _period_dict(1, 0.12, [2.0] * B, 60, tr_w1),
            _period_dict(2, 0.10, [1.5] * B, 60, tr_w2),
        ]
        config = WFPermutationLayerConfig(
            n_permutations=B,
            aggregation_method="pooled",
            pooled_statistic=MetricType.TOTAL_RETURN,
            metric=MetricType.ROMAD,
        )
        pooled = WFPermutationLayer()._compute_pooled_analysis(period_results, observed_cache, config)
        assert pooled is not None
        nulls = np.asarray(pooled.null_statistics, dtype=np.float64)
        assert int(np.sum(~np.isfinite(nulls))) == n_fail
        n_valid = B - n_fail
        assert pooled.n_valid_permutations == n_valid
        assert pooled.n_attempted_permutations == B
        n_above = int(np.sum(nulls[np.isfinite(nulls)] >= pooled.observed_statistic))
        assert pooled.pooled_p_value == pytest.approx((n_above + 1) / (n_valid + 1), abs=1e-12)
        assert pooled.p_min == pytest.approx(1.0 / (n_valid + 1), abs=1e-12)

    def test_short_null_array_raises_instead_of_being_zero_padded(self):
        """`:569-573` padded a short per-window null array with 0.0, fabricating
        replicates that were never run. It must raise instead.
        """
        B = 10
        period_results = [_period_dict(1, 0.12, [2.0] * B, 60, [0.05] * (B - 2))]
        config = WFPermutationLayerConfig(
            n_permutations=B,
            aggregation_method="pooled",
            pooled_statistic=MetricType.TOTAL_RETURN,
            metric=MetricType.ROMAD,
        )
        with pytest.raises(ValueError, match="replicate"):
            WFPermutationLayer()._compute_pooled_analysis(period_results, {0: np.array([0.12])}, config)


def _period_dict(period, observed, perf, oos_size, total_returns=None):
    d = {
        "period": period,
        "original_oos_performance": observed,
        "permuted_performances": perf,
        "permuted_mean": float(np.nanmean(perf)),
        "permuted_std": float(np.nanstd(perf)),
        "p_value": 0.5,
        "p_min": 1.0 / (len(perf) + 1),
        "effect_size": 0.0,
        "is_significant": False,
        "n_permutations": len(perf),
        "n_valid_permutations": int(np.sum(np.isfinite(np.asarray(perf, dtype=np.float64)))),
        "failed_permutations": 0,
        "oos_size": oos_size,
    }
    if total_returns is not None:
        d["permuted_total_returns"] = total_returns
    return d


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
            assert period["p_value"] is None
            assert period["is_significant"] is False
            assert period["n_valid_permutations"] == 0


# ---------------------------------------------------------------------------
# 4a.11 — cache token
# ---------------------------------------------------------------------------


def test_p4a_algo_token_is_registered():
    from src.core.cache.algo_registry import registered_tokens

    tokens = {t.name: t.version for t in registered_tokens()}
    assert tokens.get("l4_replicate_mechanics") == "v1"
