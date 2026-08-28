"""P4b — Layer 4 emits ONE pooled OOS verdict. Strict TDD, RED first.

The layer used to answer a K-window walk-forward with K p-values, then decide
by `significance_rate > 0.5 AND mean_p < alpha` (a composite gate whose level
nobody had ever measured) with an optional Benjamini-Hochberg FDR branch on top
of it. Three separate multiplicity problems in one place:

* every window ran its own test, so the family-wise error rate grew with K;
* the composite rule combined those p-values with an ad-hoc majority-plus-mean
  criterion that is not a test statistic and has no null distribution;
* FDR-BH controls a false-DISCOVERY rate over windows, which answers "which
  windows had edge" — a question the layer never asks — rather than "did this
  strategy have edge out of sample".

P4b replaces all of it with ONE null: permute each window with the P4a
mechanics, concatenate the windows in period order into `T_pool*_b`, and place
the observed `T_pool` in that distribution. One statistic, one p-value, one
verdict, one level that a calibration study can measure (`DG3`).

See openspec/changes/statistical-calibration-audit/tasks.md 4b.1, 4b.2, 4b.5.
"""

import ast
import inspect

import numpy as np
import pytest

from src.core.cache import algo_registry
from src.core.validation.base.config_classes import WFPermutationLayerConfig
from src.core.validation.layers import wf_permutation_layer as l4_module
from src.core.validation.layers.wf_permutation_layer import WFPermutationLayer
from src.core.validation.results.wf_permutation_results import (
    POOLED_STATISTIC,
    PooledOOSVerdict,
    PooledRefusalReason,
    PooledVerdict,
    WindowNullResult,
    WindowRefusalReason,
)
from src.preprocessing import MetricType
from src.simulation.autocorr_detection import AutocorrLadderDecision
from src.simulation.calibration.report_types import GranularityResult

pytestmark = pytest.mark.fast


def _run_layer4(context, **overrides):
    config = WFPermutationLayerConfig(
        n_permutations=overrides.pop("n_permutations", 19),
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
# 4b.1 — one p-value, one verdict, no per-window gate
# ---------------------------------------------------------------------------


class TestOneVerdictForTheWholeStream:
    def test_k_windows_produce_exactly_one_p_value(self, p4b_context):
        result, _ = _run_layer4(p4b_context)

        assert len(result.permutation_results) >= 2, "the fixture must pool more than one window"
        verdict = result.pooled_verdict
        assert isinstance(verdict, PooledOOSVerdict)
        assert isinstance(verdict.p_value, float)
        assert isinstance(verdict.verdict, PooledVerdict)

    def test_no_window_carries_a_p_value_or_a_gate(self, p4b_context):
        """A window is a DESCRIPTIVE record now, not a hypothesis test.

        The per-window fields are the ones that used to be gates: a p-value, a
        significance flag, and a multiplicity-corrected p-value. All three are
        gone, because there is no per-window hypothesis left to reject.
        """
        result, _ = _run_layer4(p4b_context)

        for record in result.permutation_results:
            assert "p_value" not in record
            assert "is_significant" not in record
            assert "corrected_p_value" not in record

        for window in result.window_results:
            assert isinstance(window, WindowNullResult)
            assert not hasattr(window, "p_value")
            assert not hasattr(window, "corrected_p_value")

    def test_the_composite_gate_and_the_fdr_branch_are_gone(self):
        """`significance_rate > 0.5 AND mean_p < alpha` and FDR-BH are deleted.

        Asserted on the module's parsed CODE, not on its text: the module
        docstring names the deleted rule in order to explain why it went, and a
        substring search cannot tell that apart from a live reference.
        """
        tree = ast.parse(inspect.getsource(l4_module))
        identifiers = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | {
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        }
        identifiers |= {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        for alias in [
            a for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)) for a in node.names
        ]:
            identifiers.add(alias.asname or alias.name)
        for dead in (
            "multipletests",
            "BenjaminiHochbergFDR",
            "significance_rate",
            "mean_p_value",
            "corrected_p_values",
        ):
            assert dead not in identifiers, f"{dead} is still referenced in the layer"
        assert not hasattr(l4_module, "multipletests")

    def test_layer_4_still_reports_a_formal_verdict(self, p4b_context):
        """Layer 4 remains one of the four formal gates — it just has one gate."""
        result, config = _run_layer4(p4b_context)
        assert result.interpretation.recommendation == result.pooled_verdict.verdict.value
        assert result.aggregate_analysis is None, (
            "AggregateAnalysis carried the deleted composite gate; Layer 4 must not produce one"
        )
        assert result.pooled_verdict.alpha == config.alpha


# ---------------------------------------------------------------------------
# 4b.2 — the pooled statistic is TOTAL_RETURN; Sharpe and PF are descriptive
# ---------------------------------------------------------------------------


class TestPooledStatisticIsTotalReturn:
    def test_the_pooled_statistic_is_total_return(self, p4b_context):
        assert POOLED_STATISTIC is MetricType.TOTAL_RETURN
        result, _ = _run_layer4(p4b_context)
        assert result.pooled_verdict.statistic_name == MetricType.TOTAL_RETURN.value

    def test_the_observed_statistic_is_the_concatenated_stream_total(self, p4b_context):
        """Log returns are additive, so pooling is a sum — exactly, not nearly.

        `T_pool_obs` must equal the total log return of the windows laid end to
        end, which is the sum of every pooled window's observed ALL_BARS series.
        """
        result, _ = _run_layer4(p4b_context)
        pooled_windows = [w for w in result.window_results if w.refusal_reason is None]
        expected = float(sum(float(np.sum(w.artifact.observed_bar_returns)) for w in pooled_windows))
        assert result.pooled_verdict.observed_statistic == pytest.approx(expected, abs=1e-12)

    def test_sharpe_and_profit_factor_are_descriptive_and_drive_no_verdict(self, p4b_context):
        """They are reported, and they are NOT the criterion.

        The verdict is a pure function of the pooled p-value and alpha. Any
        Sharpe or profit-factor value whatsoever leaves it unchanged, which is
        what "descriptive" has to mean if it is to mean anything.
        """
        result, _ = _run_layer4(p4b_context)
        verdict = result.pooled_verdict

        assert isinstance(verdict.descriptive_sharpe, float)
        assert isinstance(verdict.descriptive_profit_factor, float)

        expected = PooledVerdict.PASS if verdict.p_value <= verdict.alpha else PooledVerdict.FAIL
        assert verdict.verdict is expected

        flipped = dataclasses_replace_descriptives(verdict)
        assert flipped.verdict is verdict.verdict

    def test_the_pooled_null_sums_the_SAME_replicate_index_across_windows(self, p4b_context):
        """`T_pool*_b` must pair replicate `b` of every window with replicate
        `b` of every other.

        Summing mismatched indices would still produce a plausible-looking
        distribution — it would just be the null of a different experiment,
        with the windows' draws shuffled against each other. Checked against an
        independent sum over the per-window contribution arrays.
        """
        result, _ = _run_layer4(p4b_context)
        pooled_windows = [w for w in result.window_results if w.refusal_reason is None]
        contributions = np.vstack([np.asarray(w.null_total_returns, dtype=np.float64) for w in pooled_windows])
        expected = contributions.sum(axis=0)

        actual = WFPermutationLayer.pooled_null_statistics(result.window_results)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-15)
        assert len(actual) == result.pooled_verdict.n_attempted_replicates

    def test_a_refused_window_contributes_nothing_to_the_pooled_null(self, p4b_context_many_folds):
        """A window with no legal null is not in the stream at all.

        Including its all-NaN contribution array would void EVERY pooled
        replicate, which would turn one illegal window into a run-wide
        NOT_VALIDATABLE.
        """
        result, _ = _run_layer4(p4b_context_many_folds, n_permutations=9, alpha=0.5)
        refused = [w for w in result.window_results if w.refusal_reason is not None]
        assert refused, "fixture no longer contains a refused window"
        nulls = WFPermutationLayer.pooled_null_statistics(result.window_results)
        assert np.all(np.isfinite(nulls)), (
            "a refused window's all-NaN contributions leaked into the pooled sum and voided every replicate"
        )

    def test_the_pooled_stream_is_all_bars(self, p4b_context):
        from src.core.return_series import ReturnSeriesKind

        result, _ = _run_layer4(p4b_context)
        assert result.pooled_verdict.series_kind is ReturnSeriesKind.ALL_BARS
        assert result.pooled_verdict.pooled_bars == sum(
            len(w.artifact.observed_bar_returns) for w in result.window_results if w.refusal_reason is None
        )


def dataclasses_replace_descriptives(verdict: PooledOOSVerdict) -> PooledOOSVerdict:
    """The same verdict with wildly different descriptive statistics."""
    import dataclasses

    return dataclasses.replace(verdict, descriptive_sharpe=99.0, descriptive_profit_factor=99.0)


# ---------------------------------------------------------------------------
# 4b.5 — granularity degrades the verdict instead of reporting a p-value
# ---------------------------------------------------------------------------


class TestGranularityDegradation:
    def test_p_min_is_one_over_valid_plus_one(self, p4b_context):
        result, _ = _run_layer4(p4b_context, n_permutations=19)
        verdict = result.pooled_verdict
        assert verdict.p_min == pytest.approx(1.0 / (verdict.n_valid_replicates + 1))

    def test_insufficient_granularity_degrades_to_not_validatable(self, p4b_context):
        """`p_min > alpha` means the test CANNOT reject, at any observation.

        Reporting a p-value there invites the reader to compare a number
        against a threshold it could never have crossed. The honest answer is
        that the evidence has too little resolution to answer the question.
        """
        result, _ = _run_layer4(p4b_context, n_permutations=9, alpha=0.05)
        verdict = result.pooled_verdict

        assert verdict.p_min > 0.05
        assert verdict.verdict is PooledVerdict.NOT_VALIDATABLE
        assert verdict.refusal_reason is PooledRefusalReason.INSUFFICIENT_GRANULARITY
        assert verdict.p_value is None, "a verdict that could not reject must not publish a p-value"

    def test_the_granularity_of_the_pooled_null_is_measured_and_recorded(self, p4b_context):
        result, _ = _run_layer4(p4b_context)
        granularity = result.pooled_verdict.granularity
        assert isinstance(granularity, GranularityResult)
        assert granularity.b == result.pooled_verdict.n_valid_replicates
        assert granularity.window_bars == result.pooled_verdict.pooled_bars
        assert granularity.distinct_count >= 1

    def test_failed_replicates_do_not_inflate_the_granularity_count(self, p4b_context, monkeypatch):
        """A replicate that failed produced NO achievable value.

        `measure_granularity` counts distinct entries with `set(...)`, and every
        non-finite entry is a SEPARATE set member — `nan != nan`, and each one
        is a distinct object. Feeding it the NaN-preserving array therefore adds
        one phantom "achievable value" per failure, inflating the measured
        resolution of the null exactly when the evidence is thinnest. Only the
        finite draws may be counted, and `b` must be the count they came from.
        """
        _break_replicates(monkeypatch, n_fail_per_window=3)
        # alpha raised so the `p_min > alpha` degradation does not pre-empt the
        # measurement this test is about.
        result, _ = _run_layer4(p4b_context, n_permutations=19, alpha=0.5)
        verdict = result.pooled_verdict
        granularity = verdict.granularity

        assert verdict.n_valid_replicates == 16, "the fixture must lose replicates without tripping attrition"
        assert granularity.b == verdict.n_valid_replicates
        assert granularity.distinct_count <= verdict.n_valid_replicates, (
            f"{granularity.distinct_count} distinct values from {verdict.n_valid_replicates} valid replicates — "
            "the failed replicates were counted as achievable values"
        )


# ---------------------------------------------------------------------------
# Guards count invalidity on the POOLED statistic's replicate series
# ---------------------------------------------------------------------------


def _break_replicates(monkeypatch, n_fail_per_window: int):
    """Make the first `n_fail_per_window` REPLICATE scorings of each window raise.

    The first `score_frame` call for a period is the observed symmetry replay,
    which must survive — breaking it would raise a `RuntimeError` about
    asymmetry instead of exercising the attrition guard.
    """
    original = WFPermutationLayer.score_frame
    replayed: set = set()
    failures: dict = {}

    def flaky(strategy_class, artifact, window, backtester):
        period = artifact.period
        if period not in replayed:
            replayed.add(period)
            return original(strategy_class, artifact, window, backtester)
        failures[period] = failures.get(period, 0) + 1
        if failures[period] <= n_fail_per_window:
            raise RuntimeError("injected replicate failure")
        return original(strategy_class, artifact, window, backtester)

    monkeypatch.setattr(WFPermutationLayer, "score_frame", staticmethod(flaky))


class TestPooledGuards:
    def test_the_attrition_floor_counts_on_the_pooled_series(self, p4b_context, monkeypatch):
        """The floor must measure the series the VERDICT is computed from.

        The guard used to inspect each window's `config.metric` statistics. The
        verdict is a function of the pooled TOTAL_RETURN replicate series, and
        a floor applied to a different series can pass while the series that
        decides has almost nothing left in it.
        """
        _break_replicates(monkeypatch, n_fail_per_window=10_000)
        result, _ = _run_layer4(p4b_context, n_permutations=19)
        verdict = result.pooled_verdict

        assert verdict.verdict is PooledVerdict.NOT_VALIDATABLE
        assert verdict.refusal_reason is PooledRefusalReason.REPLICATE_ATTRITION
        assert verdict.p_value is None
        assert verdict.n_valid_replicates == 0
        assert verdict.n_attempted_replicates == 19

    def test_a_degenerate_pooled_null_is_refused(self, p4b_context, monkeypatch):
        """Every replicate landing on the same pooled total is no information.

        `(n_better + 1) / (n_valid + 1)` then reports `p_min` for any observed
        value above it, which reads as a confident rejection off a null that
        could not have distinguished anything.
        """
        original = WFPermutationLayer.score_frame
        state = {"observed_seen": set()}

        def constant_null(strategy_class, artifact, window, backtester):
            key = artifact.period
            if key not in state["observed_seen"]:
                state["observed_seen"].add(key)
                return original(strategy_class, artifact, window, backtester)
            return np.zeros(len(artifact.observed_bar_returns), dtype=np.float64)

        monkeypatch.setattr(WFPermutationLayer, "score_frame", staticmethod(constant_null))
        result, _ = _run_layer4(p4b_context, n_permutations=19)
        verdict = result.pooled_verdict

        assert verdict.verdict is PooledVerdict.NOT_VALIDATABLE
        assert verdict.refusal_reason is PooledRefusalReason.DEGENERATE_NULL
        assert verdict.p_value is None

    def test_the_guard_thresholds_are_the_layer_2_analogs(self):
        assert l4_module.MAX_INVALID_REPLICATE_FRACTION == 0.5
        assert l4_module.MIN_NULL_STATISTIC_STD == 1e-12


# ---------------------------------------------------------------------------
# 4b.10 / 4b.12 — typed visibility fields and the cache tokens
# ---------------------------------------------------------------------------


class TestTypedVisibilityFields:
    def test_the_null_scope_is_narrow_and_typed(self, p4b_context):
        """VT4: what a rejection licenses, in the result, not in a comment."""
        result, _ = _run_layer4(p4b_context)
        scope = result.pooled_verdict.null_scope
        assert isinstance(scope, str) and scope
        assert "these parameters" in scope
        assert "Layer 2" in scope, "the scope must say where optimizer bias is answered instead"

    def test_the_compound_null_declaration_travels_on_the_verdict(self, p4b_context):
        result, _ = _run_layer4(p4b_context)
        declaration = result.pooled_verdict.composite_null_declaration
        assert declaration.startswith("edge OR intra-window non-exchangeability")
        # The pool admits windows under DIFFERENT permutation schemes, and the
        # declaration is where that is stated rather than left on the ladder
        # decisions for a reader to reconstruct.
        assert "plain permutation" in declaration
        assert "block permutation" in declaration

    def test_every_pooled_window_records_its_ladder_decision(self, p4b_context):
        result, _ = _run_layer4(p4b_context)
        decisions = result.pooled_verdict.autocorr_decisions
        assert isinstance(decisions, tuple)
        assert len(decisions) == result.pooled_verdict.n_windows_pooled
        assert all(isinstance(d, AutocorrLadderDecision) for d in decisions)

    def test_refused_windows_are_counted_not_hidden(self, p4b_context):
        result, _ = _run_layer4(p4b_context)
        verdict = result.pooled_verdict
        refused = [w for w in result.window_results if w.refusal_reason is not None]
        assert verdict.n_windows_refused == len(refused)
        assert verdict.n_windows_pooled + verdict.n_windows_refused == len(result.window_results)
        assert all(w.refusal_reason is WindowRefusalReason.AUTOCORRELATION_PREFLIGHT for w in refused)

    def test_p4b_tokens_are_registered(self):
        tokens = {token.name: token.version for token in algo_registry.registered_tokens()}
        assert tokens["pooled_oos_verdict"] == "v1"
        assert tokens["l3_panel"] == "v1"


# ---------------------------------------------------------------------------
# Judge round 1 — which windows reach the pool, and at what K
# ---------------------------------------------------------------------------


class TestWindowAdmission:
    def test_a_window_whose_display_metric_is_undefined_still_reaches_the_pool(self, p4b_context, monkeypatch):
        """The pooled statistic is built from BARS, not from the display metric.

        A window whose `WFPermutationLayerConfig.metric` comes out undefined
        (the textbook case is a ratio metric on a window that never drew down)
        used to be dropped from the run entirely — a winning window vanishing
        from the evidence, invisible to `n_windows_refused` and to the
        narrative. The replicate side already keeps such a replicate for exactly
        this reason; the observed side must agree.
        """
        baseline, _ = _run_layer4(p4b_context, metric=MetricType.ROMAD)
        target_window = baseline.window_results[0]
        target_bars = target_window.artifact.observed_bar_returns
        real_metric = l4_module.calculate_performance_metrics

        def undefined_on_the_target(returns, metric, *args, **kwargs):
            values = np.asarray(returns, dtype=np.float64)
            if metric is MetricType.ROMAD and values.shape == target_bars.shape and np.array_equal(values, target_bars):
                return float("inf")
            return real_metric(returns, metric, *args, **kwargs)

        monkeypatch.setattr(l4_module, "calculate_performance_metrics", undefined_on_the_target)
        result, _ = _run_layer4(p4b_context, metric=MetricType.ROMAD)

        kept = [w for w in result.window_results if w.artifact.period == target_window.artifact.period]
        assert kept, "the window vanished from the run because its DISPLAY metric was undefined"
        assert kept[0].refusal_reason is None, "an undefined display metric is not a refusal reason"
        assert kept[0].observed_statistic is None, "an undefined display statistic must be None, never a stand-in"
        assert result.pooled_verdict.n_windows_pooled == baseline.pooled_verdict.n_windows_pooled

    def test_a_window_with_no_scorable_bars_is_counted_and_named(self, p4b_context, monkeypatch):
        """The only remaining drop must be visible in the verdict, not silent."""
        import dataclasses

        real_artifacts = WFPermutationLayer.build_window_artifacts

        def with_one_empty_window(self, context):
            artifacts = real_artifacts(self, context)
            artifacts[0] = dataclasses.replace(artifacts[0], observed_bar_returns=np.empty(0, dtype=np.float64))
            return artifacts

        monkeypatch.setattr(WFPermutationLayer, "build_window_artifacts", with_one_empty_window)
        result, _ = _run_layer4(p4b_context, alpha=0.5)
        verdict = result.pooled_verdict

        assert verdict.n_windows_unscorable == 1
        assert "unscorable" in WFPermutationLayer._verdict_narrative(verdict)

    def test_a_single_window_run_produces_one_verdict(self, p4b_context):
        """K=1: pooling one window is still ONE pooled verdict over its bars."""
        result, config = _run_layer4(p4b_context)
        window = next(w for w in result.window_results if w.refusal_reason is None)

        verdict = WFPermutationLayer()._pooled_verdict([window], config)

        assert verdict.n_windows_pooled == 1
        assert verdict.n_windows_refused == 0
        assert verdict.pooled_bars == len(window.artifact.observed_bar_returns)
        assert verdict.observed_statistic == pytest.approx(window.observed_total_return)
        assert len(verdict.autocorr_decisions) == 1

    def test_windows_admitted_under_DIFFERENT_schemes_pool_together(self, p4b_context_many_folds):
        """The composition the declaration claims, exercised end to end.

        A PROCEED window is permuted plainly and an ESCALATE_BLOCK window with
        the ladder's block plan. They land in the SAME pooled stream, which is
        why the compound-null declaration has to name the heterogeneity.
        """
        from src.simulation.autocorr_detection import AutocorrTier

        result, _ = _run_layer4(p4b_context_many_folds, n_permutations=19, alpha=0.5)
        tiers = {d.tier for d in result.pooled_verdict.autocorr_decisions}

        assert AutocorrTier.PROCEED in tiers, "fixture no longer pools a plainly-permuted window"
        assert AutocorrTier.ESCALATE_BLOCK in tiers, "fixture no longer pools a block-permuted window"
        assert result.pooled_verdict.n_windows_pooled == len(result.pooled_verdict.autocorr_decisions)
        assert "block permutation" in result.pooled_verdict.composite_null_declaration
