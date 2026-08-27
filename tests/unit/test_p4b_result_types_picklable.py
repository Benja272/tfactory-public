"""P4b result types survive the persistent cache's pickle round trip.

`StrategyCache` pickles whole phase results, and pickle serialises by CLASS
REFERENCE: every object reachable from a cached result must be an importable,
module-level type. P4b adds four new ones to that graph — `PooledOOSVerdict`,
`PooledVerdict`, `PooledRefusalReason` and `ConsistencyPanel` — plus a new
`AutocorrLadderDecision` field, and it hangs `window_results` off
`WalkForwardPermutationResults`.

The existing `test_wf_permutation_oos_picklable.py` covers the P4a shape. This
covers the P4b additions, because a cache write that raises is not caught
anywhere useful: `enable_persistent_cache` is opt-in, so the failure would only
appear on the runs that turned it on.
"""

import pickle

import numpy as np
import pytest
from conftest import make_pooled_verdict

from src.core.validation.results.walk_forward_results import ConsistencyPanel
from src.core.validation.results.wf_permutation_results import (
    PooledRefusalReason,
    PooledVerdict,
    WindowRefusalReason,
)

pytestmark = pytest.mark.fast


class TestPooledVerdictPickles:
    def test_a_passing_verdict_round_trips(self):
        verdict = make_pooled_verdict()
        restored = pickle.loads(pickle.dumps(verdict))

        assert restored == verdict, "the frozen verdict did not survive the round trip intact"
        assert restored.verdict is PooledVerdict.PASS, "enum identity is lost — `is` comparisons would fail"
        assert restored.granularity.distinct_count == verdict.granularity.distinct_count
        assert len(restored.autocorr_decisions) == len(verdict.autocorr_decisions)
        assert restored.autocorr_decisions[0].ljung_box_lag == 10

    def test_a_refused_verdict_round_trips_with_its_reason(self):
        verdict = make_pooled_verdict(
            verdict=PooledVerdict.NOT_VALIDATABLE,
            p_value=None,
            refusal_reason=PooledRefusalReason.INSUFFICIENT_GRANULARITY,
        )
        restored = pickle.loads(pickle.dumps(verdict))

        assert restored.p_value is None, "a refused verdict must not acquire a p-value in the cache"
        assert restored.refusal_reason is PooledRefusalReason.INSUFFICIENT_GRANULARITY
        assert restored.verdict is PooledVerdict.NOT_VALIDATABLE


class TestConsistencyPanelPickles:
    def test_the_panel_round_trips(self):
        panel = ConsistencyPanel.from_window_performances([0.1, -0.04, 0.02], metric_name="romad")
        restored = pickle.loads(pickle.dumps(panel))

        assert restored == panel
        assert restored.INDICATORS == panel.INDICATORS

    def test_an_empty_panel_round_trips(self):
        """Zero validatable windows is a real state, and its NaNs must survive."""
        panel = ConsistencyPanel.from_window_performances([], metric_name="romad")
        restored = pickle.loads(pickle.dumps(panel))

        assert restored.n_windows == 0
        assert np.isnan(restored.fraction_positive_windows)


class TestLayerResultPickles:
    def test_a_whole_layer_4_result_round_trips(self, p4b_context):
        """The object the cache actually writes, produced by the real layer."""
        from src.core.validation.base.config_classes import WFPermutationLayerConfig
        from src.core.validation.layers.wf_permutation_layer import WFPermutationLayer
        from src.preprocessing import MetricType

        layer = WFPermutationLayer()
        p4b_context.get_memory_cache().pop(layer.cache_key, None)
        result = layer.execute(
            context=p4b_context,
            config=WFPermutationLayerConfig(n_permutations=19, metric=MetricType.TOTAL_RETURN, enable_cache=False),
        )

        restored = pickle.loads(pickle.dumps(result))

        assert restored.pooled_verdict is not None
        assert restored.pooled_verdict.observed_statistic == pytest.approx(
            result.pooled_verdict.observed_statistic, abs=1e-15
        )
        assert restored.aggregate_analysis is None
        assert len(restored.window_results) == len(result.window_results)
        for before, after in zip(result.window_results, restored.window_results):
            np.testing.assert_allclose(after.null_total_returns, before.null_total_returns, rtol=0.0, atol=0.0)
            assert after.refusal_reason == before.refusal_reason
            if after.refusal_reason is not None:
                assert after.refusal_reason is WindowRefusalReason.AUTOCORRELATION_PREFLIGHT

    def test_a_whole_layer_3_result_round_trips(self, p4b_walk_forward_result):
        restored = pickle.loads(pickle.dumps(p4b_walk_forward_result))

        assert restored.consistency_panel == p4b_walk_forward_result.consistency_panel
        assert restored.recommendation == p4b_walk_forward_result.recommendation
