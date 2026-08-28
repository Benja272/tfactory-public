"""P4b judge round 1 — the consumers of a Layer 4 result that carries no aggregate.

Layer 4 publishes `aggregate_analysis=None` now: the composite gate and the
FDR-corrected p-value list it used to carry are deleted, and the layer computes
neither. Everything downstream that read `aggregate_analysis.mean_p_value` must
read the POOLED VERDICT instead — the real result — rather than a rebuilt shell
of the deleted object.

The second half of the module is about Layer 3's DESCRIPTIVE status. It is a
third state beside PASS and FAIL: a descriptive layer never lands in
`failed_layers`, never collects an invented failure reason, and is never
rendered with fail styling.

Both report generators are exercised end to end, with the validation dashboard
UNPATCHED: `strategy_validation_analysis.py` wraps report generation in a bare
`except Exception`, so an AttributeError in this chain shows up in production
only as a silently missing HTML file.
"""

import copy
import dataclasses
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.core.result_types.tester_results import (
    DESCRIPTIVE_LAYER_STATUS,
    LAYERS_PASSED_NOTE,
    ComprehensiveResults,
)
from src.core.validation.base.config_classes import WFPermutationLayerConfig
from src.core.validation.layers.wf_permutation_layer import WFPermutationLayer
from src.core.validation.results.wf_permutation_results import PooledRefusalReason, PooledVerdict
from src.preprocessing import MetricType
from src.visualization.charts.validation_charts import ValidationCharts
from src.visualization.generators.strategy_generator import StrategyReportGenerator
from src.visualization.generators.validation_generator import ValidationReportGenerator

pytestmark = pytest.mark.fast


@pytest.fixture(scope="module")
def layer4_result(p4b_context):
    """A REAL Layer 4 result: `aggregate_analysis` is None, the verdict is not."""
    layer = WFPermutationLayer()
    p4b_context.get_memory_cache().pop(layer.cache_key, None)
    return layer.execute(
        context=p4b_context,
        config=WFPermutationLayerConfig(n_permutations=19, metric=MetricType.TOTAL_RETURN, enable_cache=False),
    )


@pytest.fixture(scope="module")
def comprehensive(p4b_context, layer4_result):
    """`ComprehensiveResults` shaped exactly as the orchestrator builds it."""
    walk_forward = p4b_context.get_memory_cache()["layer_3_walk_forward"]
    results = ComprehensiveResults(
        walk_forward_test=walk_forward,
        walk_forward_permutation_test=layer4_result,
        layers_passed=0,
        total_layers=2,
        robustness_rating="MIXED",
    )
    results.layer_3_walk_forward = walk_forward.recommendation
    results.layer_4_walk_forward_permutation = layer4_result.interpretation.recommendation
    return results


def _minimal_backtest_result():
    """Duck-typed BacktestResult with the attributes the strategy report reads."""
    from src.core.result_types.backtest_results import Trade

    dates = pd.date_range("2023-01-01", periods=10, freq="D")
    trades = [
        Trade(
            entry_date=dates[i],
            exit_date=dates[i + 1],
            gross_trade_return=0.01,
            net_trade_return=0.009,
            commission_cost_pct=0.001,
            slippage_cost=0.0,
        )
        for i in range(0, 8, 2)
    ]
    log_returns = [0.00995] * 4
    result = MagicMock()
    result.trade_returns = log_returns
    result.trades = trades
    result.cumulative_returns = list(np.cumsum(log_returns))
    result.total_return = float(np.sum(log_returns))
    result.total_costs = 0.004
    result.n_trades = 4
    result.price_data = None
    return result


def _ohlc_frame() -> pd.DataFrame:
    dates = pd.date_range("2023-01-01", periods=10, freq="D")
    prices = np.linspace(100, 110, 10)
    return pd.DataFrame(
        {"Open": prices, "High": prices * 1.01, "Low": prices * 0.99, "Close": prices, "Volume": [1000] * 10},
        index=dates,
    )


class TestLayer4DetailsComeFromThePooledVerdict:
    def test_the_layer_result_carries_no_aggregate_but_a_verdict(self, layer4_result):
        assert layer4_result.aggregate_analysis is None
        assert layer4_result.pooled_verdict is not None

    def test_validation_layer_details_do_not_raise(self, comprehensive):
        """The AttributeError this replaces was swallowed by the report script."""
        details = comprehensive.get_validation_layer_details()
        assert "layer_4_wf_permutation" in details

    def test_the_layer_4_p_value_is_the_pooled_p_value(self, comprehensive, layer4_result):
        detail = comprehensive.get_validation_layer_details()["layer_4_wf_permutation"]
        verdict = layer4_result.pooled_verdict
        assert detail.p_value == verdict.p_value
        assert detail.is_significant == verdict.is_significant

    def test_a_refused_layer_4_reports_no_p_value_and_no_invented_reason(self, p4b_context, layer4_result):
        """NOT_VALIDATABLE is not a failed test, so it gets no fabricated number."""
        refused_verdict = dataclasses.replace(
            layer4_result.pooled_verdict,
            p_value=None,
            verdict=PooledVerdict.NOT_VALIDATABLE,
            refusal_reason=PooledRefusalReason.REPLICATE_ATTRITION,
        )
        refused_layer4 = copy.copy(layer4_result)
        refused_layer4.pooled_analysis = dataclasses.replace(
            layer4_result.pooled_analysis, verdict=refused_verdict, pooled_p_value=None, is_significant=False
        )
        results = ComprehensiveResults(
            walk_forward_test=p4b_context.get_memory_cache()["layer_3_walk_forward"],
            walk_forward_permutation_test=refused_layer4,
        )
        results.layer_4_walk_forward_permutation = "NOT_VALIDATABLE"

        detail = results.get_validation_layer_details()["layer_4_wf_permutation"]
        assert detail.p_value is None

        reasons = results.get_failure_analysis().get("layer_4_wf_permutation", [])
        assert reasons, "a NOT_VALIDATABLE gate must still be reported"
        assert not any("1.000" in reason for reason in reasons), (
            f"a missing p-value was rendered as a measured 1.000: {reasons}"
        )
        assert any("could not be run" in reason for reason in reasons)

    def test_get_layer_metrics_returns_numbers(self, comprehensive):
        """`get_layer_metrics` called `.items()` on a dataclass and always raised."""
        metrics = comprehensive.get_layer_metrics("layer_4_wf_permutation")
        assert isinstance(metrics, dict)
        assert all(isinstance(v, float) for v in metrics.values())

    def test_the_summary_table_builds(self, comprehensive):
        table = comprehensive.get_validation_summary_table()
        assert len(table) == len(comprehensive.get_validation_layer_details())

    def test_the_5_layer_dashboard_builds(self, comprehensive):
        figure = ValidationCharts.create_5_layer_dashboard(comprehensive)
        assert figure is not None


class TestDescriptiveIsAThirdState:
    def test_layer_3_reports_the_descriptive_status(self, comprehensive):
        detail = comprehensive.get_validation_layer_details()["layer_3_walkforward"]
        assert detail.status == DESCRIPTIVE_LAYER_STATUS
        assert detail.is_descriptive is True

    def test_a_gate_is_not_descriptive(self, comprehensive):
        assert comprehensive.get_validation_layer_details()["layer_4_wf_permutation"].is_descriptive is False

    def test_layer_3_collects_no_failure_reason(self, comprehensive):
        """A layer that decides nothing cannot have failed to decide it."""
        assert "layer_3_walkforward" not in comprehensive.get_failure_analysis()

    def test_layer_3_is_not_a_failed_layer_in_either_generator(self, comprehensive):
        for generator in (ValidationReportGenerator(), StrategyReportGenerator()):
            summary = generator._extract_validation_summary(comprehensive)
            assert "layer_3_walkforward" not in summary["failed_layers"], (
                f"{type(generator).__name__} put the descriptive panel in failed_layers"
            )
            assert "layer_3_walkforward" in summary["descriptive_layers"]

    def test_the_summary_table_marks_layer_3_descriptive_not_failed(self, comprehensive):
        table = comprehensive.get_validation_summary_table()
        row = table[table["Layer"] == "Layer 3 Walkforward"].iloc[0]
        assert row["Passed"] != "❌"
        assert DESCRIPTIVE_LAYER_STATUS in row["Status"]


class TestBothReportsSurviveTheDefaultRun:
    def test_the_validation_report_is_written(self, comprehensive, tmp_path):
        path = ValidationReportGenerator().generate_validation_report(comprehensive, tmp_path / "validation.html")
        assert path.exists()
        assert len(path.read_text(encoding="utf-8")) > 0

    def test_the_strategy_report_is_written(self, comprehensive, tmp_path):
        path = StrategyReportGenerator().generate_strategy_report(
            backtest_result=_minimal_backtest_result(),
            output_path=tmp_path / "strategy.html",
            ohlc_data=_ohlc_frame(),
            strategy_params={"fast_window": 5, "slow_window": 20},
            comprehensive_results=comprehensive,
        )
        assert path.exists()
        assert len(path.read_text(encoding="utf-8")) > 0

    def test_the_layers_passed_ratio_is_explained(self, comprehensive, tmp_path):
        """A reader seeing 4/5 must be told why the fifth can never count."""
        path = StrategyReportGenerator().generate_strategy_report(
            backtest_result=_minimal_backtest_result(),
            output_path=tmp_path / "strategy_note.html",
            ohlc_data=_ohlc_frame(),
            strategy_params={"fast_window": 5, "slow_window": 20},
            comprehensive_results=comprehensive,
        )
        assert LAYERS_PASSED_NOTE in path.read_text(encoding="utf-8")
