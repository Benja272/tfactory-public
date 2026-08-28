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


# ---------------------------------------------------------------------------
# Judge round 2, B.CRIT — a gate that NEVER RAN reports no significance outcome
# ---------------------------------------------------------------------------

SIGNIFICANCE_CLAIM_WORDS = ("significant", "significance")
"""Words that assert an OUTCOME of a significance test.

The assertions below are on this CLASS of statement rather than on any one
sentence: the round-1 test pinned the literal "1.000" and the fabricated
"Walk-forward results not statistically significant" walked straight past it.
"""


def _significance_claims(reasons) -> list:
    return [reason for reason in reasons if any(word in reason.lower() for word in SIGNIFICANCE_CLAIM_WORDS)]


def _refused_layer4(layer4_result, refusal_reason=PooledRefusalReason.REPLICATE_ATTRITION):
    """The layer's own result object with its verdict replaced by a refusal."""
    refused_verdict = dataclasses.replace(
        layer4_result.pooled_verdict,
        p_value=None,
        verdict=PooledVerdict.NOT_VALIDATABLE,
        refusal_reason=refusal_reason,
    )
    refused = copy.copy(layer4_result)
    refused.pooled_analysis = dataclasses.replace(
        layer4_result.pooled_analysis,
        verdict=refused_verdict,
        pooled_p_value=None,
        is_significant=refused_verdict.is_significant,
    )
    return refused


class TestANeverRunGateClaimsNoSignificanceOutcome:
    """`is_significant` False for a test that never ran is a fabricated verdict.

    It travelled all the way to `critical_issues`: the detail copied the False,
    `get_failure_analysis` turned it into "Walk-forward results not
    statistically significant", and the validation generator substring-matched
    "significant" and promoted it to a critical issue. Three honest-looking
    layers of reporting, all downstream of one boolean that had no right to
    exist.
    """

    @pytest.fixture
    def refused(self, p4b_context, layer4_result):
        results = ComprehensiveResults(
            walk_forward_test=p4b_context.get_memory_cache()["layer_3_walk_forward"],
            walk_forward_permutation_test=_refused_layer4(layer4_result),
        )
        results.layer_3_walk_forward = DESCRIPTIVE_LAYER_STATUS
        results.layer_4_walk_forward_permutation = "NOT_VALIDATABLE"
        return results

    def test_the_verdict_itself_reports_no_significance_outcome(self, layer4_result):
        refused_verdict = _refused_layer4(layer4_result).pooled_verdict
        assert refused_verdict.p_value is None
        assert refused_verdict.is_significant is None, (
            "a test that never ran reported a significance outcome — False is a verdict, not an absence"
        )

    def test_a_tested_verdict_still_reports_a_real_boolean(self, layer4_result):
        verdict = layer4_result.pooled_verdict
        assert verdict.p_value is not None
        assert verdict.is_significant is (verdict.verdict is PooledVerdict.PASS)

    def test_the_detail_carries_the_absence_not_a_false(self, refused):
        detail = refused.get_validation_layer_details()["layer_4_wf_permutation"]
        assert detail.p_value is None
        assert detail.is_significant is None

    def test_exactly_one_reason_and_it_only_says_the_test_could_not_run(self, refused):
        reasons = refused.get_failure_analysis()["layer_4_wf_permutation"]
        assert len(reasons) == 1, f"a refused gate collected more than the one honest reason: {reasons}"
        assert "could not be run" in reasons[0]

    def test_no_reason_anywhere_claims_significance_without_a_p_value(self, refused):
        """The fabrication CLASS, over every layer, not one pinned string."""
        details = refused.get_validation_layer_details()
        for layer_name, reasons in refused.get_failure_analysis().items():
            if details[layer_name].p_value is None:
                assert not _significance_claims(reasons), (
                    f"{layer_name} has no p-value yet claims a significance outcome: {reasons}"
                )

    def test_the_refusal_is_not_promoted_to_a_critical_issue(self, refused):
        analysis = ValidationReportGenerator()._extract_failure_analysis(refused)
        assert analysis is not None
        assert not [issue for issue in analysis["critical_issues"] if "layer_4" in issue], (
            f"a test that never ran was reported as a critical issue: {analysis['critical_issues']}"
        )


# ---------------------------------------------------------------------------
# Judge round 2, A.NEW-1 — the DESCRIPTIVE panel is rendered as its own state
# ---------------------------------------------------------------------------


def _layer_3_section(html: str) -> str:
    """The rendered block for Layer 3 alone.

    `layer_details` renders in insertion order, so the panel's section runs from
    its own heading to the next layer's.
    """
    start = html.index("Layer 3 Walkforward")
    end = html.index("Layer 4 Wf Permutation", start)
    return html[start:end]


class TestTheDescriptivePanelIsNotRenderedAsAFailure:
    """The generator has supplied a `descriptive` flag since round 1; the
    template never read it, so the `{% else %}` branch caught the third state
    and painted Layer 3 red with an invented issues panel."""

    @pytest.fixture
    def rendered(self, comprehensive, tmp_path):
        path = ValidationReportGenerator().generate_validation_report(comprehensive, tmp_path / "descriptive.html")
        return path.read_text(encoding="utf-8")

    def test_the_panel_carries_no_failed_badge(self, rendered):
        section = _layer_3_section(rendered)
        assert "status-failed" not in section, "the descriptive panel was badged as a failed layer"
        assert DESCRIPTIVE_LAYER_STATUS in section

    def test_the_panel_opens_no_issues_block(self, rendered):
        section = _layer_3_section(rendered)
        assert "Issues Identified" not in section
        assert "Layer failed validation criteria" not in section, (
            "the template invented a failure reason for a layer that ran no gate"
        )

    def test_a_real_failed_gate_still_gets_its_badge_and_issues(self, comprehensive, tmp_path):
        """The neutral state must not disarm the template for genuine failures."""
        failing = copy.copy(comprehensive)
        failing.layer_2_in_sample_permutation = "FAIL"
        failing.in_sample_permutation_test = MagicMock(p_value=0.42, is_significant=False)
        html = (
            ValidationReportGenerator()
            .generate_validation_report(failing, tmp_path / "failing.html")
            .read_text(encoding="utf-8")
        )
        start = html.index("Layer 2 Permutation")
        section = html[start : html.index("Layer 3 Walkforward", start)]
        assert "status-failed" in section
        assert "Issues Identified" in section


# ---------------------------------------------------------------------------
# Judge round 2, A.NEW-2 / B.W1 — the passed/total ratio reads 4/5 everywhere
# ---------------------------------------------------------------------------


class TestEveryGatePassedReadsFourOfFive:
    @pytest.fixture
    def all_gates_pass(self, p4b_context, layer4_result):
        results = ComprehensiveResults(
            in_sample_optimization=MagicMock(
                best_params={"fast_window": 5},
                best_performance=1.0,
                optimization_success=True,
                n_parameter_combinations=1,
                metric_used="total_return",
            ),
            in_sample_permutation_test=MagicMock(p_value=0.01, is_significant=True),
            walk_forward_test=p4b_context.get_memory_cache()["layer_3_walk_forward"],
            walk_forward_permutation_test=layer4_result,
            position_sizing_results=MagicMock(),
            layers_passed=4,
            total_layers=5,
            robustness_rating="PASS",
            deployment_ready=True,
        )
        results.layer_1_in_sample_optimization = "PASS"
        results.layer_2_in_sample_permutation = "PASS"
        results.layer_3_walk_forward = DESCRIPTIVE_LAYER_STATUS
        results.layer_4_walk_forward_permutation = "PASS"
        results.layer_5_walk_forward_position_sizing = "PASS"
        return results

    def test_the_strategy_report_recount_matches_the_orchestrator_tally(self, all_gates_pass):
        summary = StrategyReportGenerator()._extract_validation_summary(all_gates_pass)
        assert (summary["passed_layers"], summary["total_layers"]) == (
            all_gates_pass.layers_passed,
            all_gates_pass.total_layers,
        )

    def test_the_note_names_the_layers_that_cannot_count(self):
        """The note has to explain the ceiling it appears next to."""
        note = LAYERS_PASSED_NOTE.lower()
        assert "layer 3" in note
        assert "monkey" in note, "the optional diagnostic cannot count either, and the note never said so"
        assert "4/5" in note
