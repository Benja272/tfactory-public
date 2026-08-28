"""P4b — Layer 3 becomes a descriptive panel. Strict TDD, RED first.

Layer 3 used to run a one-sample t-test on the per-window OOS performances and
a Levene variance test between the early and late halves, and it turned the
t-test into the layer's PASS/FAIL recommendation. Both are gates that should
never have existed here (`DG7`):

* the per-window performances are not IID draws — consecutive incremental
  windows share training data and the OOS windows are adjacent in time — so
  the t-test's nominal level is not its real one, and B1 measured it at 0.03
  against a nominal 0.05 with a CP interval running from 0.0015 to 0.13;
* the Levene test asks whether the variance changed, which is not a claim
  about edge at all, yet a "significant" result was rendered next to the other
  verdicts as though it were one;
* whatever those two decided, Layer 4 then tested the same OOS bars again.
  Two gates on one body of evidence is a multiplicity problem the pipeline was
  paying for and getting nothing back.

What Layer 3 is genuinely good for is DESCRIPTION: how the edge is spread over
the windows. That is what the panel reports, with no threshold anywhere in it.
A threshold with a consequence would be a gate wearing a different hat, and
DG7 would be right back.

See openspec/changes/statistical-calibration-audit/tasks.md 4b.3, 4b.4, 4b.9.
"""

import dataclasses
import inspect
from typing import List, Optional, Tuple

import numpy as np
import pytest

from src.core.cache import algo_registry
from src.core.validation.layers import walk_forward_layer as l3_module
from src.core.validation.results.walk_forward_results import (
    L3_PANEL_STATUS,
    ConsistencyPanel,
)

pytestmark = pytest.mark.fast


# ---------------------------------------------------------------------------
# 4b.3 — no verdict, no gate
# ---------------------------------------------------------------------------


class TestLayer3CarriesNoVerdict:
    def test_the_result_reports_a_descriptive_status_not_pass_or_fail(self, p4b_walk_forward_result):
        assert p4b_walk_forward_result.recommendation == L3_PANEL_STATUS
        assert L3_PANEL_STATUS not in ("PASS", "FAIL")

    def test_the_ttest_and_levene_gates_are_deleted(self):
        """Asserted on the module: a gate is only gone if its code is gone."""
        source = inspect.getsource(l3_module)
        assert "ttest_1samp" not in source
        assert "levene" not in source
        assert "consistency_significant" not in source

    def test_the_result_carries_the_panel(self, p4b_walk_forward_result):
        assert isinstance(p4b_walk_forward_result.consistency_panel, ConsistencyPanel)

    def test_layer_3_contributes_no_gate_to_the_overall_outcome(self):
        """The orchestrator must not fold Layer 3 into PASS/FAIL accounting.

        Counting a descriptive layer as a failed gate would reintroduce DG7
        through the summary instead of through the layer.
        """
        from src.core.validation.orchestrator import ValidationOrchestrator

        assert 3 in ValidationOrchestrator.DESCRIPTIVE_PANEL_LAYERS
        assert 3 not in ValidationOrchestrator.FORMAL_GATE_LAYERS
        assert ValidationOrchestrator.FORMAL_GATE_LAYERS == (1, 2, 4, 5)


# ---------------------------------------------------------------------------
# 4b.9 — exactly four indicators, all descriptive
# ---------------------------------------------------------------------------


class TestPanelIndicators:
    def test_the_panel_has_exactly_four_indicators(self):
        assert ConsistencyPanel.INDICATORS == (
            "fraction_positive_windows",
            "worst_window",
            "dispersion",
            "sign_test",
        )

    def test_no_indicator_carries_a_threshold_or_a_badge(self):
        """No booleans, no verdicts, no alpha: nothing to render as a badge.

        A `bool` field on this object would be a pass/fail badge by another
        name, and a stored threshold would be the number that produced it.
        """
        forbidden = ("significant", "verdict", "pass", "fail", "badge", "threshold", "alpha", "recommend")
        for field in dataclasses.fields(ConsistencyPanel):
            assert field.type is not bool, f"{field.name} is a boolean badge"
            assert not any(word in field.name.lower() for word in forbidden), (
                f"{field.name} names a threshold or a verdict"
            )

    def test_the_sign_test_p_value_is_labelled_descriptive(self):
        doc = ConsistencyPanel.__doc__ or ""
        field_docs = inspect.getsource(ConsistencyPanel)
        assert "descriptive" in (doc + field_docs).lower()
        assert "sign_test_p_value" in field_docs

    def test_the_indicators_are_computed_from_the_window_performances(self):
        """Ground truth by hand on a five-window fixture."""
        performances = [0.10, -0.04, 0.02, 0.06, -0.01]
        panel = ConsistencyPanel.from_window_performances(performances, metric_name="total_return")

        assert panel.n_windows == 5
        assert panel.fraction_positive_windows == pytest.approx(3 / 5)
        assert panel.worst_window_performance == pytest.approx(-0.04)
        assert panel.worst_window_period == 2
        assert panel.dispersion == pytest.approx(float(np.std(performances, ddof=1)))
        assert panel.sign_test_n_positive == 3
        # Binomial(5, 0.5) upper tail at 3 successes: (10 + 5 + 1) / 32.
        assert panel.sign_test_p_value == pytest.approx(16 / 32)

    def test_non_finite_windows_are_excluded_not_counted_as_losses(self):
        """A window with no valid performance is missing evidence, not a loss."""
        panel = ConsistencyPanel.from_window_performances([0.10, float("nan"), -0.04], metric_name="total_return")
        assert panel.n_windows == 2
        assert panel.fraction_positive_windows == pytest.approx(0.5)

    def test_the_panel_is_frozen(self):
        panel = ConsistencyPanel.from_window_performances([0.1, -0.1], metric_name="total_return")
        with pytest.raises(dataclasses.FrozenInstanceError):
            panel.n_windows = 99  # type: ignore[misc]

    @pytest.mark.parametrize(
        "annotation",
        [
            "bool",
            "Optional[bool]",
            "Tuple[bool, ...]",
            "List[bool]",
        ],
    )
    def test_the_purity_guard_catches_a_boolean_however_it_is_spelled(self, annotation):
        """`field.type is bool` only ever caught ONE spelling.

        `dataclasses` stores the annotation as written. Under
        `from __future__ import annotations`, or with any wrapper — an
        `Optional[bool]`, a tuple of them — the stored value is a STRING or a
        typing object and the identity check silently passes, which lets a badge
        back onto the panel through the one door the guard exists to close.
        """
        namespace = {
            "__name__": "consistency_panel_probe",
            "ConsistencyPanel": ConsistencyPanel,
            "Optional": Optional,
            "Tuple": Tuple,
            "List": List,
            "dataclass": dataclasses.dataclass,
        }
        source = f"@dataclass(frozen=True)\nclass Smuggled(ConsistencyPanel):\n    verdict_flag: {annotation} = None\n"
        exec(compile(source, "<probe>", "exec"), namespace)  # noqa: S102 - the annotation IS the fixture

        with pytest.raises(TypeError, match="boolean"):
            namespace["Smuggled"](
                n_windows=1,
                metric_name="total_return",
                fraction_positive_windows=1.0,
                worst_window_performance=0.1,
                worst_window_period=1,
                dispersion=float("nan"),
                sign_test_n_positive=1,
                sign_test_p_value=0.5,
            )


# ---------------------------------------------------------------------------
# 4b.4 — the summary wording
# ---------------------------------------------------------------------------


class TestSummaryWording:
    def test_the_summary_says_four_gates_plus_one_panel(self):
        from src.core.validation.orchestrator import GATE_COMPOSITION_SUMMARY

        assert GATE_COMPOSITION_SUMMARY == "4 formal gates + 1 descriptive consistency panel"

    def test_the_summary_counts_four_gates_and_excludes_the_panel(self):
        """Five layers ran; four of them are gates, and all four passed."""
        from src.core.validation.orchestrator import GATE_COMPOSITION_SUMMARY, ValidationOrchestrator

        class _Passing:
            recommendation = "PASS"

        class _Panel:
            recommendation = L3_PANEL_STATUS

        class _Stub:
            """Carries the real gate constants; only `layers` is stubbed out
            (its sole use is the execution-time estimate)."""

            FORMAL_GATE_LAYERS = ValidationOrchestrator.FORMAL_GATE_LAYERS
            DESCRIPTIVE_PANEL_LAYERS = ValidationOrchestrator.DESCRIPTIVE_PANEL_LAYERS
            layers: dict = {}

        summary = ValidationOrchestrator._create_validation_summary(
            _Stub(), {1: _Passing(), 2: _Passing(), 3: _Panel(), 4: _Passing(), 5: _Passing()}
        )
        assert summary["gate_composition"] == GATE_COMPOSITION_SUMMARY
        assert summary["formal_gates_executed"] == 4
        assert summary["gates_passed"] == 4
        assert summary["descriptive_panels_executed"] == 1
        assert summary["success_rate"] == pytest.approx(1.0), (
            "the descriptive panel must not dilute the gate success rate"
        )


def test_l3_panel_token_is_registered():
    tokens = {token.name: token.version for token in algo_registry.registered_tokens()}
    assert tokens["l3_panel"] == "v1"
