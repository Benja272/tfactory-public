"""
Monkey Test (Exposure-Segment Placement) Report Generator

Renders the P5 exposure-segment monkey test result (`MonkeyPlacementResults`):

- what the compound null actually says (VT3) — a rejection is evidence for
  edge, not proof of it, because permuting segment placement also breaks any
  serial structure the layout carried;
- the reduced-evidence accounting (VT8) — valid vs attempted replicates and
  the attainable p-value floor `p_min`, so thin evidence is visible rather
  than a confident-looking number quoted out of context;
- the measured null granularity (VT1), reported and never a gate.

This diagnostic is OPTIONAL — it never contributes to `deployment_ready` or
the 4-gate count (VT7) — so its verdict renders as neutral information, never
a red FAIL banner, mirroring the NOT_VALIDATABLE styling used elsewhere.

NOTE (P11 manifest boundary): this generator is not yet called from
`src/core/validation/layers/monkey_test_layer.py` (out of `src/visualization/**`,
out of this phase's manifest). See `apply-progress.md` for the wiring gap this
leaves open for a follow-up phase.
"""

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

from .base_phase_generator import BasePhaseGenerator

if TYPE_CHECKING:
    from src.core.validation.results.monkey_test_results import MonkeyPlacementResults


def _fmt4(value: Any) -> str:
    """Format a value to 4 decimals, guarding non-finite values (NaN, +/-inf)."""
    try:
        if value is None or not math.isfinite(value):
            return "N/A"
    except TypeError:
        return "N/A"
    return f"{value:.4f}"


class MonkeyTestReportGenerator(BasePhaseGenerator):
    """Generate the exposure-segment monkey test detailed report."""

    def __init__(self, template_dir: Optional[str] = None):
        super().__init__(template_dir)
        self.phase_number = None
        self.phase_name = "Monkey Test (Exposure-Segment Placement)"

    def generate_phase_report(
        self,
        monkey_results: "MonkeyPlacementResults",
        output_path: Union[str, Path],
        strategy_info: Dict[str, Any],
        title: Optional[str] = None,
        **kwargs,
    ) -> Path:
        """Generate the monkey test detailed report.

        Parameters
        ----------
        monkey_results : MonkeyPlacementResults
            Result of the P5 exposure-segment placement monkey test
        output_path : str or Path
            Output file path for the HTML report
        strategy_info : Dict[str, Any]
            Information about the strategy being validated
        title : str, optional
            Custom report title
        """
        if title is None:
            strategy_name = strategy_info.get("name", "Strategy")
            title = f"{strategy_name} - Monkey Test (Exposure-Segment Placement)"

        context = self.get_phase_template_context(monkey_results, strategy_info, title)
        context.update({"monkey_summary": self._create_monkey_summary(monkey_results)})

        return self.generate_report("monkey_test_report.html", output_path, context)

    @staticmethod
    def _create_monkey_summary(result: "MonkeyPlacementResults") -> Dict[str, Any]:
        """Flatten the P5 typed result for the template (VT1/VT3/VT8).

        Every value comes straight off `result` — this generator computes
        nothing statistical, it only formats what the layer already measured.
        """
        if result.recommendation == "NOT_VALIDATABLE":
            verdict = "NOT_VALIDATABLE"
            verdict_class = "neutral"
        elif result.is_significant:
            verdict = "PASS"
            verdict_class = "positive"
        else:
            verdict = "FAIL"
            verdict_class = "negative"

        series_kind = result.series_kind
        granularity = result.granularity
        provenance = result.scoring_provenance

        return {
            "verdict": verdict,
            "verdict_class": verdict_class,
            "recommendation": result.recommendation,
            "original_performance": result.original_performance,
            "original_performance_fmt": _fmt4(result.original_performance),
            "percentile_rank": result.percentile_rank,
            "percentile_rank_fmt": _fmt4(result.percentile_rank),
            "p_value_fmt": _fmt4(result.p_value),
            "p_min_fmt": _fmt4(result.p_min),
            "n_valid": result.n_valid,
            "n_attempted": result.n_attempted,
            "n_failed": result.n_attempted - result.n_valid,
            "series_kind": series_kind.value if series_kind is not None else None,
            "series_label": result.series_label,
            "compound_null_declaration": result.compound_null_declaration,
            "placement_algorithm": result.placement_algorithm.value,
            "n_segments": result.n_segments,
            "n_trades": result.n_trades,
            "n_reversals": result.n_reversals,
            "time_in_market_layout_pct": f"{result.time_in_market_layout * 100:.1f}",
            "trade_durations_summary": result.trade_durations_summary,
            "granularity_distinct": granularity.distinct_count if granularity is not None else None,
            "granularity_resolves_alpha": (granularity.resolves_alpha if granularity is not None else None),
            "placement_assignments": result.placement_assignments,
            "placement_distinct_layouts_lower_bound": result.placement_distinct_layouts_lower_bound,
            "scoring_function": provenance.scoring_function if provenance is not None else None,
        }
