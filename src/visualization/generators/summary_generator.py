"""
Summary report generator using Jinja2 templates.

Generates a multi-strategy validation summary HTML report via the base template
system, giving it a proper header, nav menu, and consistent CSS.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from src.core.result_types.tester_results import LAYERS_PASSED_NOTE
from src.visualization.generators.base_generator import BaseGenerator


class SummaryGenerator(BaseGenerator):
    """
    Generate a multi-strategy validation summary report.

    Takes the list of per-strategy validation result dicts produced by
    strategy_validation_analysis.py and renders a proper HTML page that
    extends base.html (header + nav + trading.css included automatically).
    """

    def __init__(self, template_dir: Optional[str] = None):
        """Initialize summary report generator."""
        super().__init__(template_dir)

    def generate_summary_report(
        self,
        validation_results: List[Dict[str, Any]],
        output_path: Union[str, Path],
        symbol: str,
    ) -> Path:
        """
        Generate validation summary HTML report.

        Parameters
        ----------
        validation_results : List[Dict[str, Any]]
            List of per-strategy result dicts.  Each dict must have:
              - strategy_name: str
              - deployment_ready: bool
              - overall_score: float  (fraction 0-1)
              - error: str  (present only when validation crashed; the fields below are then absent)
              - backtest_result: object with .total_return (log return) and .num_trades
              - validation_results: object with .layers_passed, .total_layers, .robustness_rating
              - validation_report_path: Optional[Path]
              - strategy_report_path: Optional[Path]
        output_path : Path
            Destination HTML file.
        symbol : str
            Ticker symbol shown in page title / heading.

        Returns
        -------
        Path
            Absolute path to the written HTML file.
        """
        output_path = Path(output_path)

        strategies = []
        for r in sorted(validation_results, key=lambda x: x["overall_score"], reverse=True):
            # A strategy whose validation crashed has no metrics — only the error to show
            if "error" in r:
                strategies.append(
                    {
                        "strategy_name": r["strategy_name"],
                        "deployment_ready": False,
                        "overall_score": r["overall_score"],
                        "error": r["error"],
                    }
                )
                continue

            # Convert log return to simple return for display
            log_ret = r["backtest_result"].total_return
            simple_ret = np.exp(log_ret) - 1

            val_res = r["validation_results"]
            backtest_res = r["backtest_result"]

            # Compute relative report hrefs (use filename only — no leading path)
            validation_href = None
            strategy_href = None
            if r.get("validation_report_path"):
                validation_href = Path(r["validation_report_path"]).name
            if r.get("strategy_report_path"):
                strategy_href = Path(r["strategy_report_path"]).name

            strategies.append(
                {
                    "strategy_name": r["strategy_name"],
                    "deployment_ready": r["deployment_ready"],
                    "overall_score": r["overall_score"],
                    "total_return_simple": simple_ret,
                    "num_trades": backtest_res.num_trades,
                    "layers_passed": val_res.layers_passed,
                    "total_layers": val_res.total_layers,
                    "robustness_rating": val_res.robustness_rating,
                    "validation_report_href": validation_href,
                    "strategy_report_href": strategy_href,
                }
            )

        average_score = sum(s["overall_score"] for s in strategies) / len(strategies) if strategies else 0.0

        context = self.get_default_context(
            title=f"Strategy Validation Summary — {symbol}",
            subtitle=f"Comprehensive 5-Layer Validation Analysis for {symbol}",
        )
        context.update(
            {
                "symbol": symbol,
                "strategies": strategies,
                "average_score": average_score,
                "layers_passed_note": LAYERS_PASSED_NOTE,
            }
        )

        return self.generate_report("validation_summary.html", output_path, context)
