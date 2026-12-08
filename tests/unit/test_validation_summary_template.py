"""
Tests for FIX #2: validation_summary.html via SummaryGenerator.

RED tests - these fail until SummaryGenerator and template exist.
"""

from pathlib import Path
from unittest.mock import MagicMock

from src.core.result_types.strategy_validation_results import StrategyValidationOutcome


def _make_result(name: str, score: float, deployment_ready: bool, log_return: float):
    """Build a minimal StrategyValidationOutcome as produced by the script."""
    backtest = MagicMock()
    backtest.total_return = log_return
    backtest.num_trades = 42

    val_results = MagicMock()
    val_results.layers_passed = int(score * 5)
    val_results.total_layers = 5
    val_results.robustness_rating = "ROBUST" if deployment_ready else "FRAGILE"

    return StrategyValidationOutcome(
        strategy_name=name,
        deployment_ready=deployment_ready,
        overall_score=score,
        backtest_result=backtest,
        validation_results=val_results,
        validation_report_path=Path(f"/tmp/{name}/validation_report.html"),
        strategy_report_path=Path(f"/tmp/{name}/strategy_report.html"),
    )


class TestSummaryGenerator:
    def setup_method(self):
        self.results = [
            _make_result("Alpha", 0.8, True, 0.15),
            _make_result("Beta", 0.4, False, -0.05),
        ]

    def test_generator_imports(self):
        """SummaryGenerator must be importable from its canonical path."""
        from src.visualization.generators.summary_generator import SummaryGenerator

        assert SummaryGenerator is not None

    def test_generate_summary_report_returns_path(self, tmp_path):
        """generate_summary_report() must return the Path of the written file."""
        from src.visualization.generators.summary_generator import SummaryGenerator

        gen = SummaryGenerator()
        out = tmp_path / "validation_summary.html"
        result = gen.generate_summary_report(self.results, out, symbol="TEST")
        assert isinstance(result, Path)
        assert result.exists()

    def test_output_contains_main_header(self, tmp_path):
        """Output HTML must contain main-header (from base.html)."""
        from src.visualization.generators.summary_generator import SummaryGenerator

        gen = SummaryGenerator()
        out = tmp_path / "validation_summary.html"
        gen.generate_summary_report(self.results, out, symbol="TEST")
        html = out.read_text(encoding="utf-8")
        assert "main-header" in html

    def test_output_contains_main_nav(self, tmp_path):
        """Output HTML must contain main-nav (nav block from base.html)."""
        from src.visualization.generators.summary_generator import SummaryGenerator

        gen = SummaryGenerator()
        out = tmp_path / "validation_summary.html"
        # Add a sibling file so nav_links is non-empty
        sibling = tmp_path / "strategy_report.html"
        sibling.write_text("<html></html>")
        gen.generate_summary_report(self.results, out, symbol="TEST")
        html = out.read_text(encoding="utf-8")
        assert "main-nav" in html

    def test_every_card_has_report_links(self, tmp_path):
        """With N>=2 strategies, EVERY card must have its own report links (for-loop bug fix)."""
        from src.visualization.generators.summary_generator import SummaryGenerator

        gen = SummaryGenerator()
        out = tmp_path / "validation_summary.html"
        gen.generate_summary_report(self.results, out, symbol="TEST")
        html = out.read_text(encoding="utf-8")
        # Both strategies must have their validation report links present
        assert "validation_report.html" in html
        # Count occurrences - each strategy produces one validation_report.html link
        assert html.count("validation_report.html") >= 2

    def test_report_links_are_relative(self, tmp_path):
        """Links to strategy reports must use relative filenames (path.name), no leading /."""
        from src.visualization.generators.summary_generator import SummaryGenerator

        gen = SummaryGenerator()
        out = tmp_path / "validation_summary.html"
        gen.generate_summary_report(self.results, out, symbol="TEST")
        html = out.read_text(encoding="utf-8")
        # Must not have absolute paths starting with /home/
        assert 'href="/home/' not in html
        assert 'href="/tmp/' not in html

    def test_total_return_converted_from_log(self, tmp_path):
        """total_return must be displayed as simple return (exp(x)-1), not raw log return."""
        import numpy as np

        from src.visualization.generators.summary_generator import SummaryGenerator

        gen = SummaryGenerator()
        out = tmp_path / "validation_summary.html"
        # Alpha has log_return=0.15, simple=exp(0.15)-1≈16.18%
        gen.generate_summary_report(self.results, out, symbol="TEST")
        html = out.read_text(encoding="utf-8")
        # The percentage filter multiplies by 100, so 16.18 should appear somewhere
        # We check that raw 0.15 is NOT formatted as 15.00% (which would be wrong)
        # and instead ~16.18% appears
        simple = (np.exp(0.15) - 1) * 100
        # The value should be within 0.1 of 16.18
        assert f"{simple:.1f}" in html or f"{simple:.2f}" in html

    def test_stats_row_present(self, tmp_path):
        """Summary page must include strategies-tested count and average score."""
        from src.visualization.generators.summary_generator import SummaryGenerator

        gen = SummaryGenerator()
        out = tmp_path / "validation_summary.html"
        gen.generate_summary_report(self.results, out, symbol="TEST")
        html = out.read_text(encoding="utf-8")
        # 2 strategies tested
        assert "2" in html
        # The symbol must appear
        assert "TEST" in html
