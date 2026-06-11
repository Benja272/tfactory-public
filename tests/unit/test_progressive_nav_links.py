"""
Tests for FIX #3: progressive_generator.py nav menu, css_path, and relative links.

RED tests - these fail until _render_progressive_report() uses generate_report().
"""

from pathlib import Path
from unittest.mock import MagicMock


class TestProgressiveNavLinks:
    def _init_generator(self, tmp_path: Path):
        """Helper: set up a ProgressiveValidationGenerator with a sibling HTML file."""
        from src.visualization.generators.progressive_generator import (
            ProgressiveValidationGenerator,
        )

        # Create a sibling HTML file so nav_links is non-empty after generate_report
        sibling = tmp_path / "strategy_report.html"
        sibling.write_text("<html></html>")

        gen = ProgressiveValidationGenerator()
        strategy_info = {"name": "TestStrategy", "symbol": "TEST"}
        out = tmp_path / "progressive_validation.html"
        gen.initialize_progressive_report(out, strategy_info, layer_numbers=[1, 2])
        return gen, out

    def test_output_contains_main_header(self, tmp_path):
        """Progressive report must contain main-header (from base.html via generate_report)."""
        gen, out = self._init_generator(tmp_path)
        html = out.read_text(encoding="utf-8")
        assert "main-header" in html

    def test_output_contains_nav_list(self, tmp_path):
        """Progressive report must have a populated nav-list (css_path + nav_links set)."""
        gen, out = self._init_generator(tmp_path)
        html = out.read_text(encoding="utf-8")
        assert "nav-list" in html

    def test_css_path_is_non_empty(self, tmp_path):
        """The css_path link must reference a non-empty href (not blank)."""
        gen, out = self._init_generator(tmp_path)
        html = out.read_text(encoding="utf-8")
        # base.html renders: <link rel="stylesheet" href="{{ css_path }}">
        # We check the href is not empty (not href="")
        assert 'href=""' not in html
        # The CSS link must exist
        assert "trading.css" in html

    def test_finalize_preserves_nav(self, tmp_path):
        """After finalize_progressive_report(), the nav must still be present."""
        gen, out = self._init_generator(tmp_path)
        gen.finalize_progressive_report()
        html = out.read_text(encoding="utf-8")
        assert "main-header" in html
        assert "nav-list" in html

    def test_detailed_report_link_is_relative(self, tmp_path):
        """detailed_report_path set on a LayerInfo must render as relative href."""
        from src.visualization.generators.progressive_generator import (
            ProgressiveValidationGenerator,
        )

        gen = ProgressiveValidationGenerator()
        strategy_info = {"name": "TestStrategy", "symbol": "TEST"}
        out = tmp_path / "progressive_validation.html"
        gen.initialize_progressive_report(out, strategy_info, layer_numbers=[1])

        # Simulate layer 1 completing with a phase report at an absolute path
        phase_report = tmp_path / "phase1_optimization.html"
        phase_report.write_text("<html>phase</html>")

        mock_result = MagicMock()
        mock_result.recommendation = "PASS"
        mock_result.p_value = None
        mock_result.best_params = {}

        gen.layers[1].complete(mock_result)
        gen.layers[1].set_detailed_report(str(phase_report))

        # Re-render by calling finalize
        gen.finalize_progressive_report()

        html = out.read_text(encoding="utf-8")

        # The absolute path must NOT appear as a link href
        assert f'href="{tmp_path}' not in html
        assert 'href="/home/' not in html

        # The relative filename must appear
        assert "phase1_optimization.html" in html

    def test_no_target_blank_on_detailed_report_link(self, tmp_path):
        """The detailed report link must NOT have target="_blank"."""
        from src.visualization.generators.progressive_generator import (
            ProgressiveValidationGenerator,
        )

        gen = ProgressiveValidationGenerator()
        strategy_info = {"name": "TestStrategy", "symbol": "TEST"}
        out = tmp_path / "progressive_validation.html"
        gen.initialize_progressive_report(out, strategy_info, layer_numbers=[1])

        phase_report = tmp_path / "phase1_optimization.html"
        phase_report.write_text("<html>phase</html>")

        mock_result = MagicMock()
        mock_result.recommendation = "PASS"
        mock_result.p_value = None
        mock_result.best_params = {}

        gen.layers[1].complete(mock_result)
        gen.layers[1].set_detailed_report(str(phase_report))
        gen.finalize_progressive_report()

        html = out.read_text(encoding="utf-8")
        assert 'target="_blank"' not in html
