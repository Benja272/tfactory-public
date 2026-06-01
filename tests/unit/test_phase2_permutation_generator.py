"""
Tests for Phase 2 Permutation Report Generator.

Strict TDD: tests written before implementation.
Uses synthetic data per tfactory-testing skill.
"""

import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.core.result_types.tester_results import PermutationResults


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def make_permutation_results(
    *,
    test_statistic: float = 1.45,
    p_value: float = 0.023,
    ci_lower: float = -0.50,
    ci_upper: float = 1.20,
    effect_size: float = 0.72,
    is_significant: bool = True,
    n_samples: int = 500,
    method: str = "in_sample_overfitting_test_full_shuffle",
) -> PermutationResults:
    """Build a synthetic PermutationResults with the canonical fields."""
    return PermutationResults(
        test_statistic=test_statistic,
        p_value=p_value,
        confidence_interval=(ci_lower, ci_upper),
        effect_size=effect_size,
        is_significant=is_significant,
        n_samples=n_samples,
        method=method,
    )


def make_strategy_info() -> dict:
    return {
        "name": "TestStrategy",
        "description": "Synthetic strategy for unit tests",
        "parameters": {"fast_window": 10, "slow_window": 30},
    }


# ---------------------------------------------------------------------------
# Generator tests
# ---------------------------------------------------------------------------


class TestPermutationReportGenerator:
    """Unit tests for PermutationReportGenerator."""

    def test_generator_imports(self):
        """Generator can be imported without error."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        assert PermutationReportGenerator is not None

    def test_generator_phase_number_and_name(self):
        """Phase number is 2 and phase name is set."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        gen = PermutationReportGenerator()
        assert gen.phase_number == 2
        assert gen.phase_name is not None
        assert len(gen.phase_name) > 0

    def test_generator_inherits_base_phase_generator(self):
        """PermutationReportGenerator is a BasePhaseGenerator subclass."""
        from src.visualization.generators.phase_generators.base_phase_generator import BasePhaseGenerator
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        assert issubclass(PermutationReportGenerator, BasePhaseGenerator)

    def test_generate_phase_report_returns_path(self, tmp_path):
        """generate_phase_report writes the HTML file and returns a Path."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        results = make_permutation_results()
        strategy_info = make_strategy_info()
        output_path = tmp_path / "test_phase2_permutation.html"

        gen = PermutationReportGenerator()
        returned_path = gen.generate_phase_report(
            phase_results=results,
            output_path=output_path,
            strategy_info=strategy_info,
        )

        assert returned_path is not None
        assert isinstance(returned_path, Path)
        assert returned_path.exists()
        assert returned_path.suffix == ".html"

    def test_report_html_is_non_empty(self, tmp_path):
        """The generated HTML file has substantial content."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        results = make_permutation_results()
        output_path = tmp_path / "test_report.html"

        gen = PermutationReportGenerator()
        returned_path = gen.generate_phase_report(
            phase_results=results,
            output_path=output_path,
            strategy_info=make_strategy_info(),
        )

        html = returned_path.read_text(encoding="utf-8")
        assert len(html) > 1000, "HTML report is suspiciously short"

    def test_report_contains_phase_badge(self, tmp_path):
        """HTML contains 'Phase 2' marker."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        results = make_permutation_results()
        output_path = tmp_path / "test_report.html"

        gen = PermutationReportGenerator()
        path = gen.generate_phase_report(results, output_path, make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert "Phase 2" in html

    def test_report_contains_p_value(self, tmp_path):
        """HTML contains the p-value from the result."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        results = make_permutation_results(p_value=0.023)
        output_path = tmp_path / "test_report.html"

        gen = PermutationReportGenerator()
        path = gen.generate_phase_report(results, output_path, make_strategy_info())
        html = path.read_text(encoding="utf-8")

        # p-value 0.023 should appear somewhere (formatted)
        assert "0.023" in html or "0.0230" in html

    def test_report_contains_test_statistic(self, tmp_path):
        """HTML contains the test statistic value."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        results = make_permutation_results(test_statistic=1.45)
        output_path = tmp_path / "test_report.html"

        gen = PermutationReportGenerator()
        path = gen.generate_phase_report(results, output_path, make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert "1.45" in html or "1.4500" in html

    def test_report_contains_effect_size(self, tmp_path):
        """HTML contains the effect size value."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        results = make_permutation_results(effect_size=0.72)
        output_path = tmp_path / "test_report.html"

        gen = PermutationReportGenerator()
        path = gen.generate_phase_report(results, output_path, make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert "0.72" in html or "0.7200" in html

    def test_report_contains_significance_verdict_when_significant(self, tmp_path):
        """HTML shows a clear significance verdict for a significant result."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        results = make_permutation_results(is_significant=True, p_value=0.02)
        output_path = tmp_path / "test_report.html"

        gen = PermutationReportGenerator()
        path = gen.generate_phase_report(results, output_path, make_strategy_info())
        html = path.read_text(encoding="utf-8")

        # Either "PASS", "significant", or similar verdict language
        html_lower = html.lower()
        assert any(word in html_lower for word in ["significant", "pass", "genuine"])

    def test_report_contains_significance_verdict_when_not_significant(self, tmp_path):
        """HTML shows a clear non-significance verdict when p > 0.05."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        results = make_permutation_results(is_significant=False, p_value=0.34)
        output_path = tmp_path / "test_report.html"

        gen = PermutationReportGenerator()
        path = gen.generate_phase_report(results, output_path, make_strategy_info())
        html = path.read_text(encoding="utf-8")

        html_lower = html.lower()
        assert any(word in html_lower for word in ["not significant", "fail", "overfitting", "0.34"])

    def test_report_contains_confidence_interval(self, tmp_path):
        """HTML contains both CI bounds."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        results = make_permutation_results(ci_lower=-0.50, ci_upper=1.20)
        output_path = tmp_path / "test_report.html"

        gen = PermutationReportGenerator()
        path = gen.generate_phase_report(results, output_path, make_strategy_info())
        html = path.read_text(encoding="utf-8")

        # At least one CI bound value appears
        assert "-0.50" in html or "-0.5000" in html or "1.20" in html or "1.2000" in html

    def test_report_contains_n_samples(self, tmp_path):
        """HTML contains the permutation sample count."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        results = make_permutation_results(n_samples=500)
        output_path = tmp_path / "test_report.html"

        gen = PermutationReportGenerator()
        path = gen.generate_phase_report(results, output_path, make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert "500" in html

    def test_report_contains_null_distribution_chart(self, tmp_path):
        """HTML contains an embedded Plotly chart (null distribution histogram)."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        results = make_permutation_results()
        output_path = tmp_path / "test_report.html"

        gen = PermutationReportGenerator()
        path = gen.generate_phase_report(results, output_path, make_strategy_info())
        html = path.read_text(encoding="utf-8")

        # Plotly charts produce a div + script block
        assert "plotly" in html.lower() or "Plotly" in html

    def test_report_contains_effect_size_analysis_section(self, tmp_path):
        """HTML contains an effect size analysis section."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        results = make_permutation_results(effect_size=0.72)
        output_path = tmp_path / "test_report.html"

        gen = PermutationReportGenerator()
        path = gen.generate_phase_report(results, output_path, make_strategy_info())
        html = path.read_text(encoding="utf-8")

        html_lower = html.lower()
        assert "effect size" in html_lower or "cohen" in html_lower

    def test_report_contains_strategy_name(self, tmp_path):
        """HTML contains the strategy name from strategy_info."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        strategy_info = {"name": "UniqueStrategyXYZ", "description": "A unique test strategy"}
        results = make_permutation_results()
        output_path = tmp_path / "test_report.html"

        gen = PermutationReportGenerator()
        path = gen.generate_phase_report(results, output_path, strategy_info)
        html = path.read_text(encoding="utf-8")

        assert "UniqueStrategyXYZ" in html

    def test_report_method_name_in_html(self, tmp_path):
        """The permutation method string appears in the report."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        results = make_permutation_results(method="in_sample_overfitting_test_trend_preserving")
        output_path = tmp_path / "test_report.html"

        gen = PermutationReportGenerator()
        path = gen.generate_phase_report(results, output_path, make_strategy_info())
        html = path.read_text(encoding="utf-8")

        # The method name or its human-readable rendering should appear
        assert "trend" in html.lower() or "trend_preserving" in html or "in_sample" in html.lower()

    def test_report_large_p_value_shows_fail_verdict(self, tmp_path):
        """A p=0.99 result clearly surfaces as a failure verdict."""
        from src.visualization.generators.phase_generators.permutation_report_generator import (
            PermutationReportGenerator,
        )

        results = make_permutation_results(p_value=0.99, is_significant=False, effect_size=-0.1)
        output_path = tmp_path / "test_report.html"

        gen = PermutationReportGenerator()
        path = gen.generate_phase_report(results, output_path, make_strategy_info())
        html = path.read_text(encoding="utf-8")

        html_lower = html.lower()
        # 0.99 or FAIL or not significant must appear
        assert "0.99" in html or "fail" in html_lower or "not significant" in html_lower


# ---------------------------------------------------------------------------
# PermutationLayer integration tests
# ---------------------------------------------------------------------------


class TestPermutationLayerPhaseReport:
    """Tests that PermutationLayer._generate_phase_report() works correctly."""

    def _make_mock_context(self, tmp_path, enable_phase_reports: bool = True):
        """Build a minimal mock LayerExecutionContext."""
        ctx = MagicMock()
        ctx.enable_phase_reports = enable_phase_reports
        ctx.output_dir = tmp_path if enable_phase_reports else None
        ctx.strategy_name = "TestStrategy"
        ctx.optimizer.__class__.__name__ = "TestOptimizer"
        return ctx

    def test_generate_phase_report_method_exists(self):
        """PermutationLayer has _generate_phase_report method."""
        from src.core.validation.layers.permutation_layer import PermutationLayer

        layer = PermutationLayer()
        assert hasattr(layer, "_generate_phase_report")
        assert callable(layer._generate_phase_report)

    def test_generate_phase_report_creates_file(self, tmp_path):
        """_generate_phase_report writes an HTML file and returns its Path."""
        from src.core.validation.layers.permutation_layer import PermutationLayer

        layer = PermutationLayer()
        ctx = self._make_mock_context(tmp_path, enable_phase_reports=True)
        results = make_permutation_results()

        returned_path = layer._generate_phase_report(ctx, results)

        assert returned_path is not None
        assert isinstance(returned_path, Path)
        assert returned_path.exists()

    def test_generate_phase_report_filename_contains_phase2(self, tmp_path):
        """Generated report filename contains 'phase2'."""
        from src.core.validation.layers.permutation_layer import PermutationLayer

        layer = PermutationLayer()
        ctx = self._make_mock_context(tmp_path, enable_phase_reports=True)
        results = make_permutation_results()

        path = layer._generate_phase_report(ctx, results)

        assert "phase2" in path.name.lower()

    def test_generate_phase_report_filename_contains_strategy_name(self, tmp_path):
        """Generated filename incorporates strategy safe-name."""
        from src.core.validation.layers.permutation_layer import PermutationLayer

        layer = PermutationLayer()
        ctx = self._make_mock_context(tmp_path, enable_phase_reports=True)
        ctx.strategy_name = "MyStrategyName"
        results = make_permutation_results()

        path = layer._generate_phase_report(ctx, results)

        # safe name = lowercase, spaces replaced with underscores
        assert "mystrategyname" in path.name.lower() or "my_strategy_name" in path.name.lower()

    def test_generate_phase_report_returns_none_when_disabled(self, tmp_path):
        """Returns None when enable_phase_reports is False."""
        from src.core.validation.layers.permutation_layer import PermutationLayer

        layer = PermutationLayer()
        # When disabled the guard should prevent execution
        ctx = self._make_mock_context(tmp_path, enable_phase_reports=False)
        results = make_permutation_results()

        # Call _generate_phase_report directly; it should return None if disabled
        # (the guard is in _execute_layer, but _generate_phase_report itself
        #  can also fail gracefully when output_dir is None)
        ctx.output_dir = None
        returned = layer._generate_phase_report(ctx, results)
        assert returned is None

    def test_detailed_report_path_set_on_result(self, tmp_path):
        """When enable_phase_reports is True, result.detailed_report_path is set."""
        from src.core.validation.layers.permutation_layer import PermutationLayer

        layer = PermutationLayer()
        ctx = self._make_mock_context(tmp_path, enable_phase_reports=True)
        results = make_permutation_results()

        path = layer._generate_phase_report(ctx, results)

        # The returned path is set on the result by _execute_layer;
        # here we just assert the path is valid HTML
        assert path is not None
        html = path.read_text(encoding="utf-8")
        assert "Phase 2" in html
