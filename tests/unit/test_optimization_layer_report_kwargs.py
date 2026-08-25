"""
Unit tests for OptimizationLayer._generate_phase_report threading
adaptive_min_trades / best_n_trades through to the Phase 1 report generator.

TDD: written before the plumbing exists in optimization_layer.py.
"""

from unittest.mock import MagicMock, patch

from src.core.validation.layers.optimization_layer import OptimizationLayer


class TestOptimizationLayerReportThresholdPassthrough:
    def _make_context(self, tmp_path):
        ctx = MagicMock()
        ctx.output_dir = tmp_path
        ctx.strategy_name = "TestStrategy"
        ctx.optimizer.__class__.__name__ = "TestOptimizer"
        ctx.data = MagicMock()
        return ctx

    def _make_optimization_result(self):
        opt_result = MagicMock()
        opt_result.best_params = {"fast_window": 10, "slow_window": 30}
        return opt_result

    def test_generate_phase_report_forwards_threshold_kwargs(self, tmp_path):
        layer = OptimizationLayer()
        ctx = self._make_context(tmp_path)
        opt_result = self._make_optimization_result()

        with patch(
            "src.visualization.generators.phase_generators.optimization_report_generator.OptimizationReportGenerator"
        ) as mock_generator_cls:
            mock_generator = mock_generator_cls.return_value
            mock_generator.generate_phase_report.return_value = tmp_path / "report.html"
            (tmp_path / "report.html").touch()

            layer._generate_phase_report(
                ctx,
                opt_result,
                adaptive_min_trades=15,
                best_n_trades=42,
            )

        _, call_kwargs = mock_generator.generate_phase_report.call_args
        assert call_kwargs["adaptive_min_trades"] == 15
        assert call_kwargs["best_n_trades"] == 42

    def test_generate_phase_report_defaults_are_backward_compatible(self, tmp_path):
        """Calling without the new kwargs must still work (backward compatible)."""
        layer = OptimizationLayer()
        ctx = self._make_context(tmp_path)
        opt_result = self._make_optimization_result()

        with patch(
            "src.visualization.generators.phase_generators.optimization_report_generator.OptimizationReportGenerator"
        ) as mock_generator_cls:
            mock_generator = mock_generator_cls.return_value
            mock_generator.generate_phase_report.return_value = tmp_path / "report.html"
            (tmp_path / "report.html").touch()

            result_path = layer._generate_phase_report(ctx, opt_result)

        assert result_path is not None
        _, call_kwargs = mock_generator.generate_phase_report.call_args
        assert call_kwargs["adaptive_min_trades"] is None
        assert call_kwargs["best_n_trades"] is None
