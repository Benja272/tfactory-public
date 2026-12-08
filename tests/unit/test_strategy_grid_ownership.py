"""
Strategies own their optimization grid — the validation script never guesses units.

Regression for: MeanReversion `entry_threshold` is a z-score (default 2.0) but the
old name-based grid generator treated it as a percentage (0.005..0.03) while
`exit_threshold` stayed at 0.5..2.0, so every combination violated
`exit_threshold < entry_threshold` and Layer 1 raised
"All parameter combinations failed strategy validation". The failed strategy was
then silently dropped from validation_summary.json.
"""

import json
from itertools import product
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import src.scripts.strategy_validation_analysis as sva
from src.core.result_types.strategy_validation_results import StrategyValidationOutcome


def _grid_combinations(grid):
    keys = list(grid.keys())
    return [dict(zip(keys, values)) for values in product(*grid.values())]


class TestBuiltinStrategiesOwnTheirGrid:
    def test_name_based_grid_generator_is_gone(self):
        """No fallback that infers parameter units from parameter names."""
        assert not hasattr(sva, "create_optimized_param_grid")

    @pytest.mark.parametrize("strategy_config", sva.get_default_strategies(), ids=lambda c: c.name)
    def test_every_builtin_declares_a_non_empty_grid(self, strategy_config):
        grid = strategy_config.optimization_grid
        assert isinstance(grid, dict) and grid
        assert set(grid) == set(strategy_config.parameters), "grid must cover exactly the strategy parameters"
        assert all(len(values) > 1 for values in grid.values()), "a grid with a single value optimizes nothing"

    @pytest.mark.parametrize("strategy_config", sva.get_default_strategies(), ids=lambda c: c.name)
    def test_every_grid_combination_passes_strategy_validation(self, strategy_config):
        """The grid is expressed in the strategy's own units, so no combination is rejected."""
        strategy_class = strategy_config.strategy_class
        combinations = _grid_combinations(strategy_config.optimization_grid)
        assert len(combinations) >= 36
        for params in combinations:
            strategy_class(params)

    def test_default_parameters_are_inside_their_grid(self):
        for strategy_config in sva.get_default_strategies():
            for name, default in strategy_config.parameters.items():
                assert default in strategy_config.optimization_grid[name], (
                    f"{strategy_config.name}.{name}={default} not in grid"
                )


class TestResolveParamGrid:
    def test_returns_the_declared_grid(self):
        grid = {"lookback_window": [10, 20], "entry_threshold": [2.0, 3.0]}
        config = sva.StrategyConfig(
            name="X",
            strategy_class=object,
            parameters={"lookback_window": 20, "entry_threshold": 2.0},
            optimization_grid=grid,
        )
        assert sva.resolve_param_grid(config) == grid

    @pytest.mark.parametrize("missing", [None, {}])
    def test_missing_grid_is_an_error_not_a_guess(self, missing):
        config = sva.StrategyConfig(
            name="Orphan", strategy_class=object, parameters={"lookback_window": 20}, optimization_grid=missing
        )
        with pytest.raises(ValueError, match="Orphan.*optimization_grid"):
            sva.resolve_param_grid(config)

    def test_absent_key_is_an_error_not_a_guess(self):
        config = sva.StrategyConfig(name="Orphan", strategy_class=object, parameters={"lookback_window": 20})
        with pytest.raises(ValueError, match="Orphan.*optimization_grid"):
            sva.resolve_param_grid(config)


def _success_result(name: str) -> StrategyValidationOutcome:
    backtest = MagicMock()
    backtest.total_return = 0.1
    backtest.num_trades = 12
    val_results = MagicMock()
    val_results.layers_passed = 1
    val_results.total_layers = 5
    val_results.robustness_rating = "MIXED"
    return StrategyValidationOutcome(
        strategy_name=name,
        deployment_ready=False,
        overall_score=0.2,
        backtest_result=backtest,
        validation_results=val_results,
        validation_report_path=Path(f"/tmp/{name}/validation_report.html"),
        strategy_report_path=Path(f"/tmp/{name}/strategy_report.html"),
    )


def _failed_result(name: str, error: str) -> StrategyValidationOutcome:
    return StrategyValidationOutcome(strategy_name=name, error=error, deployment_ready=False, overall_score=0.0)


class TestFailedStrategiesStayInTheSummary:
    ERROR = "Layer 1 optimization failed: All parameter combinations failed strategy validation"

    def test_summary_json_lists_the_failed_strategy_with_its_error(self, tmp_path):
        results = [_success_result("Alpha"), _failed_result("MeanReversion", self.ERROR)]

        sva.export_summary_json(results, tmp_path)

        summary = json.loads((tmp_path / "validation_summary.json").read_text(encoding="utf-8"))
        assert summary["total_strategies"] == 2
        assert summary["deployment_ready_count"] == 0
        by_name = {s["name"]: s for s in summary["strategies"]}
        failed = by_name["MeanReversion"]
        assert failed["error"] == self.ERROR
        assert failed["robustness_rating"] == "ERROR"
        assert failed["deployment_ready"] is False
        assert "error" not in by_name["Alpha"]

    def test_summary_html_renders_the_failed_strategy_with_its_error(self, tmp_path):
        from src.visualization.generators.summary_generator import SummaryGenerator

        results = [_success_result("Alpha"), _failed_result("MeanReversion", self.ERROR)]
        out = tmp_path / "validation_summary.html"

        SummaryGenerator().generate_summary_report(results, out, symbol="TEST")

        html = out.read_text(encoding="utf-8")
        assert "MeanReversion" in html
        assert self.ERROR in html
        assert "Validation Failed" in html

    def test_create_summary_report_keeps_failed_strategies(self, tmp_path):
        results = [_success_result("Alpha"), _failed_result("MeanReversion", self.ERROR)]

        sva.create_summary_report(results, tmp_path, "TEST")

        summary = json.loads((tmp_path / "validation_summary.json").read_text(encoding="utf-8"))
        assert {s["name"] for s in summary["strategies"]} == {"Alpha", "MeanReversion"}
