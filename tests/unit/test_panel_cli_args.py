"""Argument contract of the panel validation entry point (`--symbols`, `--design-symbols`, `--alpha`)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.validation.base.config_classes import (
    PermutationLayerConfig,
    WalkForwardLayerConfig,
    WFPermutationLayerConfig,
)
from src.scripts import strategy_validation_analysis
from src.scripts.panel_validation import DEFAULT_PANEL_ALPHA, PanelLayerConfigs
from src.scripts.strategy_validation_analysis import build_arg_parser, main, panel_output_dir, run_panel_cli


class TestPanelSymbolsArgument:
    def test_accepts_comma_separated_symbols(self):
        args = build_arg_parser().parse_args(["--symbols", "XOM,CVX,COP"])
        assert args.symbols == ["XOM", "CVX", "COP"]

    def test_normalizes_case_and_whitespace(self):
        args = build_arg_parser().parse_args(["--symbols", "xom, cvx"])
        assert args.symbols == ["XOM", "CVX"]

    def test_single_asset_default_is_untouched(self):
        args = build_arg_parser().parse_args([])
        assert args.symbols is None
        assert args.symbol == "AAPL"

    def test_rejects_a_single_symbol(self):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(["--symbols", "XOM"])

    def test_rejects_duplicate_symbols(self):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(["--symbols", "XOM,XOM"])

    def test_rejects_symbol_together_with_symbols(self):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(["--symbol", "XOM", "--symbols", "XOM,CVX"])


class TestPanelRouting:
    def test_output_dir_for_custom_strategy(self):
        path = panel_output_dir("custom", "cvx_rsi_range", ["XOM", "CVX"])
        assert path == Path("strategies/cvx_rsi_range/reports/panel")

    def test_output_dir_for_builtin_strategy(self):
        assert panel_output_dir("ma", None, ["XOM", "CVX", "COP"]) == Path("test_outputs/panel_xom_cvx_cop")

    def test_panel_refuses_strategy_all_before_any_fetch(self):
        args = build_arg_parser().parse_args(["--symbols", "XOM,CVX"])
        assert run_panel_cli(args) == 1

    def test_panel_refuses_custom_without_name_before_any_fetch(self):
        args = build_arg_parser().parse_args(["--symbols", "XOM,CVX", "--strategy", "custom"])
        assert run_panel_cli(args) == 1


class TestDesignSymbolsArgument:
    def test_accepts_and_normalizes_design_symbols(self):
        args = build_arg_parser().parse_args(["--symbols", "AAA,BBB", "--design-symbols", "xom, cop,slb"])
        assert args.design_symbols == ["XOM", "COP", "SLB"]

    def test_absent_flag_means_split_not_declared(self):
        args = build_arg_parser().parse_args(["--symbols", "AAA,BBB"])
        assert args.design_symbols is None

    def test_rejects_duplicate_design_symbols(self):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(["--symbols", "AAA,BBB", "--design-symbols", "XOM,XOM"])

    def test_rejects_an_empty_design_list(self):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(["--symbols", "AAA,BBB", "--design-symbols", " , "])

    def test_overlap_is_refused_before_any_fetch(self):
        args = build_arg_parser().parse_args(
            ["--symbols", "XOM,CVX", "--strategy", "ma", "--design-symbols", "COP,CVX"]
        )
        assert run_panel_cli(args) == 1


class TestAlphaArgument:
    def test_default_is_not_set_and_resolves_to_0_05(self):
        args = build_arg_parser().parse_args(["--symbols", "AAA,BBB"])
        assert args.alpha is None
        assert DEFAULT_PANEL_ALPHA == 0.05

    def test_accepts_a_level_in_the_open_unit_interval(self):
        args = build_arg_parser().parse_args(["--symbols", "AAA,BBB", "--alpha", "0.005"])
        assert args.alpha == 0.005

    @pytest.mark.parametrize("raw", ["0", "1", "-0.01", "1.5", "nan", "inf", "abc"])
    def test_rejects_a_level_outside_the_open_unit_interval(self, raw):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(["--symbols", "AAA,BBB", "--alpha", raw])

    def test_alpha_without_symbols_is_refused(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["strategy_validation_analysis.py", "--alpha", "0.005"])
        with pytest.raises(SystemExit):
            main()


class TestPanelLayerConfigsWithAlpha:
    def test_sets_the_gated_layers_and_keeps_every_other_field(self):
        base = PanelLayerConfigs(
            permutation=PermutationLayerConfig(n_permutations=25),
            walk_forward=WalkForwardLayerConfig(train_size=150),
            wf_permutation=WFPermutationLayerConfig(n_permutations=30),
        )
        configs = base.with_alpha(0.005)
        assert configs.permutation == PermutationLayerConfig(n_permutations=25, alpha=0.005)
        assert configs.wf_permutation == WFPermutationLayerConfig(n_permutations=30, alpha=0.005)
        assert configs.walk_forward == base.walk_forward
        assert base.permutation.alpha == base.wf_permutation.alpha == 0.05

    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, float("nan")])
    def test_rejects_a_level_outside_the_open_unit_interval(self, alpha):
        with pytest.raises(ValueError, match="alpha must be in"):
            PanelLayerConfigs().with_alpha(alpha)


class TestPanelCliPassesAlpha:
    @pytest.fixture
    def captured(self, monkeypatch):
        calls = {}

        def fake_run(**kwargs):
            calls.update(kwargs)
            return SimpleNamespace(
                summary=SimpleNamespace(layers=[]), html_path=Path("report.html"), json_path=Path("summary.json")
            )

        monkeypatch.setattr(strategy_validation_analysis, "fetch_market_data", lambda *a: (SimpleNamespace(), None))
        monkeypatch.setattr(strategy_validation_analysis, "run_panel_validation", fake_run)
        return calls

    @pytest.mark.parametrize("argv,expected", [([], 0.05), (["--alpha", "0.005"], 0.005)])
    def test_layer_configs_carry_the_requested_alpha(self, captured, argv, expected):
        args = build_arg_parser().parse_args(["--symbols", "AAA,BBB", "--strategy", "ma", *argv])
        assert run_panel_cli(args) == 0
        configs = captured["layer_configs"]
        assert configs.permutation.alpha == configs.wf_permutation.alpha == expected
        assert configs == PanelLayerConfigs().with_alpha(expected)
