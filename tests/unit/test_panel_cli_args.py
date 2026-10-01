"""Argument contract of the panel validation entry point (`--symbols`)."""

from pathlib import Path

import pytest

from src.scripts.strategy_validation_analysis import build_arg_parser, panel_output_dir, run_panel_cli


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
