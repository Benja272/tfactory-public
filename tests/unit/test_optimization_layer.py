"""Panel Layer 1 (design §3, Slice B2): descriptive full-history grid search
over `context.get_insample_universe()`, no verdict field.

Ground truth: `specs/portfolio-validation-pipeline/spec.md` (PVP1),
`specs/validation-transparency/spec.md` (VT-P1), design.md §3.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.panel_grid_evaluator import PanelGridEvaluator, PanelParameterGrid
from src.core.portfolio_objective import PanelObjective
from src.core.result_types.optimization_results import PanelOptimizationLayerResult
from src.core.strategies import MovingAverageCrossStrategy, Strategy
from src.core.validation.base.config_classes import OptimizationLayerConfig, PortfolioValidationConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.optimization_layer import OptimizationLayer
from src.core.validation.layers.walk_forward_layer import PanelAdmissionRefusedError
from src.preprocessing import MultiMarketOHLC, create_ohlc_data


def _market(symbol, n_bars=200, seed=0):
    rng = np.random.default_rng(seed)
    closes = 100.0 * np.cumprod(1 + rng.normal(0.0002, 0.01, n_bars))
    dates = pd.date_range("2023-01-01", periods=n_bars, freq="D")
    df = pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes}, index=dates)
    return create_ohlc_data(df, symbol, "1d", log_space=False)


class _VariantStrategy(Strategy):
    """Test-only: position determined purely by the declared `variant`
    param, never by price data — gives EXACT control over ties and
    admissibility that a real strategy cannot reliably reproduce.
    `"tie_a"`/`"tie_b"` encode the IDENTICAL trading rule (so their objective
    and trade count match exactly, every bar); `"never_trades"` is always
    flat (Contradiction C1: legitimate, gated to -inf, never raised).
    """

    ALLOW_LONG = True
    ALLOW_SHORT = False
    SIGNALS_ARE_EVENTS = False

    def _validate_parameters(self) -> None:
        if "variant" not in self.parameters:
            raise ValueError("Missing required parameter: variant")

    def generate_signals(self, data):
        return self.generate_holding_signals(data).iloc[:, 0]

    def generate_holding_signals(self, data):
        ohlc = self._ensure_ohlc_data(data)
        n = len(ohlc.data)
        positions = np.zeros(n, dtype=int)
        if self.parameters["variant"] != "never_trades":
            for start in range(5, n, 8):
                positions[start : start + 4] = 1
        return pd.DataFrame({"position": positions}, index=ohlc.data.index)


def _panel_context(param_grid, n_assets=3, n_bars=200):
    markets = [_market(f"SYM{i}", n_bars=n_bars, seed=i) for i in range(n_assets)]
    universe = MultiMarketOHLC(markets)
    context = LayerExecutionContext(
        data=markets[0],
        strategy_class=_VariantStrategy,
        optimizer=None,
        universe=universe,
        portfolio_config=PortfolioValidationConfig(param_grid=param_grid),
        data_boundaries={
            "total_rows": n_bars,
            "insample_start": 0,
            "insample_end": n_bars,
            "oos_start": n_bars,
            "oos_end": n_bars,
        },
    )
    return context


class TestPanelLayer1TieRuleAndAdmission:
    """B2.5: with 2 admissible (tied) and 1 gated-to-`-inf` combo, argmax
    picks the lowest grid index among ties; a grid with zero admissible
    combos raises `PanelAdmissionRefusedError`."""

    def test_tie_picks_lowest_grid_index(self):
        context = _panel_context({"variant": ["tie_a", "tie_b", "never_trades"]})
        result = OptimizationLayer()._execute_layer(context, OptimizationLayerConfig())

        assert isinstance(result, PanelOptimizationLayerResult)
        assert result.best_params == {"variant": "tie_a"}
        assert result.n_admissible == 2
        assert result.n_gated_out == 1

    def test_selected_column_per_asset_trade_counts_sum_to_pooled_count(self):
        context = _panel_context({"variant": ["never_trades", "tie_a"]}, n_assets=3)
        result = OptimizationLayer()._execute_layer(context, OptimizationLayerConfig())

        assert result.best_params == {"variant": "tie_a"}
        assert result.best_per_asset_trade_counts.shape == (3,)
        assert int(result.best_per_asset_trade_counts.sum()) == result.best_trade_count
        assert (result.best_per_asset_trade_counts > 0).all()

    def test_all_gated_out_raises_admission_refused(self):
        context = _panel_context({"variant": ["never_trades"]})
        with pytest.raises(PanelAdmissionRefusedError):
            OptimizationLayer()._execute_layer(context, OptimizationLayerConfig())


class TestPanelLayer1RuntimeOracleCrossCheck:
    """B2.7/B2.8: the selected θ, re-evaluated through `PanelObjective`, must
    match the grid-selected total return and trade count."""

    def test_selected_theta_matches_panel_objective(self):
        context = _panel_context({"variant": ["tie_a", "never_trades"]})
        result = OptimizationLayer()._execute_layer(context, OptimizationLayerConfig())
        # No exception raised by the cross-check inside _execute_layer means
        # this already passed; assert the result is the one we expect too.
        assert result.best_params == {"variant": "tie_a"}
        assert np.isfinite(result.best_objective)

    def test_oracle_check_tolerates_summation_order_noise_but_not_real_divergence(self):
        """JD-01: the check is bounded by the GP2 parity tolerance, not exact `!=`."""
        context = _panel_context({"variant": ["tie_a", "never_trades"]})
        layer = OptimizationLayer()
        result = layer._execute_layer(context, OptimizationLayerConfig())
        pconfig = context.portfolio_config
        oracle = PanelObjective(
            strategy_class=context.strategy_class,
            markets=context.get_insample_universe().markets,
            backtester=Backtester(commission_type="percentage"),
            min_trades_for_metric=0,
            weights=pconfig.weights,
        ).evaluate(result.best_params)

        noisy = result.best_objective + 1e-14
        layer._cross_check_against_runtime_oracle(context, pconfig, result.best_params, noisy, oracle.total_n_trades)
        with pytest.raises(RuntimeError, match="objective"):
            layer._cross_check_against_runtime_oracle(
                context, pconfig, result.best_params, result.best_objective + 1e-6, oracle.total_n_trades
            )

    def test_oracle_check_refuses_a_non_finite_oracle_value(self, monkeypatch):
        """JD-01h: a NaN comparison is False under `>`, so it must be refused explicitly."""
        context = _panel_context({"variant": ["tie_a", "never_trades"]})
        layer = OptimizationLayer()
        result = layer._execute_layer(context, OptimizationLayerConfig())
        real_evaluate = PanelObjective.evaluate

        def nan_oracle(self, params):
            return dataclasses.replace(real_evaluate(self, params), portfolio_total_return=float("nan"))

        monkeypatch.setattr(PanelObjective, "evaluate", nan_oracle)
        trades = real_evaluate(
            PanelObjective(
                strategy_class=context.strategy_class,
                markets=context.get_insample_universe().markets,
                backtester=Backtester(commission_type="percentage"),
                min_trades_for_metric=0,
                weights=context.portfolio_config.weights,
            ),
            result.best_params,
        ).total_n_trades
        with pytest.raises(RuntimeError, match="non-finite"):
            layer._cross_check_against_runtime_oracle(
                context, context.portfolio_config, result.best_params, result.best_objective, trades
            )


class TestPanelGridMatchesOracleBitForBitAtRealisticSize:
    """JD-01: pins the layout invariant (Fortran-contiguous aggregate -> pairwise
    summation on both paths) on finite columns, not vacuously on -inf ones."""

    def test_cpu_grid_objective_is_bit_identical_to_panel_objective(self):
        markets = [_market(f"SYM{i}", n_bars=1500, seed=i) for i in range(5)]
        grid = PanelParameterGrid.from_param_grid(
            MovingAverageCrossStrategy,
            {"fast_window": [3, 5, 8, 10, 12, 15], "slow_window": [20, 30, 40, 50, 60, 80]},
        )
        evaluation = PanelGridEvaluator(
            strategy_class=MovingAverageCrossStrategy,
            markets=markets,
            backtester=Backtester(commission_type="percentage"),
        ).evaluate(grid)

        finite = np.flatnonzero(np.isfinite(evaluation.objective_values))
        assert len(grid.combos) == 36
        assert finite.size > 0
        for index in finite:
            oracle = PanelObjective(
                strategy_class=MovingAverageCrossStrategy,
                markets=markets,
                backtester=Backtester(commission_type="percentage"),
                min_trades_for_metric=0,
            ).evaluate(grid.combos[index])
            assert evaluation.objective_values[index] == oracle.portfolio_total_return


class TestPanelSelectionDiagnostics:
    """B2.9: `dsr`/`n_eff` share the SAME basis (per-bar, non-annualized,
    portfolio ALL_BARS) and carry that basis as an explicit unit label;
    `n_eff` reuses the T-1 assert from optimization.py:636."""

    def test_diagnostics_share_one_basis(self):
        context = _panel_context({"variant": ["tie_a", "tie_b", "never_trades"]})
        result = OptimizationLayer()._execute_layer(context, OptimizationLayerConfig())

        diagnostics = result.diagnostics
        assert "per-bar" in diagnostics.basis
        assert "ALL_BARS" in diagnostics.basis
        assert diagnostics.dsr is not None
        assert diagnostics.mbl_years is not None
        assert diagnostics.n_eff is not None
        # tie_a and tie_b are literally the same series -- perfectly
        # correlated, so N_eff (participation ratio) is exactly 1.0 (no
        # diversification between two identical columns).
        assert diagnostics.n_eff.n_eff == pytest.approx(1.0, abs=1e-6)
        assert diagnostics.dsr.n_trials == 2  # n_trials = n_admissible (design §3)

    def test_no_verdict_field(self):
        """B2.17: a completed PanelOptimizationLayerResult carries no
        PASS/FAIL field."""
        context = _panel_context({"variant": ["tie_a", "tie_b", "never_trades"]})
        result = OptimizationLayer()._execute_layer(context, OptimizationLayerConfig())
        field_names = {f for f in vars(result)}
        assert "recommendation" not in field_names
        assert "verdict" not in field_names


class TestPanelLayer1DSRSelectionCaveat:
    """B2.11: when the panel's configured objective is not
    `MetricType.SHARPE_RATIO`, the result discloses that `dsr` describes an
    argmax-Sharpe selection, not the actual configured selection. v1 accepts
    only TOTAL_RETURN, so this always fires."""

    def test_caveat_present_for_total_return_objective(self):
        context = _panel_context({"variant": ["tie_a", "tie_b", "never_trades"]})
        result = OptimizationLayer()._execute_layer(context, OptimizationLayerConfig())
        caveat = result.diagnostics.dsr_selection_caveat
        assert caveat is not None
        assert "argmax-Sharpe" in caveat
        assert "total_return" in caveat
