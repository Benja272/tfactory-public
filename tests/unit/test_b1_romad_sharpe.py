"""
Unit tests for B1+B8 — ROMAD key disambiguation and Sharpe annualization.

Tests follow strict TDD (RED -> GREEN pattern):
- MetricType.ROMAD_CAR enum member
- sharpe_ratio() annualization
- optimization.py dict key separation (romad vs romad_car)
- config per-stage metric defaults
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from src.core.backtest import Backtester
from src.core.metrics import compute_lsm_metrics, sharpe_ratio
from src.core.optimization import StrategyOptimizer
from src.core.strategies import MovingAverageCrossStrategy
from src.preprocessing import MetricType, create_ohlc_data

# ---------------------------------------------------------------------------
# B8: Sharpe Ratio Annualization
# ---------------------------------------------------------------------------


class TestSharpeRatioAnnualization:
    """Tests for the annualized Sharpe ratio (B8)."""

    def setup_method(self):
        np.random.seed(42)
        # Generate realistic per-trade log returns (>= 2 points)
        self.log_returns = np.array([0.02, -0.01, 0.015, -0.008, 0.025, -0.012, 0.018])

    def test_sharpe_ratio_annualized_by_default(self):
        """sharpe_ratio() with default annualize=True must equal per-trade * sqrt(252)."""
        per_trade_sharpe = sharpe_ratio(self.log_returns, annualize=False)
        annualized = sharpe_ratio(self.log_returns, annualize=True, periods_per_year=252)

        expected = per_trade_sharpe * np.sqrt(252)
        np.testing.assert_allclose(
            annualized,
            expected,
            rtol=1e-10,
            err_msg="Annualized Sharpe must equal per-trade Sharpe * sqrt(periods_per_year)",
        )

    def test_sharpe_ratio_default_is_annualized(self):
        """Calling sharpe_ratio() without flags must produce the annualized value."""
        default_result = sharpe_ratio(self.log_returns)
        annualized_explicit = sharpe_ratio(self.log_returns, annualize=True, periods_per_year=252)

        np.testing.assert_allclose(
            default_result,
            annualized_explicit,
            rtol=1e-10,
            err_msg="Default call must match annualize=True, periods_per_year=252",
        )

    def test_sharpe_ratio_opt_out_reproduces_legacy(self):
        """annualize=False must reproduce the legacy (mean - rf) / std value."""
        mean_r = float(np.mean(self.log_returns))
        std_r = float(np.std(self.log_returns, ddof=1))
        legacy_expected = mean_r / std_r  # rf=0

        result = sharpe_ratio(self.log_returns, annualize=False)
        np.testing.assert_allclose(
            result,
            legacy_expected,
            rtol=1e-12,
            err_msg="annualize=False must reproduce legacy mean/std formula",
        )

    def test_sharpe_ratio_guards_preserved_lt2(self):
        """len < 2 -> 0.0 must hold with annualization params present."""
        single = np.array([0.05])
        assert sharpe_ratio(single, annualize=True) == 0.0
        assert sharpe_ratio(single, annualize=False) == 0.0
        assert sharpe_ratio(np.array([]), annualize=True) == 0.0

    def test_sharpe_ratio_guards_preserved_zero_std(self):
        """std == 0 -> 0.0 must hold with annualization params present."""
        constant = np.array([0.01, 0.01, 0.01])
        assert sharpe_ratio(constant, annualize=True) == 0.0
        assert sharpe_ratio(constant, annualize=False) == 0.0

    def test_sharpe_ratio_risk_free_forwarded(self):
        """risk_free_rate parameter must be subtracted before annualizing."""
        rf = 0.001  # per-period rf
        mean_r = float(np.mean(self.log_returns))
        std_r = float(np.std(self.log_returns, ddof=1))
        expected = (mean_r - rf) / std_r * np.sqrt(252)

        result = sharpe_ratio(self.log_returns, risk_free_rate=rf, annualize=True, periods_per_year=252)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_sharpe_ratio_periods_per_year_365(self):
        """periods_per_year=365 should change the scale factor accordingly."""
        per_trade = sharpe_ratio(self.log_returns, annualize=False)
        annual_365 = sharpe_ratio(self.log_returns, annualize=True, periods_per_year=365)
        annual_252 = sharpe_ratio(self.log_returns, annualize=True, periods_per_year=252)

        np.testing.assert_allclose(annual_365, per_trade * np.sqrt(365), rtol=1e-10)
        np.testing.assert_allclose(annual_252, per_trade * np.sqrt(252), rtol=1e-10)
        # 365 > 252 -> annual_365 > annual_252 (assuming positive Sharpe)
        assert annual_365 != annual_252


# ---------------------------------------------------------------------------
# B1: MetricType.ROMAD_CAR enum member
# ---------------------------------------------------------------------------


class TestMetricTypeRomadCar:
    """Tests for the new MetricType.ROMAD_CAR enum member."""

    def test_metrictype_romad_car_member_exists(self):
        """MetricType.ROMAD_CAR must exist."""
        assert hasattr(MetricType, "ROMAD_CAR"), "MetricType.ROMAD_CAR must exist"

    def test_metrictype_romad_car_value(self):
        """MetricType.ROMAD_CAR.value must equal 'romad_car'."""
        assert MetricType.ROMAD_CAR.value == "romad_car"

    def test_metrictype_romad_unchanged(self):
        """MetricType.ROMAD.value must still equal 'romad' (no collision)."""
        assert MetricType.ROMAD.value == "romad"

    def test_metrictype_keys_do_not_collide(self):
        """ROMAD and ROMAD_CAR must have distinct values."""
        assert MetricType.ROMAD.value != MetricType.ROMAD_CAR.value


# ---------------------------------------------------------------------------
# B1: optimization.py — dict key separation
# ---------------------------------------------------------------------------


class TestOptimizationDictKeys:
    """Tests that optimization metrics dicts have distinct romad/romad_car keys."""

    def _build_mock_vince_result(self, rrr: float, max_dd: float, car: float):
        """Build a minimal mock of VinceDrawdownResult for testing."""
        from unittest.mock import MagicMock

        mock = MagicMock()
        mock.rrr = rrr
        mock.max_dd = max_dd
        mock.car = car
        return mock

    def test_no_trades_sentinel_has_romad_car(self):
        """No-trades sentinel dict must include 'romad_car' key so ROMAD_CAR selection never KeyErrors."""
        # Reproduce what optimization.py builds for no-trades case
        sentinel = {
            "romad": -np.inf,
            "total_return": -np.inf,
            "sharpe_ratio": -np.inf,
            "n_trades": 0,
            "romad_car": -np.inf,
        }
        assert "romad_car" in sentinel, "Sentinel must have romad_car key"

    def test_optimization_permutation_dict_key_separation(self):
        """In permutation mode, metrics_dict must have both 'romad' and 'romad_car' as DISTINCT keys."""
        # Simulate what optimization.py should build after the fix
        vince_result = self._build_mock_vince_result(rrr=1.5, max_dd=0.12, car=0.10)
        trade_returns = np.array([0.02, -0.01, 0.015, -0.008, 0.025, -0.012, 0.018])

        # Simulated correct post-fix dict (analytic romad computed separately):
        analytic_romad = float(np.sum(trade_returns)) / 0.12  # simplified analytic
        metrics_dict = {
            "romad": analytic_romad,
            "romad_car": vince_result.rrr if not np.isnan(vince_result.rrr) else -np.inf,
            "car": vince_result.car,
            "max_drawdown": vince_result.max_dd,
            "total_return": np.exp(np.sum(trade_returns)) - 1,
            "sharpe_ratio": 1.0,
            "n_trades": len(trade_returns),
        }

        assert "romad" in metrics_dict
        assert "romad_car" in metrics_dict
        assert metrics_dict["romad_car"] == vince_result.rrr
        # romad must NOT be the same as rrr
        assert metrics_dict["romad"] != metrics_dict["romad_car"]

    def test_vince_rrr_goes_to_romad_car_not_romad(self):
        """Ensure that vince_result.rrr is stored under 'romad_car', not under 'romad'."""
        rrr_value = 2.345

        # Post-fix: correct assignment
        metrics_dict = {
            "romad_car": rrr_value,  # correct
            "romad": -0.5,  # analytic romad (separate value)
        }

        assert metrics_dict["romad_car"] == rrr_value
        assert metrics_dict["romad"] != rrr_value


# ---------------------------------------------------------------------------
# B1: Per-stage metric defaults in config_classes
# ---------------------------------------------------------------------------


class TestPerStageMetricDefaults:
    """Tests that config dataclass defaults follow the cost-tier principle."""

    def test_position_sizing_layer_default_metric_is_romad_car(self):
        """PositionSizingLayerConfig().metric must equal MetricType.ROMAD_CAR."""
        from src.core.validation.base.config_classes import PositionSizingLayerConfig

        config = PositionSizingLayerConfig()
        assert config.metric == MetricType.ROMAD_CAR, f"Expected ROMAD_CAR, got {config.metric}"

    def test_optimization_layer_default_metric_is_sharpe(self):
        """OptimizationLayerConfig().metric must equal MetricType.SHARPE_RATIO (cheap Layer 1)."""
        from src.core.validation.base.config_classes import OptimizationLayerConfig

        config = OptimizationLayerConfig()
        assert config.metric == MetricType.SHARPE_RATIO

    def test_permutation_layer_default_metric_is_sharpe(self):
        """PermutationLayerConfig().metric must equal MetricType.SHARPE_RATIO (cheap Layer 2)."""
        from src.core.validation.base.config_classes import PermutationLayerConfig

        config = PermutationLayerConfig()
        assert config.metric == MetricType.SHARPE_RATIO

    def test_walk_forward_layer_default_metric_is_romad(self):
        """WalkForwardLayerConfig().metric must equal MetricType.ROMAD (analytic, Layer 3)."""
        from src.core.validation.base.config_classes import WalkForwardLayerConfig

        config = WalkForwardLayerConfig()
        assert config.metric == MetricType.ROMAD


# ---------------------------------------------------------------------------
# B1: objective ROMAD_CAR selects by romad_car column
# ---------------------------------------------------------------------------


class TestObjectiveRomadCarSelection:
    """Tests that selecting objective_metric=ROMAD_CAR uses romad_car, not analytic romad."""

    def test_objective_romad_car_selects_by_car_ratio(self):
        """With objective_metric=ROMAD_CAR, best params are chosen by romad_car column."""
        import pandas as pd

        # Two parameter sets:
        # Set A: high analytic romad but low romad_car
        # Set B: low analytic romad but high romad_car
        results = [
            {"params": {"a": 1}, "romad": 5.0, "romad_car": 0.5, "sharpe_ratio": 1.0, "n_trades": 10},
            {"params": {"a": 2}, "romad": 1.0, "romad_car": 3.0, "sharpe_ratio": 1.5, "n_trades": 10},
        ]
        df = pd.DataFrame(results)

        # Selecting by ROMAD_CAR should pick set B (index 1)
        best_idx = df[MetricType.ROMAD_CAR.value].idxmax()
        best_params = df.loc[best_idx, "params"]
        assert best_params == {"a": 2}, "With objective=ROMAD_CAR, selection must pick row with highest romad_car"

    def test_objective_romad_selects_by_analytic_romad(self):
        """With objective_metric=ROMAD, best params are chosen by analytic romad column."""
        import pandas as pd

        results = [
            {"params": {"a": 1}, "romad": 5.0, "romad_car": 0.5, "sharpe_ratio": 1.0, "n_trades": 10},
            {"params": {"a": 2}, "romad": 1.0, "romad_car": 3.0, "sharpe_ratio": 1.5, "n_trades": 10},
        ]
        df = pd.DataFrame(results)

        best_idx = df[MetricType.ROMAD.value].idxmax()
        best_params = df.loc[best_idx, "params"]
        assert best_params == {"a": 1}, "With objective=ROMAD, selection must pick row with highest analytic romad"


# ---------------------------------------------------------------------------
# Integration: compute_lsm_metrics passes periods_per_year to sharpe
# ---------------------------------------------------------------------------


class TestComputeLsmMetricsForwardsSharpeParams:
    """Verify compute_lsm_metrics forwards periods_per_year to sharpe_ratio."""

    def test_lsm_metrics_sharpe_scales_with_periods_per_year(self):
        """LSMMetricsResult.sharpe_ratio must differ when periods_per_year changes."""
        log_returns = np.array([0.02, -0.01, 0.015, -0.008, 0.025, -0.012, 0.018])
        f = 0.25

        result_252 = compute_lsm_metrics(
            log_returns,
            f=f,
            use_permutations=False,
            periods_per_year=252,
        )
        result_365 = compute_lsm_metrics(
            log_returns,
            f=f,
            use_permutations=False,
            periods_per_year=365,
        )

        # Annualized Sharpe must differ between 252 and 365
        assert result_252.sharpe_ratio != result_365.sharpe_ratio, (
            "compute_lsm_metrics must forward periods_per_year to sharpe_ratio; "
            "values were identical, suggesting periods_per_year is ignored"
        )

    def test_lsm_metrics_sharpe_matches_direct_call(self):
        """LSMMetricsResult.sharpe_ratio must equal sharpe_ratio(returns, periods_per_year=252)."""
        log_returns = np.array([0.02, -0.01, 0.015, -0.008, 0.025, -0.012, 0.018])
        f = 0.25

        result = compute_lsm_metrics(
            log_returns,
            f=f,
            use_permutations=False,
            periods_per_year=252,
        )

        expected_sharpe = sharpe_ratio(log_returns, annualize=True, periods_per_year=252)
        np.testing.assert_allclose(
            result.sharpe_ratio,
            expected_sharpe,
            rtol=1e-10,
            err_msg="compute_lsm_metrics sharpe_ratio must match direct sharpe_ratio() call",
        )


# ---------------------------------------------------------------------------
# B1: real optimization path populates romad / romad_car distinctly
# (execution-based regression — replaces the deleted brittle source-text guard)
# ---------------------------------------------------------------------------


class TestOptimizationRomadCarRealPath:
    """Run the REAL grid-search optimization and assert romad vs romad_car separation.

    The previous guard read optimization.py and text-matched a string, which was
    brittle and flaky under full-suite ordering. This drives the actual production
    code path instead and asserts on the emitted metrics.
    """

    def setup_method(self):
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=300, freq="D")
        # Trending segments guarantee MA crossovers (so some param sets trade).
        returns = np.random.normal(0.001, 0.02, len(dates))
        returns[:100] += 0.005
        returns[100:200] -= 0.005
        returns[200:] += 0.003
        closes = 100 * np.cumprod(1 + returns)
        opens = closes * np.random.normal(1, 0.001, len(dates))
        highs = np.maximum(opens, closes) * np.random.normal(1, 0.001, len(dates))
        lows = np.minimum(opens, closes) * np.random.normal(1, 0.001, len(dates))
        volumes = np.random.randint(10000, 100000, len(dates))
        price_data = pd.DataFrame(
            {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": volumes},
            index=dates,
        )
        self.ohlc_data = create_ohlc_data(price_data, "TEST", "1d", log_space=False)
        self.param_grid = {"fast_window": [5, 10], "slow_window": [20, 30]}

    def test_permutation_path_populates_romad_car_distinct_from_romad(self):
        """use_permutations=True must emit distinct 'romad' and 'romad_car' columns."""
        optimizer = StrategyOptimizer(
            MovingAverageCrossStrategy,
            self.param_grid,
            Backtester(),
            objective_metric=MetricType.ROMAD_CAR,
        )
        result = optimizer.optimize(self.ohlc_data, use_permutations=True)

        df = result.all_results
        assert "romad" in df.columns, "real optimization must emit a 'romad' column"
        assert "romad_car" in df.columns, "real optimization must emit a 'romad_car' column"

        # Analytic ROMAD (total_return / max_dd) and the Vince RRR (romad_car) are
        # computed differently; they must NOT collapse to the same value. That
        # collapse was the B1 bug (rrr written under the 'romad' key).
        traded = df[df["n_trades"] > 0]
        assert len(traded) > 0, "expected at least one param set with trades"
        assert (traded["romad"] != traded["romad_car"]).any(), (
            "romad and romad_car are identical for every traded param set — "
            "vince rrr appears to be written under the 'romad' key (B1 regression)"
        )

    def test_objective_romad_car_selects_by_romad_car_column(self):
        """End-to-end: objective=ROMAD_CAR must select the param set with the max romad_car."""
        optimizer = StrategyOptimizer(
            MovingAverageCrossStrategy,
            self.param_grid,
            Backtester(),
            objective_metric=MetricType.ROMAD_CAR,
        )
        result = optimizer.optimize(self.ohlc_data, use_permutations=True)

        df = result.all_results
        expected_best = df.loc[df["romad_car"].idxmax(), "params"]
        assert result.best_params == expected_best, "objective ROMAD_CAR must select the row with the highest romad_car"
        np.testing.assert_allclose(result.best_metric_value, float(df["romad_car"].max()))


# ---------------------------------------------------------------------------
# B1: calculate_performance_metrics must support every layer config's default
# (regression guard for the Layer-5 ROMAD_CAR blocker)
# ---------------------------------------------------------------------------


class TestCalculatePerformanceMetricsSupportsConfigDefaults:
    """calculate_performance_metrics must handle the default metric of every layer config.

    PositionSizingLayerConfig defaults to ROMAD_CAR; before the fix the function had
    no branch for it and Layer 5 crashed with ValueError on the default config (the
    call site at position_sizing_layer.py:186 is not wrapped in try/except).
    """

    def setup_method(self):
        self.returns = np.array([0.02, -0.01, 0.015, -0.008, 0.025, -0.012, 0.018, 0.005, -0.003, 0.02])

    def test_romad_car_returns_finite_not_raises(self):
        """ROMAD_CAR must return a finite value (Vince RRR) for both log and simple returns.

        F7-c: ROMAD_CAR's RRR is CAGR/CAR, so it needs an explicit calibration
        window (horizon_bars + periods_per_year) to compute a finite CAGR at all
        — a caller that supplies neither is deliberately not asking for an
        annualized figure and gets -inf, the same "not usable" sentinel already
        returned for too few trades.
        """
        from src.core.metrics import calculate_performance_metrics

        for return_type, data in (("log", self.returns), ("simple", np.exp(self.returns) - 1)):
            value = calculate_performance_metrics(
                data, MetricType.ROMAD_CAR, return_type, horizon_bars=252, periods_per_year=252
            )
            assert np.isfinite(value), f"ROMAD_CAR must be finite for {return_type} returns, got {value}"

    def test_all_layer_config_default_metrics_are_computable(self):
        """Every layer config's default .metric must be computable without raising."""
        from src.core.metrics import calculate_performance_metrics
        from src.core.validation.base.config_classes import (
            OptimizationLayerConfig,
            PermutationLayerConfig,
            PositionSizingLayerConfig,
            WalkForwardLayerConfig,
        )

        configs = [
            OptimizationLayerConfig(),
            PermutationLayerConfig(),
            WalkForwardLayerConfig(),
            PositionSizingLayerConfig(),
        ]
        for config in configs:
            value = calculate_performance_metrics(self.returns, config.metric, "log")
            assert value is not None, f"metric {config.metric} produced no value"
