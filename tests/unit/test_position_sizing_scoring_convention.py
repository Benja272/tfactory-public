"""Layer 5 / TesterCore: the sized and unsized OOS scores share ONE return convention.

Both sides are scored as SIMPLE returns (compounded simple total return over the simple-fraction
drawdown), so the only difference between them is the position sizing. Scoring the unsized side
from log returns put a log total return (``log(1 + S) < S``) against a compounded simple one and
biased the per-period sizing benefit toward "sizing improves".

Hand-checkable cases use trade sets whose permutation drawdown is deterministic: all winners
(every path has zero drawdown, so ROMAD reduces to the total return) and all losers (every path is
monotone, so the drawdown is ``1 - final equity`` and ROMAD is exactly -1).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.core.metrics import calculate_performance_metrics
from src.core.tester import PeriodSizing, TesterCore, WalkForwardConfig
from src.core.validation.base.config_classes import PositionSizingLayerConfig
from src.core.validation.layers.position_sizing_layer import PositionSizingLayer, _PeriodSizing
from src.preprocessing import MetricType

HORIZON_BARS = 60
MIXED_TRADES = np.array([0.08, -0.05, 0.12, -0.03, 0.06, -0.07, 0.10])
# Largest accumulated log loss is 0.10, i.e. a biggest SIMPLE loss of 1 - exp(-0.10); the Vince HPR
# scales each simple trade exp(r) - 1 by f / that loss.
ACCUMULATED = [0.04, -0.10, 0.03, 0.05]
LARGEST_SIMPLE_LOSS = 1.0 - np.exp(-0.10)


def _sized_total(trades: np.ndarray, f: float) -> float:
    """Compounded simple total of the book HPRs 1 + (f / L) * (exp(r) - 1)."""
    return float(np.prod(1.0 + (f / LARGEST_SIMPLE_LOSS) * (np.exp(trades) - 1.0)) - 1.0)


def _cached_opt() -> dict:
    return {
        "train_start": 0,
        "train_end": 100,
        "oos_start": 100,
        "oos_end": 100 + HORIZON_BARS,
        "best_params": {"p": 1},
        "best_metric_value": 0.5,
    }


def _evaluate_layer_period(
    monkeypatch: pytest.MonkeyPatch, oos_trades: np.ndarray, sizing: _PeriodSizing, metric: MetricType
) -> dict:
    monkeypatch.setattr(PositionSizingLayer, "_compute_period_optimal_f", MagicMock(return_value=sizing))
    config = PositionSizingLayerConfig(metric=metric)
    enhanced_period, _ = PositionSizingLayer()._evaluate_period(
        None,
        1,
        _cached_opt(),
        {0: list(ACCUMULATED)},
        {1: list(oos_trades)},
        len(ACCUMULATED),
        config,
    )
    return enhanced_period


def _tester_scores(oos_trades: np.ndarray, sizing: PeriodSizing) -> tuple:
    tester = object.__new__(TesterCore)
    tester.config = WalkForwardConfig(metric=MetricType.ROMAD)
    return tester._sized_oos_performance(1, SimpleNamespace(trade_returns=oos_trades), sizing, list(ACCUMULATED))


class TestLayerScoringConvention:
    def test_no_op_sizing_scores_both_sides_as_the_simple_romad(self, monkeypatch):
        np.random.seed(0)
        period = _evaluate_layer_period(
            monkeypatch, MIXED_TRADES, _PeriodSizing(optimal_f=1.0, success=False, error=None), MetricType.ROMAD
        )
        np.random.seed(0)
        expected = calculate_performance_metrics(
            np.exp(MIXED_TRADES) - 1.0,
            MetricType.ROMAD,
            "simple",
            horizon_bars=HORIZON_BARS,
            periods_per_year=365,
        )
        assert period["unsized_performance"] == expected
        assert period["sized_performance"] == period["unsized_performance"]
        assert period["sizing_benefit"] == 0.0

    def test_halving_exposure_on_a_winning_period_lowers_romad_by_the_hand_value(self, monkeypatch):
        trades = np.array([0.04, 0.06, 0.05])
        # f = 0.05 over a biggest simple loss of 0.0951626 -> exposure 0.525417 on each simple trade:
        # HPRs 1.021443, 1.032490, 1.026939, compounded total 0.083040.
        period = _evaluate_layer_period(
            monkeypatch, trades, _PeriodSizing(optimal_f=0.05, success=True, error=None), MetricType.ROMAD
        )
        assert period["unsized_performance"] == pytest.approx(np.exp(0.15) - 1.0, abs=1e-12)
        assert period["sized_performance"] == pytest.approx(_sized_total(trades, 0.05), abs=1e-12)
        assert period["sized_performance"] == pytest.approx(0.083040, abs=1e-6)
        assert period["sizing_benefit"] < 0.0

    def test_less_exposure_on_a_winning_period_is_not_scored_as_an_improvement(self, monkeypatch):
        trades = np.array([0.10, 0.10, 0.10])
        # Exposure 0.095 / 0.0951626 = 0.998292 on each simple trade: sized total 0.349201, just
        # below full exposure (e**0.3 - 1 = 0.349859). The log total (0.30) would rank them the
        # other way round; the simple totals rank less exposure below full exposure.
        period = _evaluate_layer_period(
            monkeypatch, trades, _PeriodSizing(optimal_f=0.095, success=True, error=None), MetricType.ROMAD
        )
        assert period["unsized_performance"] == pytest.approx(np.exp(0.30) - 1.0, abs=1e-12)
        assert period["sized_performance"] == pytest.approx(_sized_total(trades, 0.095), abs=1e-12)
        assert period["sized_performance"] == pytest.approx(0.349201, abs=1e-6)
        assert period["sizing_benefit"] < 0.0

    def test_all_losing_period_scores_minus_one_on_both_sides(self, monkeypatch):
        trades = np.array([-0.05, -0.05])
        period = _evaluate_layer_period(
            monkeypatch, trades, _PeriodSizing(optimal_f=0.05, success=True, error=None), MetricType.ROMAD
        )
        assert period["unsized_performance"] == pytest.approx(-1.0, abs=1e-12)
        assert period["sized_performance"] == pytest.approx(-1.0, abs=1e-12)
        assert period["sizing_benefit"] == pytest.approx(0.0, abs=1e-12)

    def test_total_return_metric_compares_compounded_simple_totals(self, monkeypatch):
        trades = np.array([0.10, 0.10, 0.10])
        period = _evaluate_layer_period(
            monkeypatch, trades, _PeriodSizing(optimal_f=0.095, success=True, error=None), MetricType.TOTAL_RETURN
        )
        assert period["unsized_performance"] == pytest.approx(np.exp(0.30) - 1.0, abs=1e-12)
        assert period["sizing_benefit"] == pytest.approx(_sized_total(trades, 0.095) + 1.0 - np.exp(0.30), abs=1e-12)

    def test_sharpe_benefit_is_zero_because_sizing_scales_the_simple_trades(self, monkeypatch):
        # compute_hpr scales the SIMPLE trade (Vince's arithmetic input), so the sized returns are
        # (f / L) * (exp(log_r) - 1): a positive rescaling that leaves the scale-invariant Sharpe
        # unchanged. The former log-linearization residual Sharpe(log_r) - Sharpe(simple) is gone.
        period = _evaluate_layer_period(
            monkeypatch, MIXED_TRADES, _PeriodSizing(optimal_f=0.05, success=True, error=None), MetricType.SHARPE_RATIO
        )
        simple = np.exp(MIXED_TRADES) - 1.0
        expected_unsized = np.mean(simple) / np.std(simple, ddof=1)
        assert period["unsized_performance"] == pytest.approx(expected_unsized, abs=1e-12)
        assert period["sized_performance"] == pytest.approx(expected_unsized, abs=1e-12)
        assert period["sizing_benefit"] == pytest.approx(0.0, abs=1e-12)


class TestTesterCoreScoringConvention:
    def test_no_op_sizing_scores_both_sides_as_the_simple_romad(self):
        np.random.seed(0)
        unsized, sized = _tester_scores(MIXED_TRADES, PeriodSizing(optimal_f=1.0, success=False, error=None))
        np.random.seed(0)
        expected = calculate_performance_metrics(np.exp(MIXED_TRADES) - 1.0, MetricType.ROMAD, "simple")
        assert unsized == expected
        assert sized == unsized

    def test_halving_exposure_on_a_winning_period_lowers_romad_by_the_hand_value(self):
        trades = np.array([0.04, 0.06, 0.05])
        unsized, sized = _tester_scores(trades, PeriodSizing(optimal_f=0.05, success=True, error=None))
        assert unsized == pytest.approx(np.exp(0.15) - 1.0, abs=1e-12)
        assert sized == pytest.approx(_sized_total(trades, 0.05), abs=1e-12)
        assert sized == pytest.approx(0.083040, abs=1e-6)

    def test_less_exposure_on_a_winning_period_is_not_scored_as_an_improvement(self):
        unsized, sized = _tester_scores(
            np.array([0.10, 0.10, 0.10]), PeriodSizing(optimal_f=0.095, success=True, error=None)
        )
        assert sized < unsized

    def test_all_losing_period_scores_minus_one_on_both_sides(self):
        unsized, sized = _tester_scores(
            np.array([-0.05, -0.05]), PeriodSizing(optimal_f=0.05, success=True, error=None)
        )
        assert unsized == pytest.approx(-1.0, abs=1e-12)
        assert sized == pytest.approx(-1.0, abs=1e-12)


class TestSizingBenefitDirection:
    """The sizing benefit is positive when sizing IMPROVES the metric, whichever direction improves it."""

    @pytest.mark.parametrize(
        "metric, higher",
        [
            (MetricType.ROMAD, True),
            (MetricType.ROMAD_CAR, True),
            (MetricType.SHARPE_RATIO, True),
            (MetricType.TOTAL_RETURN, True),
            (MetricType.MAX_DRAWDOWN, False),
        ],
    )
    def test_metric_direction(self, metric, higher):
        assert metric.higher_is_better is higher

    # Exposure = f / 0.10 (largest accumulated log loss): f=0.05 halves it, f=0.20 doubles it.
    def test_layer_sizing_that_reduces_drawdown_is_a_benefit(self, monkeypatch):
        period = _evaluate_layer_period(
            monkeypatch, MIXED_TRADES, _PeriodSizing(optimal_f=0.05, success=True, error=None), MetricType.MAX_DRAWDOWN
        )
        assert period["sized_performance"] < period["unsized_performance"]
        assert period["sizing_benefit"] == pytest.approx(period["unsized_performance"] - period["sized_performance"])
        assert period["sizing_benefit"] > 0.0

    def test_layer_sizing_that_increases_drawdown_is_not_a_benefit(self, monkeypatch):
        period = _evaluate_layer_period(
            monkeypatch, MIXED_TRADES, _PeriodSizing(optimal_f=0.20, success=True, error=None), MetricType.MAX_DRAWDOWN
        )
        assert period["sized_performance"] > period["unsized_performance"]
        assert period["sizing_benefit"] < 0.0

    def test_layer_higher_is_better_benefit_is_still_sized_minus_unsized(self, monkeypatch):
        period = _evaluate_layer_period(
            monkeypatch, MIXED_TRADES, _PeriodSizing(optimal_f=0.20, success=True, error=None), MetricType.TOTAL_RETURN
        )
        assert period["sizing_benefit"] == pytest.approx(period["sized_performance"] - period["unsized_performance"])

    @pytest.mark.parametrize("optimal_f, positive", [(0.05, True), (0.20, False)])
    def test_tester_max_drawdown_benefit_sign(self, monkeypatch, optimal_f, positive):
        tester = object.__new__(TesterCore)
        tester.config = WalkForwardConfig(metric=MetricType.MAX_DRAWDOWN)
        tester._optimization_cache = {1: _cached_opt()}
        tester._trade_returns_cache = {0: list(ACCUMULATED), 1: list(MIXED_TRADES)}
        tester._accumulated_returns = list(ACCUMULATED)
        sizing = PeriodSizing(optimal_f=optimal_f, success=True, error=None)
        monkeypatch.setattr(tester, "_size_period", MagicMock(return_value=sizing))
        monkeypatch.setattr(
            tester, "_cached_oos_backtest", MagicMock(return_value=SimpleNamespace(trade_returns=MIXED_TRADES))
        )
        results, evolution = [], []
        tester._run_sizing_period(1, MagicMock(), results, evolution)
        row = results[0]
        assert (row["sized_performance"] < row["unsized_performance"]) is positive
        assert row["sizing_benefit"] == pytest.approx(row["unsized_performance"] - row["sized_performance"])
        assert (row["sizing_benefit"] > 0.0) is positive
