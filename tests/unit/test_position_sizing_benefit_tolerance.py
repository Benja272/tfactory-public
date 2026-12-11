"""Layer 5 / TesterCore: floating-point noise is not a sizing benefit.

A benefit counts as an improvement only when it exceeds SIZING_BENEFIT_RTOL times the larger of
|sized| and |unsized|; inside that band it is "no change". The same rule decides whether the mean
benefit is positive. Sharpe is the motivating case: sizing rescales the simple trades by a positive
constant, so sized and unsized Sharpe differ only by rounding and must never PASS.
"""

import warnings

import numpy as np
import pytest

from src.core.tester import TesterCore
from src.core.validation.base.config_classes import PositionSizingLayerConfig
from src.core.validation.layers.position_sizing_layer import SIZING_BENEFIT_RTOL, PositionSizingLayer
from src.preprocessing import MetricType

UNSIZED = 0.3
ABOVE = np.nextafter(UNSIZED, 1.0)  # one ulp above: benefit +5.6e-17
BELOW = np.nextafter(UNSIZED, 0.0)  # one ulp below: benefit -5.6e-17


def _row(sized: float, unsized: float) -> dict:
    return {
        "position_sizing_applied": True,
        "optimal_f": 0.05,
        "unsized_performance": unsized,
        "sized_performance": sized,
        "sizing_benefit": sized - unsized,
    }


# Three one-ulp "gains" and one one-ulp "loss": mean benefit > 0 and 75% "improved" by rounding alone.
NOISE_ROWS = [_row(ABOVE, UNSIZED), _row(ABOVE, UNSIZED), _row(BELOW, UNSIZED), _row(ABOVE, UNSIZED)]
EVOLUTION = [{"optimal_f": 0.05}]


def _layer_verdict(rows: list) -> tuple:
    summary = PositionSizingLayer._summarize_periods(rows, EVOLUTION)
    scale = max(abs(summary["sized_performance"]["mean"]), abs(summary["unsized_performance"]["mean"]))
    verdict, _ = PositionSizingLayer._recommend(summary["sizing_benefits"]["mean"], summary["improvement_rate"], scale)
    return summary, verdict


def _tester_verdict(rows: list) -> tuple:
    tester = object.__new__(TesterCore)
    summary = tester._position_sizing_summary(rows, EVOLUTION)
    verdict, _ = tester._position_sizing_recommendation(summary)
    return summary, verdict


def test_rtol_is_the_agreed_value():
    assert SIZING_BENEFIT_RTOL == 1e-9


@pytest.mark.parametrize("verdict_of", [_layer_verdict, _tester_verdict], ids=["layer", "tester"])
class TestBenefitTolerance:
    def test_rounding_noise_is_no_change_and_fails(self, verdict_of):
        summary, verdict = verdict_of(NOISE_ROWS)
        assert summary["sizing_benefits"]["mean"] > 0.0  # the raw mean is positive noise
        assert summary["periods_improved_by_sizing"] == 0
        assert summary["improvement_rate"] == 0.0
        assert verdict == "FAIL"

    def test_a_real_improvement_still_passes(self, verdict_of):
        rows = [_row(0.31, 0.30), _row(0.52, 0.50), _row(0.29, 0.30), _row(0.41, 0.40)]
        summary, verdict = verdict_of(rows)
        assert summary["periods_improved_by_sizing"] == 3
        assert summary["improvement_rate"] == 0.75
        assert verdict == "PASS"

    def test_benefit_just_above_the_band_counts(self, verdict_of):
        # 1e-8 relative is above the 1e-9 band: a tiny but real gain still counts.
        rows = [_row(1.0 + 1e-8, 1.0)] * 3
        summary, verdict = verdict_of(rows)
        assert summary["periods_improved_by_sizing"] == 3
        assert verdict == "PASS"


SMALL_TRADES = np.random.default_rng(6).normal(0.005, 0.02, 200)
CACHED_OPT = {
    "train_start": 0,
    "train_end": 1,
    "oos_start": 0,
    "oos_end": 60,
    "best_params": {},
    "best_metric_value": 0.0,
}


def _fixture_verdict(metric: MetricType) -> str:
    """Layer-5 verdict of the seeded small-trade fixture: 5 blocks of 40 trades, periods 2-5 sized."""
    cache = {i: list(SMALL_TRADES[40 * i : 40 * (i + 1)]) for i in range(5)}
    layer = PositionSizingLayer()
    config = PositionSizingLayerConfig(metric=metric)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for period in range(1, 5):
            np.random.seed(0)
            row, _ = layer._evaluate_period(None, period, CACHED_OPT, cache, cache, 40 * period, config)
            rows.append(row)
    _, verdict = _layer_verdict(rows)
    return verdict


@pytest.mark.parametrize(
    "metric, expected",
    [(MetricType.SHARPE_RATIO, "FAIL"), (MetricType.ROMAD, "FAIL"), (MetricType.ROMAD_CAR, "FAIL")],
)
def test_small_fixture_verdicts(metric, expected):
    assert _fixture_verdict(metric) == expected
