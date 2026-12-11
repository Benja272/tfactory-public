"""Ralph Vince HPR fed with the book's arithmetic inputs.

Vince (*The Mathematics of Money Management*, 1992): ``HPR_i = 1 + f * (-trade_i / biggest_loss)``
with the trade and the biggest loss in ARITHMETIC units (currency, equivalently simple per-unit
returns). The library stores trades as log returns, so every HPR helper takes log returns and a
largest LOG loss magnitude and converts both to simple returns before applying the linear formula:
``s_i = exp(r_i) - 1``, ``L = 1 - exp(-largest_log_loss)`` (= ``-min(s)``), ``HPR_i = 1 + f * s_i / L``.

Expected values below are hand-computed from the simple returns, never from the code under test.
"""

import numpy as np
import pytest

from src.core.metrics import (
    compute_ghpr,
    compute_hpr,
    compute_weighted_ghpr,
    simulate_equity_curve,
    time_weighted_return,
)
from src.core.position_sizing import compute_empirical_ghpr, compute_joint_hpr, simulate_aggregate_equity
from src.core.result_types.position_sizing_results import ScenarioCombination

# Simple trades +10%, -5%, +2% given as log returns; the biggest loss is the -5% trade.
BOOK_TRADES = np.log(np.array([1.10, 0.95, 1.02]))
BOOK_LARGEST_LOG_LOSS = -np.log(0.95)

# Vince's 1992 worked example: trades +9, +18, +7, +1, +10, -5, -3, -17, -7 (biggest loss 17).
# The HPR depends only on trade / biggest_loss, so the trades read as simple per-unit returns /100.
VINCE_1992_SIMPLE = np.array([9, 18, 7, 1, 10, -5, -3, -17, -7]) / 100.0
F_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)


class TestSingleSystemHpr:
    def test_hpr_is_the_simple_trade_over_the_simple_biggest_loss(self):
        # s = [0.10, -0.05, 0.02], L = 0.05, f = 0.5 -> HPR = 1 + 10*s = [2.0, 0.5, 1.2]
        hpr = compute_hpr(BOOK_TRADES, 0.5, BOOK_LARGEST_LOG_LOSS)
        np.testing.assert_allclose(hpr, [2.0, 0.5, 1.2], rtol=0, atol=1e-12)

    def test_twr_and_ghpr_compound_the_book_hprs(self):
        assert time_weighted_return(BOOK_TRADES, 0.5, BOOK_LARGEST_LOG_LOSS) == pytest.approx(1.2, abs=1e-12)
        assert compute_ghpr(BOOK_TRADES, 0.5, BOOK_LARGEST_LOG_LOSS) == pytest.approx(1.2 ** (1 / 3), abs=1e-12)

    def test_equity_curve_multiplies_capital_by_each_book_hpr(self):
        curve = simulate_equity_curve(BOOK_TRADES, 0.5, BOOK_LARGEST_LOG_LOSS, initial_capital=1000.0)
        np.testing.assert_allclose(curve, [1000.0, 2000.0, 1000.0, 1200.0], rtol=0, atol=1e-9)

    def test_f_equal_to_the_simple_biggest_loss_reproduces_the_unsized_simple_trades(self):
        # f / L = 1 -> HPR_i - 1 = s_i exactly: sizing at f = L is the unsized trade.
        trades = np.array([0.08, -0.05, 0.12, -0.03, 0.06, -0.07, 0.10])
        largest_log_loss = 0.07
        f = 1.0 - np.exp(-largest_log_loss)
        np.testing.assert_allclose(
            compute_hpr(trades, f, largest_log_loss) - 1.0, np.exp(trades) - 1.0, rtol=0, atol=1e-12
        )

    def test_vince_1992_example_optimal_f_is_0_24(self):
        log_trades = np.log1p(VINCE_1992_SIMPLE)
        largest_log_loss = float(-np.min(log_trades))
        twr = np.array([time_weighted_return(log_trades, f, largest_log_loss) for f in F_GRID])
        best = int(np.argmax(twr))
        assert F_GRID[best] == pytest.approx(0.24, abs=1e-12)
        expected_twr = float(np.prod(1.0 + 0.24 * VINCE_1992_SIMPLE / 0.17))
        assert twr[best] == pytest.approx(expected_twr, abs=1e-12)
        assert expected_twr == pytest.approx(1.0957, abs=1e-4)

    def test_two_to_one_coin_toss_optimal_f_is_one_quarter(self):
        # Win 2 units or lose 1 with equal odds: HPRs (1 + 2f, 1 - f), optimal f = 0.25, GHPR = sqrt(1.125).
        log_trades = np.log(np.array([1.2, 0.9] * 10))
        largest_log_loss = -np.log(0.9)
        ghpr = np.array([compute_ghpr(log_trades, f, largest_log_loss) for f in F_GRID])
        best = int(np.argmax(ghpr))
        assert F_GRID[best] == pytest.approx(0.25, abs=1e-12)
        assert ghpr[best] == pytest.approx(np.sqrt(1.125), abs=1e-12)


def _coin_toss_scenarios() -> list:
    return [
        ScenarioCombination(scenario_values=np.array([np.log(1.2)]), joint_probability=0.5, system_indices=[0]),
        ScenarioCombination(scenario_values=np.array([np.log(0.9)]), joint_probability=0.5, system_indices=[1]),
    ]


class TestScenarioHpr:
    def test_joint_hpr_sums_each_systems_simple_trade_over_its_simple_biggest_loss(self):
        # s = [0.10, -0.05], L = [0.10, 0.05], f = [0.2, 0.3] -> 1 + 0.2*1.0 + 0.3*(-1.0) = 0.9
        hpr = compute_joint_hpr(np.array([0.2, 0.3]), np.log(np.array([1.10, 0.95])), -np.log(np.array([0.90, 0.95])))
        assert hpr == pytest.approx(0.9, abs=1e-12)

    def test_empirical_and_weighted_ghpr_of_the_coin_toss_peak_at_one_quarter(self):
        scenarios = _coin_toss_scenarios()
        largest = np.array([-np.log(0.9)])
        empirical = np.array([compute_empirical_ghpr(scenarios, np.array([f]), largest) for f in F_GRID])
        weighted = np.array([compute_weighted_ghpr(scenarios, np.array([f]), largest) for f in F_GRID])
        np.testing.assert_allclose(empirical, weighted, rtol=0, atol=1e-12)
        best = int(np.argmax(empirical))
        assert F_GRID[best] == pytest.approx(0.25, abs=1e-12)
        assert empirical[best] == pytest.approx(np.sqrt(1.125), abs=1e-12)

    def test_aggregate_equity_compounds_the_book_scenario_hprs(self):
        curve = simulate_aggregate_equity(
            np.array([0.25]), _coin_toss_scenarios(), np.array([-np.log(0.9)]), initial_capital=1000.0
        )
        np.testing.assert_allclose(curve, [1000.0, 1500.0, 1125.0], rtol=0, atol=1e-9)
