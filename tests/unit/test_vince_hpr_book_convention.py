"""Ralph Vince HPR fed with the book's arithmetic inputs.

Vince (*The Mathematics of Money Management*, 1992): ``HPR_i = 1 + f * (-trade_i / biggest_loss)``
with the trade and the biggest loss in ARITHMETIC units (currency, equivalently simple per-unit
returns). The library stores trades as log returns, so every HPR helper takes log returns and a
largest LOG loss magnitude and converts both to simple returns before applying the linear formula:
``s_i = exp(r_i) - 1``, ``L = 1 - exp(-largest_log_loss)`` (= ``-min(s)``), ``HPR_i = 1 + f * s_i / L``.

Expected values below are hand-computed from the simple returns, never from the code under test.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.cluster import KMeans

from src.core.metrics import (
    compute_ghpr,
    compute_hpr,
    compute_lsm_metrics,
    compute_weighted_ghpr,
    max_drawdown,
    simulate_equity_curve,
    time_weighted_return,
)
from src.core.position_sizing import (
    GeneticConfig,
    _portfolio_ghpr_objective,
    compute_empirical_ghpr,
    compute_joint_hpr,
    create_empirical_distribution,
    find_optimal_f,
    generate_scenario_combinations,
    simulate_aggregate_equity,
    vince_drawdown_risk,
)
from src.core.result_types.position_sizing_results import ScenarioCombination
from src.scripts.strategy_validation_analysis import calculate_lsm_metrics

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


class TestFullFraction:
    def test_f_one_is_the_book_formula_not_the_unsized_trade(self):
        # f = 1: HPR = 1 + s / L with L = 0.05 -> s = [0.10, 0.02] gives [3.0, 1.4]
        hpr = compute_hpr(np.log(np.array([1.10, 1.02])), 1.0, BOOK_LARGEST_LOG_LOSS)
        np.testing.assert_allclose(hpr, [3.0, 1.4], rtol=0, atol=1e-12)

    def test_f_one_on_the_biggest_loss_is_ruin(self):
        # The biggest loss at f = 1 has HPR = 1 - L / L = 0: the book's ruin point.
        with pytest.raises(ValueError, match="HPR values must be positive"):
            compute_hpr(BOOK_TRADES, 1.0, BOOK_LARGEST_LOG_LOSS)


# Two clusters of simple returns: {+10%, +30%} and {-10%, -20%}, five trades each.
CLUSTER_SIMPLE = np.repeat(np.array([0.10, 0.30, -0.10, -0.20]), 5)


class TestArithmeticClusterCentres:
    def test_cluster_centre_is_the_mean_simple_return_of_its_trades(self):
        # Arithmetic means: (0.10 + 0.30) / 2 = 0.20 and (-0.10 - 0.20) / 2 = -0.15. The geometric
        # centre exp(mean log) - 1 would give 0.19583 and -0.15147 instead.
        dist = create_empirical_distribution(np.log1p(CLUSTER_SIMPLE), n_clusters=2, random_state=42)
        order = np.argsort(dist.centers)
        np.testing.assert_allclose(np.expm1(dist.centers[order]), [-0.15, 0.20], rtol=0, atol=1e-12)
        np.testing.assert_allclose(dist.probabilities[order], [0.5, 0.5], rtol=0, atol=1e-12)

    def test_cluster_labels_are_the_kmeans_partition_of_the_log_returns(self):
        log_trades = np.log1p(CLUSTER_SIMPLE)
        dist = create_empirical_distribution(log_trades, n_clusters=2, random_state=42)
        expected = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(log_trades.reshape(-1, 1))
        np.testing.assert_array_equal(dist.labels, expected)

    def test_scenario_ghpr_of_the_arithmetic_centres_peaks_at_one_sixth(self):
        # Scenarios +0.20 and -0.15 (p = 0.5), biggest simple loss 0.20:
        # GHPR = sqrt((1 + f)(1 - 0.75 f)), maximized at f = 1/6 with GHPR = sqrt(7/6 * 0.875).
        log_trades = np.log1p(CLUSTER_SIMPLE)
        scenarios = generate_scenario_combinations([create_empirical_distribution(log_trades, 2, 42)])
        largest = np.array([-np.log(0.80)])
        grid = np.linspace(0.01, 0.99, 981)
        ghpr = np.array([compute_empirical_ghpr(scenarios, np.array([f]), largest) for f in grid])
        assert grid[int(np.argmax(ghpr))] == pytest.approx(1.0 / 6.0, abs=1e-3)
        assert compute_empirical_ghpr(scenarios, np.array([1.0 / 6.0]), largest) == pytest.approx(
            np.sqrt(7.0 / 6.0 * 0.875), abs=1e-12
        )


# 2:1 coin toss over 40 trades; the rows pair every outcome of A with every outcome of B equally often.
COIN_A = np.log(np.array([1.2, 0.9] * 20))
COIN_B = np.log(np.array([1.2, 1.2, 0.9, 0.9] * 10))
# Two independent 2:1 coin tosses at equal f: maximize (1/4)[ln(1+4f) + 2 ln(1+f) + ln(1-2f)],
# i.e. 32 f^2 + 10 f - 4 = 0 -> f = (sqrt(612) - 10) / 64.
TWO_COIN_OPTIMAL_F = (np.sqrt(612.0) - 10.0) / 64.0
# At the optimal f the sized account's 95%-quantile drawdown is about 0.982 (one system) and 0.993
# (two systems): full optimal f is that risky. A 0.995 threshold leaves the optimum feasible.
FEASIBLE_THRESHOLD = 0.995


class TestDrawdownConstraint:
    def test_objective_penalizes_only_a_drawdown_above_the_threshold(self):
        matrix = COIN_A.reshape(-1, 1)
        scenarios = generate_scenario_combinations([create_empirical_distribution(COIN_A, 2, 42)])
        largest = np.array([-np.log(0.9)])
        args = (scenarios, largest, matrix, 0.95, 0.5, 42, False)
        f = np.array([0.25])
        assert _portfolio_ghpr_objective(f, *args, 0.0) == 1e6
        expected = -(compute_empirical_ghpr(scenarios, f, largest) - 1.0)
        assert _portfolio_ghpr_objective(f, *args, 1.0) == pytest.approx(expected, abs=1e-15)

    def test_scipy_finds_the_feasible_single_system_optimum(self):
        result = find_optimal_f(
            COIN_A.reshape(-1, 1),
            n_clusters=2,
            max_dd_threshold=FEASIBLE_THRESHOLD,
            use_car=False,
            optimization_method="scipy",
            random_state=42,
        )
        assert result.optimal_f_vector[0] == pytest.approx(0.25, abs=1e-3)
        assert result.constraint_satisfied
        assert result.constraint_value <= FEASIBLE_THRESHOLD

    def test_scipy_and_genetic_agree_on_the_feasible_two_system_optimum(self):
        matrix = np.column_stack([COIN_A, COIN_B])
        common = dict(n_clusters=2, max_dd_threshold=FEASIBLE_THRESHOLD, use_car=False, random_state=42)
        scipy_result = find_optimal_f(matrix, optimization_method="scipy", **common)
        genetic_result = find_optimal_f(
            matrix,
            optimization_method="genetic",
            genetic_config=GeneticConfig(
                num_generations=40, sol_per_pop=20, num_parents_mating=8, keep_parents=2, random_seed=0
            ),
            **common,
        )
        np.testing.assert_allclose(scipy_result.optimal_f_vector, [TWO_COIN_OPTIMAL_F] * 2, rtol=0, atol=2e-3)
        np.testing.assert_allclose(genetic_result.optimal_f_vector, scipy_result.optimal_f_vector, rtol=0, atol=0.03)
        assert scipy_result.constraint_satisfied and genetic_result.constraint_satisfied


REPORT_SIMPLE = np.array([0.10, -0.05, 0.02, 0.05, -0.03, 0.08, -0.01])


class TestUnsizedLsmReport:
    @pytest.mark.parametrize(
        "comprehensive_results",
        [None, SimpleNamespace(position_sizing_results=SimpleNamespace(final_optimal_f=1.0))],
        ids=["no_sizing_results", "layer_no_sizing_sentinel"],
    )
    def test_no_sizing_reports_the_unsized_simple_trades(self, comprehensive_results):
        # f = 1.0 is the book's ruin point, so "no sizing" is reported at f = L (= 0.05): f / L = 1
        # makes every HPR the simple trade itself.
        backtest_result = SimpleNamespace(num_trades=7, trade_returns=list(np.log1p(REPORT_SIMPLE)))
        np.random.seed(0)
        result = calculate_lsm_metrics(backtest_result, comprehensive_results)
        assert result.f_fraction == pytest.approx(0.05, abs=1e-12)
        assert result.hpr_mean == pytest.approx(1.0 + np.mean(REPORT_SIMPLE), abs=1e-12)
        assert result.twr == pytest.approx(np.prod(1.0 + REPORT_SIMPLE), abs=1e-12)

    def test_a_sized_layer_result_is_reported_at_its_optimal_f(self):
        backtest_result = SimpleNamespace(num_trades=7, trade_returns=list(np.log1p(REPORT_SIMPLE)))
        sized = SimpleNamespace(position_sizing_results=SimpleNamespace(final_optimal_f=0.025))
        np.random.seed(0)
        result = calculate_lsm_metrics(backtest_result, sized)
        assert result.f_fraction == 0.025
        assert result.twr == pytest.approx(np.prod(1.0 + 0.5 * REPORT_SIMPLE), abs=1e-12)


# Small 2:1 coin toss: +2% / -1%. Unconstrained optimum f = 0.25 (exposure f / L = 25x), where every
# losing trade is HPR 0.75 on the sized account: two losses in a row already draw it down 43.75%,
# while the f * r path barely moves (0.25 * 1% per loss).
SMALL_COIN_A = np.log(np.array([1.02, 0.99] * 20))
SMALL_COIN_B = np.log(np.array([1.02, 1.02, 0.99, 0.99] * 10))
SMALL_LARGEST_LOG_LOSS = -np.log(0.99)
HPR_PATH_THRESHOLD = 0.3


def _hpr_path_max_dd(log_returns_matrix: np.ndarray, f_vector: np.ndarray) -> float:
    """Max drawdown of the sized account, built independently from the book HPRs of each trade row."""
    simple = np.expm1(log_returns_matrix)
    largest_simple_loss = -np.min(simple, axis=0)
    account_hprs = 1.0 + (simple / largest_simple_loss) @ f_vector
    [result] = vince_drawdown_risk(
        [np.log(account_hprs)], quantile_level=0.95, is_log_returns=True, ruin_threshold=0.5, random_state=42
    )
    return result.max_dd


class TestHprPathDrawdownConstraint:
    def test_fixture_unconstrained_optimum_breaches_the_threshold_only_on_the_hpr_path(self):
        matrix = SMALL_COIN_A.reshape(-1, 1)
        [scaled] = vince_drawdown_risk([0.25 * SMALL_COIN_A], quantile_level=0.95, random_state=42)
        assert scaled.max_dd < 0.05
        assert _hpr_path_max_dd(matrix, np.array([0.25])) > HPR_PATH_THRESHOLD

    def test_scipy_returns_an_f_whose_sized_account_respects_the_threshold(self):
        matrix = SMALL_COIN_A.reshape(-1, 1)
        result = find_optimal_f(
            matrix,
            n_clusters=2,
            max_dd_threshold=HPR_PATH_THRESHOLD,
            use_car=False,
            optimization_method="scipy",
            random_state=42,
        )
        f = result.optimal_f_vector
        hpr_dd = _hpr_path_max_dd(matrix, f)
        assert result.constraint_value == pytest.approx(hpr_dd, abs=1e-12)
        assert result.constraint_satisfied
        assert hpr_dd <= HPR_PATH_THRESHOLD
        # The constraint binds: the answer sits below the unconstrained 0.25, close to the boundary.
        assert f[0] < 0.25
        assert hpr_dd > HPR_PATH_THRESHOLD - 0.05

    def test_scipy_and_genetic_agree_when_the_hpr_path_constraint_binds(self):
        matrix = np.column_stack([SMALL_COIN_A, SMALL_COIN_B])
        common = dict(n_clusters=2, max_dd_threshold=HPR_PATH_THRESHOLD, use_car=False, random_state=42)
        scipy_result = find_optimal_f(matrix, optimization_method="scipy", **common)
        genetic_result = find_optimal_f(
            matrix,
            optimization_method="genetic",
            genetic_config=GeneticConfig(
                num_generations=40, sol_per_pop=20, num_parents_mating=8, keep_parents=2, random_seed=0
            ),
            **common,
        )
        for result in (scipy_result, genetic_result):
            assert result.constraint_satisfied
            assert _hpr_path_max_dd(matrix, result.optimal_f_vector) <= HPR_PATH_THRESHOLD
            assert np.all(result.optimal_f_vector < TWO_COIN_OPTIMAL_F)
        np.testing.assert_allclose(
            genetic_result.optimal_f_vector.sum(), scipy_result.optimal_f_vector.sum(), rtol=0, atol=0.006
        )

    def test_lsm_metrics_drawdown_is_the_sized_account_drawdown(self):
        np.random.seed(0)
        result = compute_lsm_metrics(SMALL_COIN_A, f=0.25, largest_log_loss=SMALL_LARGEST_LOG_LOSS)
        np.random.seed(0)
        expected = max_drawdown(np.log(compute_hpr(SMALL_COIN_A, 0.25, SMALL_LARGEST_LOG_LOSS)))
        assert result.max_drawdown == pytest.approx(expected, abs=1e-12)
        assert result.max_drawdown > HPR_PATH_THRESHOLD
