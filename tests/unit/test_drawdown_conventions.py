"""
Pins the three historical drawdown conventions (and the two RoMaD paths) on hand-checked inputs.

The owner keeps these functions separate because they compute different things. Each test
pins the documented reference point (starting equity vs first observed bar), the units
(log vs simple fraction) and the first-bar-loss handling, so a future change of convention
is a deliberate, visible test change. See docs/KNOWN_ISSUES.md.
"""

import numpy as np
import pytest

from src.core.metrics import (
    calculate_max_drawdown_from_returns,
    calculate_romad_from_returns,
    log_drawdown_path,
    max_drawdown,
)
from src.core.validation.layers.position_sizing_layer import _max_drawdown_and_tuw

TOL = 1e-12
FIRST_BAR_LOSS = np.array([-0.1, 0.05, 0.02])
LATER_LOSS = np.array([0.1, -0.05, 0.02])
SINGLE_LOSS = np.array([-0.2])


class TestLogDrawdownPath:
    def test_first_bar_loss_is_not_a_drawdown(self):
        np.testing.assert_allclose(log_drawdown_path(FIRST_BAR_LOSS), [0.0, 0.0, 0.0], rtol=0, atol=TOL)

    def test_later_loss_is_in_log_units(self):
        np.testing.assert_allclose(log_drawdown_path(LATER_LOSS), [0.0, 0.05, 0.03], rtol=0, atol=TOL)


class TestMaxDrawdownHistorical:
    def test_first_bar_loss_counts_from_starting_equity(self):
        assert max_drawdown(FIRST_BAR_LOSS, use_permutations=False) == pytest.approx(1 - np.exp(-0.1), abs=TOL)

    def test_returns_simple_fraction(self):
        assert max_drawdown(LATER_LOSS, use_permutations=False) == pytest.approx(1 - np.exp(-0.05), abs=TOL)

    def test_permutation_branch_short_circuits_length_one(self):
        assert max_drawdown(SINGLE_LOSS, use_permutations=True) == 0.0


class TestCalculateMaxDrawdownFromReturns:
    def test_log_historical_ignores_first_bar_loss(self):
        assert calculate_max_drawdown_from_returns(FIRST_BAR_LOSS, "log", use_permutations=False) == pytest.approx(
            0.0, abs=TOL
        )

    def test_log_historical_returns_log_units(self):
        assert calculate_max_drawdown_from_returns(LATER_LOSS, "log", use_permutations=False) == pytest.approx(
            0.05, abs=TOL
        )

    def test_simple_historical_ignores_first_bar_loss_and_returns_fraction(self):
        assert calculate_max_drawdown_from_returns(
            np.expm1(FIRST_BAR_LOSS), "simple", use_permutations=False
        ) == pytest.approx(0.0, abs=TOL)
        assert calculate_max_drawdown_from_returns(
            np.expm1(LATER_LOSS), "simple", use_permutations=False
        ) == pytest.approx(1 - np.exp(-0.05), abs=TOL)

    def test_permutation_branch_has_no_length_one_short_circuit(self):
        assert calculate_max_drawdown_from_returns(SINGLE_LOSS, "log", use_permutations=True) == pytest.approx(
            1 - np.exp(-0.2), abs=TOL
        )


class TestPositionSizingMaxDrawdownAndTuw:
    def test_first_bar_loss_is_not_a_drawdown(self):
        max_dd, tuw = _max_drawdown_and_tuw(FIRST_BAR_LOSS)
        assert max_dd == pytest.approx(0.0, abs=TOL)
        assert tuw == 0

    def test_returns_simple_fraction(self):
        max_dd, tuw = _max_drawdown_and_tuw(LATER_LOSS)
        assert max_dd == pytest.approx(1 - np.exp(-0.05), abs=TOL)
        assert tuw == 2


class TestRomadFromReturnsConventions:
    def test_log_historical_divides_log_return_by_log_drawdown(self):
        assert calculate_romad_from_returns(LATER_LOSS, "log", use_permutations=False) == pytest.approx(
            0.07 / 0.05, abs=TOL
        )

    def test_log_historical_first_bar_loss_gives_zero_drawdown_and_zero_romad(self):
        assert calculate_romad_from_returns(FIRST_BAR_LOSS, "log", use_permutations=False) == 0.0

    def test_permutation_divides_by_simple_fraction_drawdown(self):
        assert calculate_romad_from_returns(SINGLE_LOSS, "log", use_permutations=True) == pytest.approx(
            -0.2 / (1 - np.exp(-0.2)), abs=TOL
        )
