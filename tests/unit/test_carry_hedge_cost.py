"""Side-dependent hedge cost: a pure function of (side, paying or receiving)."""

import numpy as np
import pytest

from src.carry.errors import SeriesFormatError
from src.carry.hedge_cost import HedgeCostModel, SideRates, hedge_cost

DAY = 1 / 365 / 1e4
EXNESS = HedgeCostModel(
    paying=SideRates(long=44 * DAY, short=143 * DAY), receiving=SideRates(0.0, 0.0), forfeits_receiving_carry=True
)
FUTURES = HedgeCostModel(
    paying=SideRates(20 * DAY, 20 * DAY), receiving=SideRates(20 * DAY, 20 * DAY), forfeits_receiving_carry=False
)


def _cost(model, side, carry):
    return hedge_cost(model, np.array([side]), np.array([carry]))[0]


class TestExness:
    def test_paying_long_and_short(self):
        assert _cost(EXNESS, 1, -1e-5) == pytest.approx(44 * DAY, abs=1e-18)
        assert _cost(EXNESS, -1, -1e-5) == pytest.approx(143 * DAY, abs=1e-18)

    @pytest.mark.parametrize("side", [1, -1])
    def test_receiving_forfeits_the_carry(self, side):
        assert _cost(EXNESS, side, 2e-5) == pytest.approx(2e-5, abs=1e-18)

    def test_zero_carry_takes_the_paying_branch(self):
        assert _cost(EXNESS, 1, 0.0) == pytest.approx(44 * DAY, abs=1e-18)
        assert _cost(EXNESS, -1, 0.0) == pytest.approx(143 * DAY, abs=1e-18)

    def test_flat_side_costs_nothing_even_with_non_finite_carry(self):
        assert _cost(EXNESS, 0, np.nan) == 0.0


class TestFutures:
    @pytest.mark.parametrize("carry", [-3e-5, 0.0, 4e-5])
    @pytest.mark.parametrize("side", [1, -1])
    def test_flat_cost_everywhere(self, side, carry):
        assert _cost(FUTURES, side, carry) == pytest.approx(20 * DAY, abs=1e-18)


class TestPurity:
    def test_permuting_days_permutes_costs(self):
        rng = np.random.default_rng(5)
        side = rng.choice([-1, 0, 1], size=50)
        carry = rng.normal(0, 3e-5, size=50)
        perm = rng.permutation(50)
        np.testing.assert_array_equal(
            hedge_cost(EXNESS, side, carry)[perm], hedge_cost(EXNESS, side[perm], carry[perm])
        )

    def test_negative_rates_raise(self):
        with pytest.raises(SeriesFormatError):
            SideRates(long=-1e-6, short=0.0)

    def test_held_side_with_non_finite_carry_raises(self):
        with pytest.raises(SeriesFormatError):
            hedge_cost(EXNESS, np.array([1]), np.array([np.nan]))

    def test_side_outside_domain_raises(self):
        with pytest.raises(SeriesFormatError):
            hedge_cost(EXNESS, np.array([2]), np.array([0.0]))
