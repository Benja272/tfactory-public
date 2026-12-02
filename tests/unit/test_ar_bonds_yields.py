"""YTM from a dirty price per 100 original face: annual effective compounding, ACT/365F from settlement."""

import numpy as np
import pandas as pd
import pytest

from src.ar_bonds.errors import RemainingFlowError, YieldNotBracketedError
from src.ar_bonds.instruments import SeriesCode, bond_series
from src.ar_bonds.settlement import FlowTable, SettlementLag, SettlementRegime, flow_table
from src.ar_bonds.yields import remaining_flows, year_fractions, yield_to_maturity

T = pd.Timestamp
SETTLE = T("2023-01-10")


class TestYield:
    def test_hand_computed_two_year_par_bond(self):
        pays = pd.DatetimeIndex([SETTLE + pd.Timedelta(days=365), SETTLE + pd.Timedelta(days=730)])
        res = yield_to_maturity(100.0, SETTLE, pays, np.array([5.0, 105.0]))
        np.testing.assert_allclose(res.ytm, 0.05, atol=1e-12)
        pv = np.array([5.0 / 1.05, 105.0 / 1.05**2])
        macaulay = (pv[0] + 2 * pv[1]) / pv.sum()
        np.testing.assert_allclose(res.modified_duration, macaulay / 1.05, atol=1e-10)

    @pytest.mark.parametrize("y", [-0.2, 0.0, 0.07, 0.35, 2.5])
    def test_round_trip_on_the_series_30_schedule(self, y):
        sched = bond_series(SeriesCode.S30).schedule()
        keep = sched.nominal_dates > SETTLE
        pays, cfs = sched.nominal_dates[keep], sched.amounts[keep]
        price = float(np.sum(cfs * (1 + y) ** (-year_fractions(SETTLE, pays))))
        np.testing.assert_allclose(yield_to_maturity(price, SETTLE, pays, cfs).ytm, y, atol=1e-8)

    def test_year_fractions_are_act_365(self):
        np.testing.assert_allclose(year_fractions(T("2024-01-01"), pd.DatetimeIndex(["2025-01-01"])), [366 / 365])

    def test_unbracketed_price_raises(self):
        pays = pd.DatetimeIndex([SETTLE + pd.Timedelta(days=365)])
        with pytest.raises(YieldNotBracketedError):
            yield_to_maturity(500.0, SETTLE, pays, np.array([100.0]))

    def test_flow_on_or_before_settlement_raises(self):
        with pytest.raises(RemainingFlowError):
            yield_to_maturity(100.0, SETTLE, pd.DatetimeIndex([SETTLE]), np.array([100.0]))


class TestRemainingFlows:
    def setup_method(self):
        cal = pd.bdate_range("2021-09-23", "2025-10-31")
        lag1 = SettlementRegime((SettlementLag(T("2000-01-01"), 1),))
        self.table = flow_table(bond_series(SeriesCode.S30).schedule(), cal, lag1)

    def test_flow_leaves_the_price_on_its_ex_date(self):
        cum = remaining_flows(self.table, T("2024-07-05"), T("2024-07-08"))
        ex = remaining_flows(self.table, T("2024-07-08"), T("2024-07-09"))
        assert cum.pay_dates[0] == T("2024-07-09") and ex.pay_dates[0] == T("2025-01-09")
        assert ex.pay_dates[-1] == T("2030-07-09")

    def test_unknown_ex_dates_stay_attached(self):
        r = remaining_flows(self.table, T("2025-10-31"), T("2025-11-03"))
        assert r.pay_dates[0] == T("2026-01-09")

    def test_remaining_flow_paid_by_settlement_raises(self):
        with pytest.raises(RemainingFlowError):
            remaining_flows(self.table, T("2024-07-05"), T("2024-07-09"))

    def test_table_is_a_flow_table(self):
        assert isinstance(self.table, FlowTable)
