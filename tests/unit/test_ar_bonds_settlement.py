"""Settlement regime as data and ex-dates of payments on a market calendar."""

import numpy as np
import pandas as pd
import pytest

from src.ar_bonds.errors import CalendarError, ExDateCollisionError, SettlementRegimeError
from src.ar_bonds.instruments import CashFlowSchedule, SeriesCode, bond_series
from src.ar_bonds.settlement import SettlementLag, SettlementRegime, ex_date, flow_table, payment_day

T = pd.Timestamp
# Weekdays with two consecutive holidays on Mon 2024-01-08 and Tue 2024-01-09 (the nominal payment date).
CAL = pd.bdate_range("2023-12-20", "2024-01-31").drop([T("2024-01-08"), T("2024-01-09")])


def _regime(*entries: tuple) -> SettlementRegime:
    return SettlementRegime(tuple(SettlementLag(T(d), lag) for d, lag in entries))


LAG1 = _regime(("2000-01-01", 1))
LAG2 = _regime(("2000-01-01", 2))


class TestPaymentDay:
    def test_rolls_to_next_trading_day(self):
        assert payment_day(T("2024-01-09"), CAL) == T("2024-01-10")
        assert payment_day(T("2024-01-10"), CAL) == T("2024-01-10")
        assert payment_day(T("2024-01-06"), CAL) == T("2024-01-10")  # Saturday, then two holidays

    def test_beyond_calendar_is_none(self):
        assert payment_day(T("2024-02-01"), CAL) is None

    def test_before_calendar_start_raises(self):
        with pytest.raises(CalendarError):
            payment_day(T("2023-12-19"), CAL)


class TestExDate:
    @pytest.mark.parametrize("regime,expected", [(LAG1, "2024-01-05"), (LAG2, "2024-01-04")])
    def test_payment_on_holiday(self, regime, expected):
        assert ex_date(T("2024-01-10"), CAL, regime) == T(expected)

    @pytest.mark.parametrize("regime,expected", [(LAG1, "2024-01-12"), (LAG2, "2024-01-11")])
    def test_payment_on_monday_after_weekend(self, regime, expected):
        assert ex_date(payment_day(T("2024-01-14"), CAL), CAL, regime) == T(expected)

    @pytest.mark.parametrize("regime,expected", [(LAG1, "2024-01-10"), (LAG2, "2024-01-05")])
    def test_lag_reaches_back_over_holidays(self, regime, expected):
        assert ex_date(T("2024-01-11"), CAL, regime) == T(expected)

    def test_single_lag1_regime_equals_old_rule_previous_calendar_day(self):
        for k in range(1, len(CAL)):
            assert ex_date(CAL[k], CAL, LAG1) == CAL[k - 1]

    def test_single_lag2_regime_is_two_trading_days_before(self):
        for k in range(2, len(CAL)):
            assert ex_date(CAL[k], CAL, LAG2) == CAL[k - 2]

    def test_ex_date_before_calendar_start_is_none(self):
        assert ex_date(CAL[0], CAL, LAG1) is None
        assert ex_date(CAL[1], CAL, LAG1) == CAL[0]
        assert ex_date(CAL[1], CAL, LAG2) is None
        assert ex_date(CAL[2], CAL, LAG2) == CAL[0]

    def test_payment_day_must_be_a_trading_day(self):
        with pytest.raises(CalendarError):
            ex_date(T("2024-01-09"), CAL, LAG1)

    def test_regime_switch_boundary(self):
        cal = pd.bdate_range("2024-05-13", "2024-06-14")
        regime = _regime(("2000-01-01", 2), ("2024-05-27", 1))
        # trades on Fri 05-24 still settle T+2 (on Tue 05-28); trades from Mon 05-27 settle T+1
        assert ex_date(T("2024-05-24"), cal, regime) == T("2024-05-22")
        assert ex_date(T("2024-05-27"), cal, regime) == T("2024-05-23")
        assert ex_date(T("2024-05-28"), cal, regime) == T("2024-05-24")
        assert ex_date(T("2024-05-29"), cal, regime) == T("2024-05-28")
        assert ex_date(T("2024-05-30"), cal, regime) == T("2024-05-29")


class TestRegime:
    def test_lag_in_force(self):
        regime = _regime(("2000-01-01", 2), ("2024-05-27", 1))
        assert regime.lag_on(T("2024-05-24")) == 2
        assert regime.lag_on(T("2024-05-27")) == 1

    @pytest.mark.parametrize(
        "entries",
        [
            (),
            (("2024-01-01", 0),),
            (("2024-01-01", 1), ("2023-01-01", 2)),
            (("2024-01-01", 1), ("2024-01-01", 2)),
        ],
        ids=["empty", "zero-lag", "unsorted", "duplicate"],
    )
    def test_malformed_regime_raises(self, entries):
        with pytest.raises(SettlementRegimeError):
            _regime(*entries)

    def test_date_before_first_entry_raises(self):
        with pytest.raises(SettlementRegimeError):
            _regime(("2024-01-01", 1)).lag_on(T("2023-12-29"))


class TestFlowTable:
    def test_known_ex_dates_drop_payments_before_calendar_and_keep_late_ones_unknown(self):
        cal = pd.bdate_range("2021-09-23", "2025-10-31")
        table = flow_table(bond_series(SeriesCode.S30).schedule(), cal, LAG1)
        assert table.nominal_dates[0] == T("2022-01-09")  # 2021 payments precede the calendar
        known = ~table.ex_dates.isna()
        assert table.nominal_dates[known][-1] == T("2025-07-09")
        assert table.payment_days[~known].isna().all() and table.nominal_dates[~known][0] == T("2026-01-09")
        assert table.ex_dates[0] == T("2022-01-07")  # payment Mon 2022-01-10, ex Fri 2022-01-07
        np.testing.assert_allclose(table.amounts[0], 0.25, atol=1e-12)

    def test_two_payments_on_one_ex_date_raise(self):
        sched = CashFlowSchedule(
            series=SeriesCode.S30,
            nominal_dates=pd.DatetimeIndex(["2024-01-08", "2024-01-09"]),
            coupons=np.array([1.0, 1.0]),
            amortizations=np.array([0.0, 0.0]),
            outstanding=np.array([100.0, 100.0]),
        )
        with pytest.raises(ExDateCollisionError):
            flow_table(sched, CAL, LAG1)
