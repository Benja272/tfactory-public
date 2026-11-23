"""Bridge from a carry ledger to ReturnSeries: log1p(net / c) with an explicit validity mask."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.carry.errors import CarryCapitalError, CarryRuinError, UnsupportedSeriesKindError
from src.carry.ledger import CarryLedgerResult
from src.carry.series import SpreadProvenance
from src.core.return_series import ReturnSeries, ReturnSeriesKind, ReturnSeriesProducer

N = 40
E1, E2 = np.exp(0.001), np.exp(0.0012)


def _toy_ledger() -> CarryLedgerResult:
    """The design toy table (rows 0-39 plus the terminal flat row)."""
    funding, basis, fees, spread = (np.zeros(N + 1) for _ in range(4))
    fills = np.zeros(N + 1, dtype=np.int64)
    funding[14:31], funding[31:N], basis[14:31] = 4e-4, 8e-4, E1 - E2
    for row, fee, half, count in ((14, 9e-5, 3e-4, 2), (31, 5.9e-4, 5e-4, 2), (39, 5e-4, 4e-4, 2)):
        fees[row], spread[row], fills[row] = fee, half, count
    held = np.zeros(N + 1, dtype=bool)
    held[14:N] = True
    return CarryLedgerResult(
        market_keys=("A", "B", "C"),
        days=pd.date_range("2026-01-01", periods=N + 1, freq="D"),
        funding=funding,
        basis=basis,
        fees=fees,
        spread=spread,
        net=funding + basis - fees - spread,
        fills=fills,
        valid=np.ones(N + 1, dtype=bool),
        held=held,
        in_market=held | (fills > 0),
        spread_provenance=(SpreadProvenance.RECORDED,) * 3,
        max_spread_age_days=39.0,
    )


def _invalidate(ledger: CarryLedgerResult, row: int) -> CarryLedgerResult:
    valid = ledger.valid.copy()
    valid[row] = False
    net = ledger.net.copy()
    net[row] = np.nan
    return dataclasses.replace(ledger, valid=valid, net=net)


class TestValues:
    def test_all_bars_at_unit_capital_is_log1p_net(self):
        ledger = _toy_ledger()
        series = ReturnSeriesProducer.from_carry_ledger(ledger, 1.0, ReturnSeriesKind.ALL_BARS)
        assert isinstance(series, ReturnSeries) and series.kind is ReturnSeriesKind.ALL_BARS
        np.testing.assert_allclose(series.values, np.log1p(ledger.net), atol=1e-15, rtol=0)
        assert series.valid.all() and len(series.values) == N + 1
        assert series.index.equals(ledger.days)

    def test_capital_scales_the_return_once(self):
        ledger = _toy_ledger()
        series = ReturnSeriesProducer.from_carry_ledger(ledger, 0.5, ReturnSeriesKind.ALL_BARS)
        np.testing.assert_allclose(series.values, np.log1p(ledger.net / 0.5), atol=1e-15, rtol=0)

    def test_time_in_market_is_the_held_fraction_of_all_rows(self):
        ledger = _toy_ledger()
        for kind in (ReturnSeriesKind.ALL_BARS, ReturnSeriesKind.IN_MARKET_BARS):
            series = ReturnSeriesProducer.from_carry_ledger(ledger, 1.0, kind)
            assert series.time_in_market == pytest.approx(26 / 41, abs=1e-15)

    def test_in_market_bars_select_in_market_rows(self):
        ledger = _toy_ledger()
        series = ReturnSeriesProducer.from_carry_ledger(ledger, 1.0, ReturnSeriesKind.IN_MARKET_BARS)
        assert len(series.values) == int(ledger.in_market.sum()) == 26
        np.testing.assert_allclose(series.values, np.log1p(ledger.net[ledger.in_market]), atol=1e-15, rtol=0)
        assert series.index.equals(ledger.days[ledger.in_market])
        assert len(series.valid) == len(series.values)

    def test_per_trade_is_unsupported(self):
        with pytest.raises(UnsupportedSeriesKindError):
            ReturnSeriesProducer.from_carry_ledger(_toy_ledger(), 1.0, ReturnSeriesKind.PER_TRADE)


class TestValidityMask:
    def test_invalid_rows_are_nan_with_valid_false(self):
        ledger = _invalidate(_toy_ledger(), 20)
        series = ReturnSeriesProducer.from_carry_ledger(ledger, 1.0, ReturnSeriesKind.ALL_BARS)
        assert not series.valid[20] and np.isnan(series.values[20])
        assert series.valid.sum() == N and np.isfinite(series.values[series.valid]).all()

    def test_invalid_rows_are_masked_in_market_bars_too(self):
        ledger = _invalidate(_toy_ledger(), 20)
        series = ReturnSeriesProducer.from_carry_ledger(ledger, 1.0, ReturnSeriesKind.IN_MARKET_BARS)
        assert (~series.valid).sum() == 1 and np.isnan(series.values[~series.valid]).all()


class TestCapitalAndRuin:
    @pytest.mark.parametrize("capital", [0.0, -1.0, np.nan, np.inf])
    def test_bad_capital_raises(self, capital):
        with pytest.raises(CarryCapitalError):
            ReturnSeriesProducer.from_carry_ledger(_toy_ledger(), capital, ReturnSeriesKind.ALL_BARS)

    def test_omitted_capital_is_a_type_error(self):
        with pytest.raises(TypeError):
            ReturnSeriesProducer.from_carry_ledger(_toy_ledger(), kind=ReturnSeriesKind.ALL_BARS)

    def test_tiny_capital_on_the_toy_is_ruin(self):
        ledger = _toy_ledger()
        assert ledger.net[14] / 1e-4 == pytest.approx(-1.90, abs=0.01)
        with pytest.raises(CarryRuinError):
            ReturnSeriesProducer.from_carry_ledger(ledger, 1e-4, ReturnSeriesKind.ALL_BARS)

    def test_net_exactly_minus_capital_is_ruin(self):
        ledger = _toy_ledger()
        net = np.zeros(N + 1)
        net[5] = -0.5
        with pytest.raises(CarryRuinError):
            ReturnSeriesProducer.from_carry_ledger(dataclasses.replace(ledger, net=net), 0.5, ReturnSeriesKind.ALL_BARS)

    def test_ruin_on_an_invalid_row_is_ignored(self):
        ledger = _invalidate(_toy_ledger(), 14)  # the ruinous row at c = 1e-4 is invalid, others are tiny
        net = np.where(ledger.valid, 0.0, np.nan)
        series = ReturnSeriesProducer.from_carry_ledger(
            dataclasses.replace(ledger, net=net), 1e-4, ReturnSeriesKind.ALL_BARS
        )
        assert not series.valid[14]
