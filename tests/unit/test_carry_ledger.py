"""Carry pair ledger: toy oracle, variants V1-V6, truncation, kernel parity, basis identity."""

import dataclasses
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import pytest

from src.carry.errors import FeeScheduleError, MarketSpanError, MissingSpreadError, SeriesFormatError, WindowLeakError
from src.carry.ledger import CarryLedgerResult, HoldingsPath, compute_carry_ledger
from src.carry.series import DailyMarket, FeeSchedule, MarketSpec, SpreadProvenance, SpreadSeries
from src.carry.window import DataWindow, ExclusionWindow, WindowRole
from src.core import panel_kernel

N = 40
DAYS = pd.date_range("2026-01-01", periods=N, freq="D")
TERMINAL = pd.Timestamp("2026-02-10")
WINDOW = DataWindow(
    first_stamp=pd.Timestamp("2025-12-31 01:00", tz="UTC"),
    last_stamp=pd.Timestamp("2026-02-10 00:00", tz="UTC"),
    role=WindowRole.DEVELOPMENT,
    exclusions=(),
)
E1, E2 = np.exp(0.001), np.exp(0.0012)
FEES = (0.0, 9e-5, 5e-4)
HALF_SPREADS = (1e-4, 2e-4, 3e-4)
PROVENANCE = (SpreadProvenance.RECORDED, SpreadProvenance.ESTIMATED, SpreadProvenance.ESTIMATED)
TOL = 1e-12


def _spec(
    key, fee_days, fee_rates, half_spread, provenance, first="2026-01-01", end="2026-02-09", spread_day="2026-01-01"
):
    return MarketSpec(
        key=key,
        fees=FeeSchedule(effective_days=pd.DatetimeIndex(fee_days), taker_rates=np.asarray(fee_rates)),
        spread=SpreadSeries(
            days=pd.DatetimeIndex([spread_day]), half_spreads=np.array([half_spread]), provenance=provenance
        ),
        first_day=pd.Timestamp(first),
        end_day=pd.Timestamp(end),
    )


def _toy_markets(window=WINDOW, spread_override: Optional[float] = None, b_fee_step: bool = False, b_end="2026-02-09"):
    idx = np.arange(N)
    closes = (100 * np.exp(0.001 * idx), 100 * np.exp(0.0012 * idx), 100 * np.exp(0.001 * idx))
    funding_c = np.where(idx >= 25, 9e-4, 3e-4)
    fundings = (np.full(N, 1e-4), np.full(N, 5e-4), funding_c)
    markets = []
    for k, key in enumerate("ABC"):
        fee_days, fee_rates = ["2025-12-01"], [FEES[k]]
        if key == "B" and b_fee_step:
            fee_days, fee_rates = ["2025-12-01", "2026-02-01"], [9e-5, 1.9e-4]
        half = HALF_SPREADS[k] if spread_override is None else spread_override
        prov = PROVENANCE[k] if spread_override is None else SpreadProvenance.ASSUMED
        spec = _spec(key, fee_days, fee_rates, half, prov, end=b_end if key == "B" else "2026-02-09")
        markets.append(DailyMarket(spec=spec, window=window, days=DAYS, funding=fundings[k], close=closes[k]))
    return markets


def _toy_path(c_flat_from: Optional[int] = None, a_flat_from: Optional[int] = None) -> HoldingsPath:
    holdings = np.zeros((3, N), dtype=np.int8)
    holdings[0, 14:] = 1
    holdings[1, 14:31] = -1
    holdings[2, 31:] = -1
    if c_flat_from is not None:
        holdings[2, c_flat_from:] = 0
    if a_flat_from is not None:
        holdings[0, a_flat_from:] = 0
    return HoldingsPath(days=DAYS, holdings=holdings)


def _ledger(markets=None, path=None) -> CarryLedgerResult:
    return compute_carry_ledger(tuple(markets or _toy_markets()), path or _toy_path())


def _expected_toy():
    cols = {name: np.zeros(N + 1) for name in ("funding", "basis", "fees", "spread", "fills")}
    in_market = np.zeros(N + 1, dtype=bool)
    cols["funding"][14:31] = 4e-4
    cols["funding"][31:N] = 8e-4
    cols["basis"][14:31] = E1 - E2
    in_market[14:N] = True
    for row, fee, spread in ((14, 9e-5, 3e-4), (31, 5.9e-4, 5e-4), (39, 5e-4, 4e-4)):
        cols["fees"][row], cols["spread"][row], cols["fills"][row] = fee, spread, 2
    return cols, in_market


class TestToyOracle:
    def test_every_row_matches_the_design_table(self):
        result = _ledger()
        cols, in_market = _expected_toy()
        assert len(result.days) == N + 1 and result.days[-1] == TERMINAL
        for name, expected in cols.items():
            np.testing.assert_allclose(getattr(result, name), expected, atol=TOL, err_msg=name)
        np.testing.assert_array_equal(result.in_market, in_market)
        assert result.valid.all()

    def test_identity_net_on_every_row(self):
        r = _ledger()
        np.testing.assert_allclose(r.net, r.funding + r.basis - r.fees - r.spread, atol=TOL)

    def test_totals(self):
        r = _ledger()
        assert r.fills.sum() == 6
        assert r.fees.sum() == pytest.approx(1.18e-3, abs=TOL)
        assert r.spread.sum() == pytest.approx(1.2e-3, abs=TOL)

    def test_provenance_and_keys_reach_the_result(self):
        r = _ledger()
        assert r.market_keys == ("A", "B", "C")
        assert r.spread_provenance == PROVENANCE
        assert r.max_spread_age_days == 39.0

    def test_held_indicator_excludes_the_terminal_row(self):
        held = _ledger().held
        assert held[14:N].all() and not held[:14].any() and not held[N]


class TestVariants:
    def test_v1_missing_funding_moves_open_costs_to_next_day(self):
        markets = _toy_markets()
        funding = np.array(markets[1].funding)
        funding[14] = np.nan
        markets[1] = dataclasses.replace(markets[1], funding=funding)
        r = _ledger(markets)
        assert not r.valid[14] and r.valid[15]
        assert np.isnan(r.funding[14]) and np.isnan(r.net[14])
        assert (r.fees[14], r.spread[14], r.fills[14]) == (0, 0, 0)
        assert (r.fees[15], r.spread[15], r.fills[15]) == pytest.approx((9e-5, 3e-4, 2), abs=TOL)
        base = _ledger()
        assert r.fees.sum() == pytest.approx(base.fees.sum(), abs=TOL)
        assert r.spread.sum() == pytest.approx(base.spread.sum(), abs=TOL)
        assert r.fills.sum() == base.fills.sum()

    def test_v2_missing_closes_put_close_costs_on_the_terminal_row(self):
        markets = _toy_markets()
        close = np.array(markets[0].close)
        close[38:40] = np.nan
        markets[0] = dataclasses.replace(markets[0], close=close)
        r, base = _ledger(markets), _ledger()
        assert not r.valid[38] and not r.valid[39] and r.valid[N]
        assert (r.fees[N], r.spread[N], r.fills[N]) == pytest.approx((5e-4, 4e-4, 2), abs=TOL)
        assert r.in_market[N]
        np.testing.assert_array_equal(r.net[:38], base.net[:38])

    def test_v3_exclusion_then_flat_moves_close_costs_to_day_36(self):
        window = DataWindow(
            first_stamp=WINDOW.first_stamp,
            last_stamp=WINDOW.last_stamp,
            role=WindowRole.DEVELOPMENT,
            exclusions=(ExclusionWindow("C", DAYS[35], DAYS[35]),),
        )
        markets = _toy_markets(window=window)
        for k in (0, 2):
            close, funding = np.array(markets[k].close), np.array(markets[k].funding)
            if k == 2:
                close[35] = funding[35] = np.nan
            markets[k] = dataclasses.replace(markets[k], close=close, funding=funding)
        r = _ledger(markets, _toy_path(c_flat_from=36, a_flat_from=36))
        assert not r.valid[35] and r.valid[36]
        assert (r.fees[35], r.spread[35], r.fills[35]) == (0, 0, 0)
        assert (r.fees[36], r.spread[36], r.fills[36]) == pytest.approx((5e-4, 4e-4, 2), abs=TOL)
        assert r.in_market[36] and not r.held[36]

    def test_v4_fee_step_applies_from_its_effective_day(self):
        r = _ledger(_toy_markets(b_fee_step=True))
        assert r.fees[31] == pytest.approx(6.9e-4, abs=TOL)
        assert r.fees[14] == pytest.approx(9e-5, abs=TOL)

    def test_v5_holding_past_end_day_raises(self):
        with pytest.raises(MarketSpanError):
            _ledger(_toy_markets(b_end="2026-01-30"))

    def test_v6_uniform_assumed_spread_is_tagged(self):
        r = _ledger(_toy_markets(spread_override=2e-4))
        assert r.spread[14] == pytest.approx(4e-4, abs=TOL)
        assert r.spread_provenance == (SpreadProvenance.ASSUMED,) * 3

    def test_exclusion_on_a_held_day_is_invalid_and_costs_are_zero(self):
        window = DataWindow(
            first_stamp=WINDOW.first_stamp,
            last_stamp=WINDOW.last_stamp,
            role=WindowRole.DEVELOPMENT,
            exclusions=(ExclusionWindow("A", DAYS[22], DAYS[22]),),
        )
        r = _ledger(_toy_markets(window=window))
        assert not r.valid[22]
        assert np.isnan(r.funding[22]) and np.isnan(r.basis[22]) and np.isnan(r.net[22])
        assert (r.fees[22], r.spread[22], r.fills[22]) == (0, 0, 0)

    def test_missing_fee_on_a_fill_raises(self):
        markets = _toy_markets()
        spec = _spec("B", ["2026-03-01"], [9e-5], 2e-4, SpreadProvenance.ESTIMATED)
        markets[1] = dataclasses.replace(markets[1], spec=spec)
        with pytest.raises(FeeScheduleError):
            _ledger(markets)

    def test_missing_spread_on_a_fill_raises(self):
        markets = _toy_markets()
        spec = _spec("B", ["2025-12-01"], [9e-5], 2e-4, SpreadProvenance.ESTIMATED, spread_day="2026-01-20")
        markets[1] = dataclasses.replace(markets[1], spec=spec)
        with pytest.raises(MissingSpreadError):
            _ledger(markets)


class TestFundingSign:
    def test_single_long_pays_positive_funding(self):
        market = dataclasses.replace(_toy_markets()[0], close=np.full(N, 100.0))
        holdings = np.zeros((1, N), dtype=np.int8)
        holdings[0, 5:20] = 1
        r = compute_carry_ledger((market,), HoldingsPath(days=DAYS, holdings=holdings))
        assert r.funding[10] == pytest.approx(-1e-4, abs=TOL)
        assert r.basis[10] == 0.0

    def test_single_short_receives_positive_funding(self):
        market = dataclasses.replace(_toy_markets()[0], close=np.full(N, 100.0))
        holdings = np.zeros((1, N), dtype=np.int8)
        holdings[0, 5:20] = -1
        r = compute_carry_ledger((market,), HoldingsPath(days=DAYS, holdings=holdings))
        assert r.funding[10] == pytest.approx(1e-4, abs=TOL)


class TestGuards:
    def test_holdings_values_and_shape_validated(self):
        with pytest.raises(SeriesFormatError):
            HoldingsPath(days=DAYS, holdings=np.full((1, N), 2, dtype=np.int8))
        with pytest.raises(SeriesFormatError):
            HoldingsPath(days=DAYS, holdings=np.zeros((1, N - 1), dtype=np.int8))

    def test_non_contiguous_days_raise(self):
        with pytest.raises(SeriesFormatError):
            HoldingsPath(days=DAYS[::2], holdings=np.zeros((1, N // 2), dtype=np.int8))

    def test_universe_size_must_match_holdings(self):
        with pytest.raises(SeriesFormatError):
            compute_carry_ledger(tuple(_toy_markets()[:2]), _toy_path())

    def test_markets_must_share_one_window(self):
        other = DataWindow(
            first_stamp=WINDOW.first_stamp, last_stamp=WINDOW.last_stamp, role=WindowRole.HELD_OUT, exclusions=()
        )
        markets = _toy_markets()
        markets[1] = dataclasses.replace(markets[1], window=other)
        with pytest.raises(WindowLeakError):
            _ledger(markets)

    def test_path_outside_window_raises(self):
        days = pd.date_range("2026-01-20", periods=N, freq="D")  # runs past the window end
        with pytest.raises(WindowLeakError):
            compute_carry_ledger(
                tuple(_toy_markets()[:1]), HoldingsPath(days=days, holdings=np.zeros((1, N), dtype=np.int8))
            )

    def test_path_before_market_first_day_raises(self):
        markets = _toy_markets()
        spec = _spec("A", ["2025-12-01"], [0.0], 1e-4, SpreadProvenance.RECORDED, first="2026-01-20")
        markets[0] = dataclasses.replace(markets[0], spec=spec)
        with pytest.raises(MarketSpanError):
            _ledger(markets)


def _chooser(funding: np.ndarray, window: int, reads_current_day: bool) -> np.ndarray:
    """Test-local rule: hold long when the trailing mean funding is positive. The leaky variant reads day j."""
    held = np.zeros(len(funding), dtype=np.int8)
    for j in range(len(funding)):
        end = j + 1 if reads_current_day else j
        chunk = funding[max(0, end - window) : end]
        held[j] = 1 if len(chunk) and np.mean(chunk) > 0 else 0
    return held


def _truncated_pair(reads_current_day: bool) -> Tuple[CarryLedgerResult, CarryLedgerResult, int]:
    cut_day = 30  # D = DAYS[30]; the cut data end at D-1, so rows 0..29 must be unchanged
    funding = np.where(np.arange(N) < 10, -1e-4, 1e-4).astype(float)
    close = 100 * np.exp(0.001 * np.arange(N))
    base = _toy_markets()[0]
    full_market = dataclasses.replace(base, funding=funding, close=close)
    cut_market = dataclasses.replace(base, days=DAYS[:cut_day], funding=funding[:cut_day], close=close[:cut_day])
    visible = np.full(N, np.nan)
    visible[:cut_day] = funding[:cut_day]
    full_held = _chooser(funding, 5, reads_current_day)
    cut_held = _chooser(visible, 5, reads_current_day)[: cut_day + 1]  # day D is decided, its data are absent
    full = compute_carry_ledger((full_market,), HoldingsPath(days=DAYS, holdings=full_held.reshape(1, -1)))
    cut = compute_carry_ledger((cut_market,), HoldingsPath(days=DAYS[: cut_day + 1], holdings=cut_held.reshape(1, -1)))
    return full, cut, cut_day


class TestTruncation:
    @pytest.mark.parametrize("field", ["funding", "basis", "fees", "spread", "fills", "net", "valid", "in_market"])
    def test_rows_before_the_cut_day_are_bitwise_equal(self, field):
        full, cut, cut_day = _truncated_pair(reads_current_day=False)
        np.testing.assert_array_equal(getattr(full, field)[:cut_day], getattr(cut, field)[:cut_day])

    def test_leaky_chooser_is_caught(self):
        full, cut, cut_day = _truncated_pair(reads_current_day=True)
        assert any(
            not np.array_equal(getattr(full, f)[:cut_day], getattr(cut, f)[:cut_day], equal_nan=True)
            for f in ("fees", "spread", "fills", "net")
        )


def _single_leg(log_returns: np.ndarray, held: np.ndarray) -> CarryLedgerResult:
    close = 100 * np.exp(np.cumsum(log_returns))
    spec = _spec("S", ["2025-12-01"], [0.0], 0.0, SpreadProvenance.ASSUMED)
    market = DailyMarket(spec=spec, window=WINDOW, days=DAYS, funding=np.zeros(N), close=close)
    return compute_carry_ledger((market,), HoldingsPath(days=DAYS, holdings=held.reshape(1, -1).astype(np.int8)))


def _expected_fills(held: np.ndarray) -> np.ndarray:
    """Independent loop: a close into a flat day books on the last positioned day."""
    delta = np.abs(np.diff(np.concatenate([[0], held, [0]])))
    fills = np.zeros(len(held) + 1)
    for j in range(len(held) + 1):
        flat_here = j == len(held) or held[j] == 0
        if not flat_here:
            fills[j] += delta[j]
        if j > 0 and flat_here:
            fills[j - 1] += delta[j]
    return fills


class TestKernelParity:
    def setup_method(self):
        rng = np.random.default_rng(7)
        self.log_returns = rng.normal(0.0, 0.02, N)
        self.log_returns[0] = 0.0
        self.log_returns[-1] = 0.03

    def _kernel(self, held: np.ndarray) -> np.ndarray:
        decided = np.concatenate([held[1:], [0]]).reshape(1, N, 1).astype(float)
        out = panel_kernel.net_bar_returns(np, decided, self.log_returns.reshape(1, N), 0.0)
        return out.net_returns[0, :, 0]

    def test_long_leg_matches_the_kernel(self):
        held = np.zeros(N, dtype=int)
        held[3:15], held[20:30] = 1, 1
        result = _single_leg(self.log_returns, held)
        bridged = np.log1p(result.net[:N])
        np.testing.assert_allclose(bridged, self._kernel(held), atol=TOL)

    def test_short_leg_follows_the_exact_identity(self):
        held = np.zeros(N, dtype=int)
        held[3:15], held[20:30] = -1, -1
        result = _single_leg(self.log_returns, held)
        rho = np.exp(self.log_returns)
        on = held != 0
        gap = np.log1p(result.net[:N]) - self._kernel(held)
        np.testing.assert_allclose(gap[on], np.log(1 - (rho[on] - 1) ** 2), atol=TOL)

    def test_fills_follow_the_attribution_rule_and_total(self):
        held = np.zeros(N, dtype=int)
        held[3:10], held[12:15], held[20:N] = 1, -1, 1
        result = _single_leg(self.log_returns, held)
        np.testing.assert_array_equal(result.fills, _expected_fills(held))
        delta_total = np.abs(np.diff(np.concatenate([[0], held]))).sum()
        assert result.fills.sum() == delta_total + abs(held[-1])


class TestBasisIdentity:
    def test_exact_minus_log_difference(self):
        rng = np.random.default_rng(11)
        r_l, r_h = rng.normal(0, 0.02, N), rng.normal(0, 0.02, N)
        r_l[5], r_h[5] = 0.01, -0.01
        markets = []
        for key, r in (("L", r_l), ("H", r_h)):
            spec = _spec(key, ["2025-12-01"], [0.0], 0.0, SpreadProvenance.ASSUMED)
            markets.append(
                DailyMarket(spec=spec, window=WINDOW, days=DAYS, funding=np.zeros(N), close=100 * np.exp(np.cumsum(r)))
            )
        holdings = np.zeros((2, N), dtype=np.int8)
        holdings[0, 1:], holdings[1, 1:] = 1, -1
        result = compute_carry_ledger(tuple(markets), HoldingsPath(days=DAYS, holdings=holdings))
        diff = result.basis[1:N] - (r_l - r_h)[1:]
        expected = (np.expm1(r_l) - r_l)[1:] - (np.expm1(r_h) - r_h)[1:]
        np.testing.assert_allclose(diff, expected, atol=TOL)
        bound = np.maximum(r_l**2, r_h**2)[1:] / 2 * np.exp(np.maximum(np.maximum(r_l, r_h), 0)[1:])
        assert (np.abs(diff) <= bound + TOL).all()
        assert abs(diff[4]) > 1e-7  # r_l = -r_h = 0.01: nonzero gap, about 3.3e-7
