"""Global-only parameter intake for the portfolio objective (PS1/PS2).

Ground truth: `specs/parameter-scope-declaration/spec.md` (traceability
legend, Slice 1), design.md §4.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.portfolio_objective import PanelObjective
from src.core.strategies import Strategy
from src.preprocessing import create_ohlc_data


class _ATRLookbackStrategy(Strategy):
    """Test-only: one GLOBAL ``atr_multiple`` parameter, combined with each
    asset's OWN volatility, derives a DIFFERENT numeric lookback per asset
    through the IDENTICAL fixed rule (PS2). Never trades -- only the derived
    lookback is inspected by these tests.
    """

    ALLOW_LONG = True
    SIGNALS_ARE_EVENTS = False

    def _validate_parameters(self) -> None:
        if "atr_multiple" not in self.parameters:
            raise ValueError("Missing required parameter: atr_multiple")

    def generate_signals(self, data):
        return self.generate_holding_signals(data).iloc[:, 0]

    def derived_lookback(self, data) -> int:
        """The SAME fixed rule applied to every asset: lookback = round(atr_multiple * volatility_pct)."""
        ohlc = self._ensure_ohlc_data(data)
        close = ohlc["Close"]
        vol_pct = float(close.pct_change().std() * 100)
        return max(1, round(self.parameters["atr_multiple"] * vol_pct))

    def generate_holding_signals(self, data):
        ohlc = self._ensure_ohlc_data(data)
        return pd.DataFrame({"position": np.zeros(len(ohlc), dtype=int)}, index=ohlc.index)


def _market(symbol, closes):
    dates = pd.date_range("2024-01-01", periods=len(closes), freq="D")
    df = pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes}, index=dates)
    return create_ohlc_data(df, symbol, "1d", log_space=False)


class TestPS1RejectsPerAssetScope:
    """PS1: an asset-specific parameter override attempt fails validation;
    no per-asset scope is constructed."""

    def test_nested_per_asset_override_fails_before_any_scope_is_built(self):
        markets = [_market("AAA", [100.0, 101.0, 99.0, 103.0]), _market("BBB", [50.0, 49.0, 51.0, 52.0])]
        objective = PanelObjective(
            strategy_class=_ATRLookbackStrategy,
            markets=markets,
            backtester=Backtester(),
            min_trades_for_metric=0,
        )
        nested_params = {"atr_multiple": {"AAA": 2.0, "BBB": 3.0}}

        with pytest.raises(ValueError, match="flat, global parameters"):
            objective.evaluate(nested_params)

    def test_flat_global_params_pass_through_unrejected(self):
        markets = [_market("AAA", [100.0, 101.0, 99.0, 103.0]), _market("BBB", [50.0, 49.0, 51.0, 52.0])]
        objective = PanelObjective(
            strategy_class=_ATRLookbackStrategy,
            markets=markets,
            backtester=Backtester(),
            min_trades_for_metric=0,
        )
        result = objective.evaluate({"atr_multiple": 2.0})
        assert result.params == {"atr_multiple": 2.0}


class TestPS2SameGlobalParamDerivesDifferentPerAssetValues:
    """PS2: one global ATR-multiple parameter derives different numeric
    lookbacks for two assets of different volatility, both through the
    identical fixed rule."""

    def test_identical_rule_different_numeric_outcome(self):
        rng = np.random.default_rng(0)
        low_vol_closes = list(100.0 * np.cumprod(1 + rng.normal(0, 0.002, 300)))
        high_vol_closes = list(100.0 * np.cumprod(1 + rng.normal(0, 0.02, 300)))
        low_vol = _market("LOWVOL", low_vol_closes)
        high_vol = _market("HIGHVOL", high_vol_closes)

        strategy = _ATRLookbackStrategy({"atr_multiple": 2.0})
        low_lookback = strategy.derived_lookback(low_vol)
        high_lookback = strategy.derived_lookback(high_vol)

        assert low_lookback != high_lookback
