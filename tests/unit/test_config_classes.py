"""Panel configuration surface (design §3, Slice B2).

`PortfolioValidationConfig.fixed_params` is removed with no alias: the panel
path now declares a `param_grid` (searched by panel Layer 1, every Layer 2
replicate and every Layer 3 TRAIN slice) instead of a single fixed parameter set.
`LayerExecutionContext.get_insample_universe()` is the panel analogue of
`get_insample_data()`, sliced on the SAME `data_boundaries` every layer shares.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.validation.base.config_classes import PortfolioValidationConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.preprocessing import MetricType, MultiMarketOHLC, create_ohlc_data


def _market(symbol, n_bars=60, seed=0):
    rng = np.random.default_rng(seed)
    closes = 100.0 * np.cumprod(1 + rng.normal(0, 0.01, n_bars))
    dates = pd.date_range("2024-01-01", periods=n_bars, freq="D")
    df = pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes}, index=dates)
    return create_ohlc_data(df, symbol, "1d", log_space=False)


def _universe(n_assets=2, n_bars=60):
    return MultiMarketOHLC([_market(f"SYM{i}", n_bars=n_bars, seed=i) for i in range(n_assets)])


class TestPortfolioValidationConfigNoFixedParams:
    """B2.1: `fixed_params` is gone, `param_grid` is required, `objective`
    defaults to TOTAL_RETURN and rejects anything else."""

    def test_has_no_fixed_params_field(self):
        config = PortfolioValidationConfig(param_grid={"period": [10]})
        assert not hasattr(config, "fixed_params")

    def test_param_grid_is_required(self):
        with pytest.raises(TypeError):
            PortfolioValidationConfig()  # missing required param_grid

    def test_objective_defaults_to_total_return(self):
        config = PortfolioValidationConfig(param_grid={"period": [10]})
        assert config.objective is MetricType.TOTAL_RETURN

    def test_non_total_return_objective_raises(self):
        with pytest.raises(ValueError, match="TOTAL_RETURN"):
            PortfolioValidationConfig(param_grid={"period": [10]}, objective=MetricType.SHARPE_RATIO)


class TestPortfolioValidationConfigParamGridContract:
    """D.24/D.27: the docstring states the one grid every search uses, and
    the interim pre-Slice-D `single_combo()` accessor is gone with no alias
    (every panel layer now re-selects from the full grid)."""

    def test_docstring_documents_the_shared_flat_grid(self):
        doc = " ".join(PortfolioValidationConfig.__doc__.split())
        assert (
            "the flat global grid searched by panel L1, every L2 replicate and every L3 TRAIN slice; PS1 applies" in doc
        )

    def test_interim_single_combo_accessor_is_removed(self):
        assert not hasattr(PortfolioValidationConfig, "single_combo")


class TestGetInsampleUniverse:
    """B2.3/B2.4: `context.get_insample_universe()` slices the declared
    universe on the SAME `data_boundaries` every layer shares."""

    def test_returns_the_insample_slice(self):
        universe = _universe(n_assets=2, n_bars=60)
        context = LayerExecutionContext(
            data=universe.markets[0],
            strategy_class=object,
            optimizer=None,
            universe=universe,
            data_boundaries={"total_rows": 60, "insample_start": 0, "insample_end": 36, "oos_start": 36, "oos_end": 60},
        )
        insample_universe = context.get_insample_universe()
        assert len(insample_universe.index) == 36
        assert insample_universe.index.equals(universe.index[0:36])

    def test_raises_on_total_rows_mismatch(self):
        universe = _universe(n_assets=2, n_bars=60)
        context = LayerExecutionContext(
            data=universe.markets[0],
            strategy_class=object,
            optimizer=None,
            universe=universe,
            data_boundaries={"total_rows": 61, "insample_start": 0, "insample_end": 36, "oos_start": 36, "oos_end": 60},
        )
        with pytest.raises(ValueError):
            context.get_insample_universe()

    def test_raises_without_a_declared_universe(self):
        context = LayerExecutionContext(
            data=_market("SYM0"),
            strategy_class=object,
            optimizer=None,
            data_boundaries={"total_rows": 60, "insample_start": 0, "insample_end": 36, "oos_start": 36, "oos_end": 60},
        )
        with pytest.raises(RuntimeError):
            context.get_insample_universe()
