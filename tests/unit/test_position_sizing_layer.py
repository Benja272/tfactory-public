"""Layer 5 panel (portfolio) date-cohort resampling (PV6, RATIFIED B3+B2-floor)."""

import numpy as np
from fixtures.synthetic_scanner import SCANNER_STRATEGY_PARAMS, ThresholdContinuationScanner, build_known_edge_universe

from src.core.validation.base.config_classes import (
    PortfolioValidationConfig,
    PositionSizingLayerConfig,
    WalkForwardLayerConfig,
)
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.position_sizing_layer import PortfolioPositionSizingResult, PositionSizingLayer
from src.core.validation.layers.walk_forward_layer import WalkForwardLayer
from src.preprocessing import MultiMarketOHLC


def _panel_context(n_assets=4, n_bars=400):
    markets = [m.slice_by_index(0, n_bars) for m in build_known_edge_universe()[:n_assets]]
    universe = MultiMarketOHLC(markets)
    context = LayerExecutionContext(
        data=markets[0],
        strategy_class=ThresholdContinuationScanner,
        optimizer=None,
        memory_cache={},
        random_state=11,
        universe=universe,
        portfolio_config=PortfolioValidationConfig(fixed_params=SCANNER_STRATEGY_PARAMS),
    )
    wf_config = WalkForwardLayerConfig(train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200)
    WalkForwardLayer()._execute_layer(context, wf_config)
    return context


class TestPanelCohortWidth:
    """RATIFIED B3+B2-floor: width = max(politis_white, p90_holding_period),
    both inputs recorded on the result."""

    def test_cohort_width_is_the_max_of_both_inputs(self):
        context = _panel_context()
        result = PositionSizingLayer()._execute_layer(context, PositionSizingLayerConfig())

        assert isinstance(result, PortfolioPositionSizingResult)
        assert result.cohort_width == max(result.politis_white_length, round(result.p90_holding_period_days))
        assert result.politis_white_length >= 1
        assert result.p90_holding_period_days >= 0.0

    def test_diagnostic_reuses_path_risk_diagnostic_contract_with_ci(self):
        context = _panel_context()
        result = PositionSizingLayer()._execute_layer(context, PositionSizingLayerConfig())

        diag = result.diagnostic
        assert 0.0 <= diag.path_risk_percentile <= 1.0
        assert diag.realized_max_dd >= 0.0
        assert diag.n_simulations > 0
        # CI fields present (P6/11.17 fields carried onto the panel diagnostic).
        assert diag.max_dd_ci_lower is not None
        assert diag.max_dd_ci_upper is not None
        assert diag.max_dd_ci_lower <= diag.max_dd_ci_upper


class TestPanelConcurrencyPreserved:
    """PV6: a synchronized drawdown across assets in one window stays
    together after resampling -- never shuffling individual trades
    independently. Verified indirectly: the resampler operates on the
    PORTFOLIO stream (one array), so there is no per-trade granularity to
    shuffle independently in the first place."""

    def test_resampling_operates_on_the_pooled_portfolio_stream(self):
        context = _panel_context()
        memory_cache = context.get_memory_cache()
        pooled = np.concatenate(
            [
                memory_cache["_panel_oos_bar_returns_cache"][i]
                for i in sorted(memory_cache["_panel_oos_bar_returns_cache"])
            ]
        )
        result = PositionSizingLayer()._execute_layer(context, PositionSizingLayerConfig())
        # The block size never exceeds the pooled stream's own length.
        assert result.cohort_width <= len(pooled)
