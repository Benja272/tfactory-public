"""Portfolio-wide min-trades gate (DG22) via PanelObjective, and the SE4
synthetic-fixture phase gate.

Ground truth: `specs/validation-decision-gates/spec.md` (DG22),
`specs/scanner-strategy-execution/spec.md` (SE4), design.md §4 and
Contradiction C3.
"""

import pandas as pd
import pytest
from fixtures.synthetic_scanner import (
    SCANNER_STRATEGY_PARAMS,
    ThresholdContinuationScanner,
    build_known_edge_universe,
    build_known_no_edge_universe,
    count_triggers_per_asset_per_year,
)

from src.core.backtest import Backtester
from src.core.optimization import compute_portfolio_min_trades
from src.core.portfolio_objective import PanelObjective
from src.core.strategies import MovingAverageCrossStrategy
from src.preprocessing import create_ohlc_data


class TestSyntheticFixtureDensity:
    """SE4: observed trigger density is consistent with ~5 triggers/yr/asset,
    genuinely exercising the portfolio-wide min-trades gate."""

    def test_known_edge_density_near_five_per_year(self):
        density = count_triggers_per_asset_per_year(build_known_edge_universe())
        assert len(density) == 26
        for asset_density in density.values():
            assert 3.0 <= asset_density <= 9.0

    def test_known_no_edge_density_near_five_per_year(self):
        density = count_triggers_per_asset_per_year(build_known_no_edge_universe())
        assert len(density) == 26
        for asset_density in density.values():
            assert 3.0 <= asset_density <= 9.0


class TestPortfolioWideMinTradesGate:
    """DG22: 26 assets each ~5 trades/yr, none individually clearing the
    single-asset floor; the portfolio-wide PER_TRADE count clears the pooled
    floor and the gate passes on that pooled count."""

    def test_pooled_count_clears_a_floor_no_single_asset_clears(self):
        markets = build_known_no_edge_universe()
        threshold = compute_portfolio_min_trades(markets)

        objective = PanelObjective(
            strategy_class=ThresholdContinuationScanner,
            markets=markets,
            backtester=Backtester(),
            min_trades_for_metric=threshold,
        )
        result = objective.evaluate(SCANNER_STRATEGY_PARAMS)

        for n_trades in result.per_asset_n_trades.values():
            assert n_trades < threshold
        assert result.total_n_trades >= threshold
        assert result.passes_min_trades_gate is True


class TestC3NoDoubleGating:
    """C3: this gate governs L1/L3 admission on the PORTFOLIO-WIDE count
    only -- per-asset calls run through run_portfolio_backtest directly, so
    there is no inner single-asset gate in this path to fire a second time.
    """

    def test_per_asset_backtests_run_without_a_second_min_trades_filter(self):
        markets = build_known_no_edge_universe()
        objective = PanelObjective(
            strategy_class=ThresholdContinuationScanner,
            markets=markets,
            backtester=Backtester(),
            min_trades_for_metric=0,
        )
        result = objective.evaluate(SCANNER_STRATEGY_PARAMS)

        # Every per-asset backtest actually ran and recorded its real trade
        # count -- none was silently zeroed out by an inner single-asset gate.
        assert all(n_trades > 0 for n_trades in result.per_asset_n_trades.values())


class TestC4AlignmentDiagnosticOnPanelObjectivePath:
    """C4: PanelObjective.evaluate must raise the NAMED alignment diagnostic
    (offending symbols + first divergent timestamp) — never the generic
    `MultiMarketOHLC.__post_init__` error — when the universe it constructs
    is misaligned.
    """

    def test_misaligned_universe_raises_named_diagnostic(self):
        dates_a = pd.date_range("2024-01-01", periods=10, freq="D")
        dates_b = pd.date_range("2024-01-02", periods=10, freq="D")  # missing one shared day
        asset_a = create_ohlc_data(
            pd.DataFrame(
                {"Open": [100.0] * 10, "High": [100.0] * 10, "Low": [100.0] * 10, "Close": [100.0] * 10},
                index=dates_a,
            ),
            "AAA",
            "1d",
            log_space=False,
        )
        asset_b = create_ohlc_data(
            pd.DataFrame(
                {"Open": [50.0] * 10, "High": [50.0] * 10, "Low": [50.0] * 10, "Close": [50.0] * 10}, index=dates_b
            ),
            "BBB",
            "1d",
            log_space=False,
        )

        objective = PanelObjective(
            strategy_class=MovingAverageCrossStrategy,
            markets=[asset_a, asset_b],
            backtester=Backtester(),
            min_trades_for_metric=1,
        )

        with pytest.raises(ValueError) as excinfo:
            objective.evaluate({"fast_window": 2, "slow_window": 4})

        message = str(excinfo.value)
        assert "AAA" in message
        assert "BBB" in message
        first_divergent = dates_a.symmetric_difference(dates_b).min()
        assert str(first_divergent) in message


class TestKnownEdgeAndKnownNoEdgeSeparate:
    """Slice 2 phase gate (tasks.md 2.28): both fixtures run end-to-end
    through run_portfolio_backtest + PanelObjective; the known-edge fixture's
    pooled total return is clearly positive, the known-no-edge fixture's is
    clearly negative. The FORMAL statistical verdict is DG21/Slice 3's job --
    this is the execution-seam smoke test the phase gate calls for.

    The known-no-edge fixture's negative pooled return does NOT follow
    mechanically from "no true edge" -- its underlying process is mean-zero,
    so a zero-cost run's sign would be seed luck, not a guaranteed negative.
    It lands negative here because ``PanelObjective`` is built with a default
    ``Backtester()`` (nonzero slippage, commission, fixed cost per trade),
    and those costs are charged on every one of the ~900 triggers across the
    26-asset universe, dragging the mean-zero process below zero. The
    negative sign observed below is cost drag, not an edge-detection result.
    """

    def test_known_edge_positive_known_no_edge_negative(self):
        edge_markets = build_known_edge_universe()
        no_edge_markets = build_known_no_edge_universe()
        threshold = compute_portfolio_min_trades(edge_markets)

        edge_result = PanelObjective(
            strategy_class=ThresholdContinuationScanner,
            markets=edge_markets,
            backtester=Backtester(),
            min_trades_for_metric=threshold,
        ).evaluate(SCANNER_STRATEGY_PARAMS)

        no_edge_result = PanelObjective(
            strategy_class=ThresholdContinuationScanner,
            markets=no_edge_markets,
            backtester=Backtester(),
            min_trades_for_metric=threshold,
        ).evaluate(SCANNER_STRATEGY_PARAMS)

        assert edge_result.passes_min_trades_gate is True
        assert no_edge_result.passes_min_trades_gate is True
        assert edge_result.portfolio_total_return > 0
        assert no_edge_result.portfolio_total_return < 0
