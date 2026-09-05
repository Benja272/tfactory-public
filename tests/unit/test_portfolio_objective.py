"""Portfolio-wide min-trades gate (DG22) via PanelObjective, and the SE4
synthetic-fixture phase gate.

Ground truth: `specs/validation-decision-gates/spec.md` (DG22),
`specs/scanner-strategy-execution/spec.md` (SE4), design.md §4 and
Contradiction C3.
"""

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


class TestKnownEdgeAndKnownNoEdgeSeparate:
    """Slice 2 phase gate (tasks.md 2.28): both fixtures run end-to-end
    through run_portfolio_backtest + PanelObjective; the known-edge fixture's
    pooled total return is clearly positive, the known-no-edge fixture's is
    clearly negative. The FORMAL statistical verdict is DG21/Slice 3's job --
    this is the execution-seam smoke test the phase gate calls for.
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
