"""
Strategy Validation Outcome Objects

Typed per-strategy outcome of the validation script: either a completed
validation (results, backtest, report paths) or the error that stopped it.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.core.result_types.backtest_results import BacktestResult, DetailedTradeAnalysis
from src.core.result_types.metrics_results import LSMMetricsResult
from src.core.result_types.tester_results import ComprehensiveResults


class CombinedBacktestResult:
    """Matrix aggregate metrics joined with the detailed trade analysis of one strategy.

    Keeps the individual-trade rigor of the professional validation while exposing
    the aggregate fields (costs, total return) the report generators read.
    """

    def __init__(self, matrix_result: BacktestResult, trade_analysis: DetailedTradeAnalysis):
        # Matrix aggregate metrics (fast)
        self.total_return = matrix_result.total_return
        self.total_commission_costs = matrix_result.total_commission_costs
        self.total_slippage_costs = matrix_result.total_slippage_costs
        self.commission_cost_per_trade_pct = matrix_result.commission_cost_per_trade_pct
        self.slippage_cost_per_trade = matrix_result.slippage_cost_per_trade
        self.commission_type = matrix_result.commission_type
        self.net_return_after_costs = matrix_result.net_return_after_costs
        self.total_costs = matrix_result.total_costs

        # Detailed trade analysis (professional validation)
        self.num_trades = trade_analysis.num_trades
        self.trade_returns = trade_analysis.trade_returns  # Individual trade returns
        self.trades = trade_analysis.trades  # Individual Trade objects
        self.cumulative_returns = trade_analysis.cumulative_returns

        # LSM compatibility - use detailed trade returns for position sizing
        self.pl_array = trade_analysis.trade_returns  # Professional: actual trade returns, not simplified

        # Professional validation properties
        self.winning_trades = trade_analysis.winning_trades
        self.losing_trades = trade_analysis.losing_trades
        self.win_rate = trade_analysis.win_rate
        self.average_trade_return = trade_analysis.average_trade_return
        self.best_trade_return = trade_analysis.best_trade_return
        self.worst_trade_return = trade_analysis.worst_trade_return


@dataclass(frozen=True)
class StrategyValidationOutcome:
    """Outcome of validating one strategy.

    ``error`` is set only when the validation crashed; the result fields are then None
    so a crash is never mistaken for a strategy that was not tested.
    """

    strategy_name: str
    deployment_ready: bool
    overall_score: float
    validation_results: Optional[ComprehensiveResults] = None
    backtest_result: Optional[CombinedBacktestResult] = None
    lsm_result: Optional[LSMMetricsResult] = None
    validation_report_path: Optional[Path] = None
    strategy_report_path: Optional[Path] = None
    error: Optional[str] = None
