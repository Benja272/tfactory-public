"""
Strategy Validation Outcome Objects

Typed per-strategy outcome of the validation script: either a completed
validation (results, backtest, report paths) or the error that stopped it.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.core.result_types.backtest_results import DetailedBacktestResult
from src.core.result_types.metrics_results import LSMMetricsResult
from src.core.result_types.tester_results import ComprehensiveResults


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
    backtest_result: Optional[DetailedBacktestResult] = None
    lsm_result: Optional[LSMMetricsResult] = None
    validation_report_path: Optional[Path] = None
    strategy_report_path: Optional[Path] = None
    error: Optional[str] = None
