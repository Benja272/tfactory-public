#!/usr/bin/env python3
"""
Strategy Validation Analysis Script

Professional script for comprehensive 5-layer validation analysis of trading strategies.
Generates detailed validation reports using real-world market data.
"""

import argparse
import importlib.util
import inspect
import json
import os
import sys
import traceback
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

# Add project root to path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, "..", "..")
sys.path.insert(0, project_root)

from src.core.backtest import Backtester
from src.core.data_fetcher import DataFetcher
from src.core.metrics import compute_lsm_metrics
from src.core.optimization import StrategyOptimizer
from src.core.result_types.backtest_results import BacktestResult
from src.core.result_types.metrics_results import LSMMetricsResult
from src.core.result_types.tester_results import LAYERS_PASSED_NOTE, ComprehensiveResults
from src.core.strategies import BreakoutStrategy, MeanReversionStrategy, MovingAverageCrossStrategy
from src.core.validation import ValidationOrchestrator
from src.preprocessing import OHLCData
from src.scripts.panel_validation import (
    DEFAULT_PANEL_ALPHA,
    MIN_PANEL_ASSETS,
    DesignLeakageError,
    PanelLayerConfigs,
    require_disjoint_design_symbols,
    run_panel_validation,
)
from src.visualization.generators.strategy_generator import StrategyReportGenerator
from src.visualization.generators.summary_generator import SummaryGenerator
from src.visualization.generators.validation_generator import ValidationReportGenerator


class ValidationConfig:
    """Configuration for validation analysis."""

    def __init__(
        self,
        symbol: str = "AAPL",
        start_date: date = date.today() - timedelta(days=1095),
        end_date: date = date.today(),
        initial_capital: float = 100000.0,
        position_size_pct: float = 0.20,
        slippage: float = 0.001,
        commission: float = 0.001,
        commission_type: str = "percentage",
        optimization_iterations: int = 100,
        permutation_tests: int = 1000,
        walkforward_windows: int = 5,
        bootstrap_samples: int = 500,
        position_sizing_tests: int = 50,
        data_splitting: Dict[str, Any] = None,
    ):
        self.symbol = symbol
        self.start_date = start_date or (date.today() - timedelta(days=1095))
        self.end_date = end_date or date.today()
        self.initial_capital = initial_capital
        self.position_size_pct = position_size_pct
        self.slippage = slippage
        self.commission = commission
        self.commission_type = commission_type

        self.optimization_iterations = optimization_iterations
        self.permutation_tests = permutation_tests
        self.walkforward_windows = walkforward_windows
        self.bootstrap_samples = bootstrap_samples
        self.position_sizing_tests = position_sizing_tests

        # Data splitting configuration - use provided or defaults
        self.data_splitting = data_splitting or {
            "insample_ratio": 0.60,  # 60% oldest data for Layers 1-2
            "oos_start_ratio": 0.60,  # Walk-forward starts at 60% point
            "minimum_oos_periods": 5,  # Ensure adequate OOS testing
        }


def get_default_strategies() -> List[Dict[str, Any]]:
    """
    Get default strategy configurations for validation.

    Each strategy owns its optimization grid, expressed in its own parameter
    units (bars, price fractions, z-scores). The script never infers units.
    """
    return [
        {
            "name": "MovingAverageCross",
            "strategy_class": MovingAverageCrossStrategy,
            "parameters": {"fast_window": 20, "slow_window": 50},
            "optimization_grid": {
                "fast_window": [5, 8, 10, 12, 15, 20],
                "slow_window": [25, 30, 40, 50, 60, 75],
            },
            "description": "Moving average crossover strategy",
            "color": "#1f77b4",
        },
        {
            "name": "BreakoutStrategy",
            "strategy_class": BreakoutStrategy,
            "parameters": {"lookback_window": 20, "breakout_threshold": 1.0},
            "optimization_grid": {
                "lookback_window": [10, 15, 20, 25, 30, 40],
                "breakout_threshold": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],  # multiples of rolling volatility
            },
            "description": "Price breakout strategy",
            "color": "#ff7f0e",
        },
        {
            "name": "MeanReversion",
            "strategy_class": MeanReversionStrategy,
            "parameters": {"lookback_window": 20, "entry_threshold": 2.0, "exit_threshold": 1.0},
            "optimization_grid": {
                "lookback_window": [10, 15, 20, 25, 30, 40],
                "entry_threshold": [1.5, 2.0, 2.5, 3.0],  # z-score; must exceed every exit_threshold
                "exit_threshold": [0.25, 0.5, 0.75, 1.0],  # z-score
            },
            "description": "Mean reversion strategy",
            "color": "#2ca02c",
        },
    ]


def fetch_market_data(symbol: str, start_date: date, end_date: date):
    """Fetch real market data for validation analysis using cached data when possible."""
    print(f"📊 Fetching market data for {symbol}")
    print(f"   📅 Period: {start_date} to {end_date}")

    data_fetcher = DataFetcher()

    try:
        # Use cached data when available for faster loading
        ohlc_data = data_fetcher.get_historical(
            symbol=symbol, start=start_date, end=end_date, return_ohlc_data=True, log_space=True
        )

        if len(ohlc_data) == 0:
            raise ValueError(f"No data available for {symbol} in the specified period")

        price_data = ohlc_data.to_price_space()

        print(f"   ✅ Fetched {len(ohlc_data)} trading days")
        print(f"   📈 Price range: ${price_data.data['Close'].min():.2f} - ${price_data.data['Close'].max():.2f}")
        print(
            f"   💾 Using {'cached' if hasattr(data_fetcher, '_cache_hit') else 'fresh'} data for optimal performance"
        )

        return ohlc_data, price_data.data

    except Exception as e:
        print(f"   ❌ Data fetching failed: {e}")
        raise


# Create a combined result that maintains professional validation compatibility
# This preserves the mathematical rigor of individual trade analysis
class _CombinedBacktestResult:
    def __init__(self, matrix_result, trade_analysis):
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


def run_optimized_backtest(strategy_class, best_params, ohlc_data, validation_config: ValidationConfig):
    """Run backtest using optimal parameters from validation."""

    backtester = Backtester(
        initial_capital=validation_config.initial_capital,
        estimated_trade_size_pct=validation_config.position_size_pct,
        slippage=validation_config.slippage,
        commission=validation_config.commission,
        commission_type=validation_config.commission_type,
    )

    # Use optimal parameters from validation
    optimized_strategy = strategy_class(best_params)
    price_space_data = ohlc_data.to_price_space()
    # Pass OHLCData object directly to strategy for proper interface compatibility
    signals = optimized_strategy.generate_signals(price_space_data)
    # Ensure signals is a DataFrame (some strategies return Series)
    if isinstance(signals, pd.Series):
        signals = signals.to_frame("signals")
    log_returns = ohlc_data.compute_log_returns()

    # Run matrix backtest
    matrix_results = backtester.run_backtest(signals, log_returns)
    if isinstance(matrix_results, list):
        backtest_result = matrix_results[0]  # Get first strategy result
    else:
        backtest_result = matrix_results

    # Extract detailed trades for professional validation
    # Matrix backtesting separates fast aggregate metrics from detailed trade analysis
    detailed_trades = backtester.extract_trades([0])  # Extract trades for strategy 0
    trade_analysis = detailed_trades[0]  # Get DetailedTradeAnalysis for strategy 0

    return _CombinedBacktestResult(backtest_result, trade_analysis)


def calculate_lsm_metrics(backtest_result, comprehensive_results=None):
    """Calculate LSM metrics using optimal f from validation when available."""

    # Professional validation: use detailed trade returns for LSM calculations
    if backtest_result.num_trades > 0 and len(backtest_result.trade_returns) > 0:
        try:
            trade_returns_array = np.array(backtest_result.trade_returns)

            if len(trade_returns_array) > 0:
                # Try to extract optimal f from validation results
                optimal_f = 1.0  # Default fallback

                if (
                    comprehensive_results
                    and hasattr(comprehensive_results, "position_sizing_results")
                    and comprehensive_results.position_sizing_results
                    and hasattr(comprehensive_results.position_sizing_results, "final_optimal_f")
                ):
                    optimal_f = comprehensive_results.position_sizing_results.final_optimal_f
                    print(f"      ✅ Using optimal f from validation: {optimal_f:.4f}")
                else:
                    print("      ⚠️ Using default f=1.0 (no position sizing from validation)")

                # Calculate LSM metrics with optimal or default f
                lsm_result = compute_lsm_metrics(trade_returns_array, f=optimal_f)

                if lsm_result:
                    return lsm_result

        except Exception as e:
            print(f"      ⚠️ LSM calculation failed: {e}")

    return None


def resolve_param_grid(strategy_config: Dict[str, Any]) -> Dict[str, List]:
    """
    Return the optimization grid declared by the strategy config.

    Parameter units (bars, price fractions, z-scores) are strategy-specific, so
    a grid is never inferred from parameter names: a missing grid is an error.
    """
    param_grid = strategy_config.get("optimization_grid")
    if not param_grid:
        raise ValueError(
            f"Strategy '{strategy_config['name']}' declares no optimization_grid; "
            "add one to its config in the strategy's own parameter units"
        )
    return param_grid


def _build_walkforward_layer_config(validation_config: ValidationConfig, ohlc_data: OHLCData) -> Dict[str, Any]:
    """Build the walk-forward layer overrides from the validation config and data length."""
    # Pass walk-forward config through layer configurations instead of hardcoding
    # The ValidationOrchestrator will use default WalkForwardLayerConfig values unless overridden
    walkforward_layer_config = {
        "min_oos_size": validation_config.data_splitting.get("minimum_oos_periods", 60),
        "commission_type": validation_config.commission_type,
    }

    # Calculate walk-forward train_size and step_size based on OOS data length
    if hasattr(validation_config, "walkforward_windows") and validation_config.walkforward_windows:
        total_periods = len(ohlc_data.data)
        oos_ratio = 1.0 - validation_config.data_splitting.get("oos_start_ratio", 0.6)
        oos_periods = int(total_periods * oos_ratio)
        # Train on 50% of OOS data, step to create the requested number of windows
        train_periods = oos_periods // 2
        step_periods = max(1, (oos_periods - train_periods) // validation_config.walkforward_windows)

        walkforward_layer_config.update({"train_size": train_periods, "step_size": step_periods})

    return walkforward_layer_config


def _build_orchestrator(
    strategy_config: Dict[str, Any],
    validation_config: ValidationConfig,
    ohlc_data: OHLCData,
    param_grid: Dict[str, List],
    enable_cache: bool,
    output_dir: Path,
    strategy_name: str,
) -> ValidationOrchestrator:
    """Create the backtester, optimizer and configured ValidationOrchestrator."""
    # Create optimizer with strategy and parameter grid
    backtester = Backtester(
        initial_capital=validation_config.initial_capital,
        estimated_trade_size_pct=validation_config.position_size_pct,
        slippage=validation_config.slippage,
        commission=validation_config.commission,
        commission_type=validation_config.commission_type,
    )

    optimizer = StrategyOptimizer(
        strategy_class=strategy_config["strategy_class"], param_grid=param_grid, backtester=backtester, random_state=42
    )

    # Initialize ValidationOrchestrator with optimizer
    orchestrator = ValidationOrchestrator(
        data=ohlc_data,
        strategy_class=strategy_config["strategy_class"],
        optimizer=optimizer,
        enable_persistent_cache=enable_cache,
        random_state=42,
    )

    # Configure data boundaries using the validation config data splitting parameters
    orchestrator.configure_data_boundaries(
        insample_ratio=validation_config.data_splitting.get("insample_ratio", 0.60),
        oos_start_ratio=validation_config.data_splitting.get("oos_start_ratio", 0.60),
    )

    # Configure phase reports for individual layer analysis
    orchestrator.configure_phase_reports(enable=True, output_dir=output_dir, strategy_name=strategy_name)
    print("   📊 Phase reports configured - individual layer reports will be generated")

    return orchestrator


def _select_best_params(strategy_config: Dict[str, Any], comprehensive_results: ComprehensiveResults) -> Dict[str, Any]:
    """Pick the parameters for the strategy report: validated ones when available, else the config defaults."""
    best_params = strategy_config["parameters"]  # Default fallback

    # Extract best parameters from validation results if available
    if (
        hasattr(comprehensive_results, "in_sample_optimization")
        and comprehensive_results.in_sample_optimization is not None
        and hasattr(comprehensive_results.in_sample_optimization, "best_params")
    ):
        best_params = comprehensive_results.in_sample_optimization.best_params
        print(f"   Using optimized parameters from validation: {best_params}")
    elif hasattr(comprehensive_results, "best_parameters_used") and comprehensive_results.best_parameters_used:
        best_params = comprehensive_results.best_parameters_used
        print(f"   ✅ Using validated parameters: {best_params}")
    else:
        print(f"   ⚠️  Using default parameters (validation incomplete): {best_params}")

    return best_params


def _generate_validation_report(
    comprehensive_results: ComprehensiveResults, output_dir: Path, strategy_safe_name: str, strategy_name: str
) -> Optional[Path]:
    """Generate the validation HTML report; return its path or None when skipped or failed."""
    validation_report_path = None

    # Check if validation produced any successful results
    validation_successful = hasattr(comprehensive_results, "layers_passed") and comprehensive_results.layers_passed > 0

    if validation_successful:
        print("   📄 Generating validation report...")
        try:
            validation_generator = ValidationReportGenerator()
            validation_report_path = output_dir / f"{strategy_safe_name}_validation_report.html"

            validation_generator.generate_validation_report(
                comprehensive_results=comprehensive_results,
                output_path=validation_report_path,
                title=f"{strategy_name} - 5-Layer Validation Analysis",
            )
            print(f"   ✅ Validation report generated: {validation_report_path.name}")

        except Exception as e:
            print(f"   ❌ Validation report generation failed: {e}")
            validation_report_path = None
    else:
        print("   ⚠️  Skipping validation report - no validation layers passed")

    return validation_report_path


def _generate_strategy_report(
    backtest_result: BacktestResult,
    lsm_result: LSMMetricsResult,
    comprehensive_results: ComprehensiveResults,
    price_data: OHLCData,
    best_params: Dict[str, Any],
    output_dir: Path,
    strategy_safe_name: str,
    strategy_name: str,
) -> Optional[Path]:
    """Generate the strategy HTML report; return its path or None when skipped or failed."""
    strategy_report_path = None

    # Generate strategy report if backtest was successful
    if backtest_result.num_trades > 0:
        print("   📈 Generating strategy report...")
        try:
            strategy_generator = StrategyReportGenerator()
            strategy_report_path = output_dir / f"{strategy_safe_name}_strategy_report.html"

            # Pass comprehensive results whenever the pipeline produced them, so the
            # out-of-sample (walk-forward) diagnostic renders even when validation FAILED.
            # The OOS view is diagnostic, not a reward for passing — it matters MOST for
            # overfit strategies that look great in-sample but fail the gates.
            validation_results_to_pass = None
            if (
                comprehensive_results is not None
                and getattr(comprehensive_results, "walk_forward_test", None) is not None
            ):
                validation_results_to_pass = comprehensive_results
                layers_passed = getattr(comprehensive_results, "layers_passed", 0)
                total_layers = getattr(comprehensive_results, "total_layers", 0)
                print(
                    f"   📊 Including validation diagnostics in strategy report ({layers_passed}/{total_layers} layers passed)"
                )
                print(f"      {LAYERS_PASSED_NOTE}")

            strategy_generator.generate_strategy_report(
                backtest_result=backtest_result,
                output_path=strategy_report_path,
                ohlc_data=price_data,
                lsm_result=lsm_result,
                strategy_params=best_params,  # Use optimized parameters
                title=f"{strategy_name} - Optimized Strategy Analysis",
                comprehensive_results=validation_results_to_pass,
            )
            print(f"   ✅ Strategy report generated: {strategy_report_path.name}")

        except Exception as e:
            print(f"   ❌ Strategy report generation failed: {e}")
            strategy_report_path = None
    else:
        print("   ⚠️  Skipping strategy report - no trades generated")

    return strategy_report_path


def _print_reports_summary(validation_report_path: Optional[Path], strategy_report_path: Optional[Path]) -> None:
    """Print which reports were generated."""
    if validation_report_path or strategy_report_path:
        reports_generated = []
        if validation_report_path:
            reports_generated.append(validation_report_path.name)
        if strategy_report_path:
            reports_generated.append(strategy_report_path.name)
        print(f"   ✅ Reports generated: {', '.join(reports_generated)}")
    else:
        print("   ❌ No reports generated - validation and strategy analysis both failed")


def run_strategy_validation(
    strategy_config: Dict[str, Any],
    validation_config: ValidationConfig,
    ohlc_data,
    price_data,
    output_dir: Path,
    interactive: bool = True,
    enable_cache: bool = True,
    start_from_layer: int = 1,
) -> Dict[str, Any]:
    """Run comprehensive validation for a single strategy."""

    strategy_name = strategy_config["name"]
    print(f"\n🧪 Running 5-Layer validation for {strategy_name}")
    print("-" * 60)

    param_grid = resolve_param_grid(strategy_config)

    print("   🔧 Initializing ValidationOrchestrator for comprehensive validation...")
    print(f"   📊 Optimized parameter grid: {param_grid}")

    walkforward_layer_config = _build_walkforward_layer_config(validation_config, ohlc_data)
    orchestrator = _build_orchestrator(
        strategy_config, validation_config, ohlc_data, param_grid, enable_cache, output_dir, strategy_name
    )

    print("   🧪 Running comprehensive 5-layer validation...")
    print("       Layer 1: In-sample optimization")
    print("       Layer 2: Permutation testing")
    print("       Layer 3: Walk-forward validation")
    print("       Layer 4: Walk-forward permutation")
    print("       Layer 5: Position sizing optimization")

    # Set up progressive report path in the strategy's reports directory
    progressive_report_path = output_dir / f"progressive_validation_{strategy_name.lower().replace(' ', '_')}.html"

    # Run comprehensive validation with configurable interactive mode and progressive reporting
    comprehensive_results = orchestrator.run_comprehensive(
        include_monkey_test=False,
        interactive=interactive,  # Use the passed interactive flag
        progressive_reporting=True,  # Enable progressive HTML report generation
        progressive_report_path=str(progressive_report_path),  # Save to strategy's reports directory
        start_from_layer=start_from_layer,
        layer_2={"n_permutations": validation_config.permutation_tests},  # Permutation layer
        layer_3=walkforward_layer_config,  # Walk-forward layer
        layer_4={"n_permutations": validation_config.permutation_tests},  # WF Permutation layer
    )

    # Determine best parameters to use for backtest report
    best_params = _select_best_params(strategy_config, comprehensive_results)

    # Get optimized backtest for strategy report
    print("   📈 Running optimized backtest for strategy analysis...")
    backtest_result = run_optimized_backtest(
        strategy_config["strategy_class"], best_params, ohlc_data, validation_config
    )

    # Calculate LSM metrics using optimal f from validation when available
    print("   💰 Calculating LSM metrics...")
    lsm_result = calculate_lsm_metrics(backtest_result, comprehensive_results)

    strategy_safe_name = strategy_name.lower().replace(" ", "_").replace("-", "_")
    validation_report_path = _generate_validation_report(
        comprehensive_results, output_dir, strategy_safe_name, strategy_name
    )
    strategy_report_path = _generate_strategy_report(
        backtest_result,
        lsm_result,
        comprehensive_results,
        price_data,
        best_params,
        output_dir,
        strategy_safe_name,
        strategy_name,
    )
    _print_reports_summary(validation_report_path, strategy_report_path)

    return {
        "strategy_name": strategy_name,
        "validation_results": comprehensive_results,
        "backtest_result": backtest_result,
        "lsm_result": lsm_result,
        "validation_report_path": validation_report_path,
        "strategy_report_path": strategy_report_path,
        "deployment_ready": comprehensive_results.deployment_ready,
        "overall_score": comprehensive_results.layers_passed / comprehensive_results.total_layers
        if comprehensive_results.total_layers > 0
        else 0.0,
    }


def create_summary_report(validation_results: List[Dict[str, Any]], output_dir: Path, symbol: str):
    """Create a summary report comparing all validated strategies."""

    print("\n📊 Creating Summary Report")
    print("-" * 40)

    # Failed strategies stay in the summary so a crash is never mistaken for "not tested"
    failed_validations = [r for r in validation_results if "error" in r]
    successful_validations = [
        r
        for r in validation_results
        if "error" not in r and (r.get("validation_report_path") or r.get("strategy_report_path"))
    ]
    summarized = successful_validations + failed_validations

    if not summarized:
        print("   ⚠️  No validations to summarize")
        return

    summary_path = output_dir / "validation_summary.html"
    SummaryGenerator().generate_summary_report(summarized, summary_path, symbol=symbol)

    export_summary_json(summarized, output_dir)

    print(f"   ✅ Summary report saved: {summary_path.name}")

    deployment_ready_strategies = [r for r in successful_validations if r["deployment_ready"]]

    print("\n🎯 Deployment Readiness Summary:")
    print(f"   📊 Total Strategies Analyzed: {len(validation_results)}")
    print(f"   ✅ Successful Validations: {len(successful_validations)}")
    print(f"   🚀 Deployment Ready: {len(deployment_ready_strategies)}")

    if deployment_ready_strategies:
        print("\n   🚀 Strategies Ready for Deployment:")
        for result in sorted(deployment_ready_strategies, key=lambda x: x["overall_score"], reverse=True):
            score = result["overall_score"] * 100
            # total_return is log return, convert to simple return for display
            log_return = result["backtest_result"].total_return
            simple_return = (np.exp(log_return) - 1) * 100
            print(f"      • {result['strategy_name']}: {score:.1f}% validation score, {simple_return:.2f}% return")
    else:
        print("\n   ⚠️  No strategies passed all validation requirements")


def export_summary_json(validation_results: List[Dict[str, Any]], output_dir: Path):
    """Export summary data as JSON for further analysis."""

    summary_data = {
        "generated_on": date.today().isoformat(),
        "total_strategies": len(validation_results),
        "deployment_ready_count": len([r for r in validation_results if r["deployment_ready"]]),
        "strategies": [],
    }

    for result in validation_results:
        strategy_data = {
            "name": result["strategy_name"],
            "deployment_ready": result["deployment_ready"],
            "overall_score": result["overall_score"],
        }
        if "error" in result:
            strategy_data["robustness_rating"] = "ERROR"
            strategy_data["error"] = result["error"]
        else:
            strategy_data["total_return"] = result["backtest_result"].total_return
            strategy_data["num_trades"] = result["backtest_result"].num_trades
            strategy_data["layers_passed"] = result["validation_results"].layers_passed
            strategy_data["total_layers"] = result["validation_results"].total_layers
            strategy_data["robustness_rating"] = result["validation_results"].robustness_rating
        summary_data["strategies"].append(strategy_data)

    json_path = output_dir / "validation_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary_data, f, indent=2)


def load_custom_strategies() -> List[Dict[str, Any]]:
    """Load custom strategies from strategies/ folder structure."""
    strategies = []
    strategies_dir = Path("strategies")

    if not strategies_dir.exists():
        print("   ⚠️  No strategies/ folder found, using default strategies only")
        return strategies

    for strategy_folder in strategies_dir.iterdir():
        if not strategy_folder.is_dir():
            continue

        strategy_py_path = strategy_folder / "strategy"
        if not strategy_py_path.exists():
            continue

        # Look for Python files in strategy subfolder
        strategy_files = list(strategy_py_path.glob("*.py"))
        if not strategy_files:
            continue

        try:
            # Import the strategy module dynamically
            strategy_file = strategy_files[0]  # Take first .py file
            module_name = f"custom_strategy_{strategy_folder.name}"

            spec = importlib.util.spec_from_file_location(module_name, strategy_file)
            if spec is None or spec.loader is None:
                print(f"   ❌ Failed to load module spec for {strategy_file}")
                continue

            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)

            # Find Strategy class in module
            strategy_class = None
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if (
                    isinstance(attr, type)
                    and hasattr(attr, "__bases__")
                    and any("Strategy" in str(base) for base in attr.__bases__)
                ):
                    strategy_class = attr
                    break

            if strategy_class is None:
                print(f"   ⚠️  No Strategy class found in {strategy_file}")
                continue

            # Load strategy configuration if exists
            config_path = strategy_folder / "config" / "strategy_config.json"
            if config_path.exists():
                with open(config_path, "r") as f:
                    config_data = json.load(f)
            else:
                config_data = {
                    "name": strategy_folder.name.replace("_", " ").title(),
                    "parameters": {},
                    "description": f"Custom strategy from {strategy_folder.name}",
                    "color": "#17becf",
                }

            # Load validation configuration if exists (separate file)
            val_config_path = strategy_folder / "config" / "validation_config.json"
            val_config_data = {}
            if val_config_path.exists():
                with open(val_config_path, "r") as f:
                    val_config_data = json.load(f)
                print(f"   📋 Loaded validation config from {val_config_path.name}")

            # Merge: validation_config.json overrides strategy_config.json's validation_config
            merged_validation_config = config_data.get("validation_config", {})
            merged_validation_config.update(val_config_data)

            strategy_config = {
                "name": config_data.get("name", strategy_folder.name),
                "strategy_class": strategy_class,
                "parameters": config_data.get("parameters", {}),
                "description": config_data.get("description", f"Custom strategy: {strategy_folder.name}"),
                "color": config_data.get("color", "#17becf"),
                "folder": strategy_folder,
                "optimization_grid": config_data.get("optimization_grid", None),
                "validation_config": merged_validation_config,
            }

            strategies.append(strategy_config)
            print(f"   ✅ Loaded custom strategy: {strategy_config['name']}")

        except Exception as e:
            print(f"   ❌ Failed to load strategy from {strategy_folder}: {e}")
            continue

    return strategies


def add_custom_strategy(
    strategy_class: type, name: str, parameters: Dict[str, Any], description: str = "", color: str = "#17becf"
) -> Dict[str, Any]:
    """Helper function to add custom strategy configuration."""
    return {
        "name": name,
        "strategy_class": strategy_class,
        "parameters": parameters,
        "description": description,
        "color": color,
    }


def parse_symbols(raw: str) -> List[str]:
    """Parse `--symbols`: comma-separated, upper-cased, at least two distinct tickers."""
    symbols = [part.strip().upper() for part in raw.split(",") if part.strip()]
    if len(symbols) < MIN_PANEL_ASSETS:
        raise argparse.ArgumentTypeError(f"--symbols needs at least {MIN_PANEL_ASSETS} comma-separated symbols")
    if len(set(symbols)) != len(symbols):
        raise argparse.ArgumentTypeError(f"--symbols contains duplicates: {symbols}")
    return symbols


def parse_design_symbols(raw: str) -> List[str]:
    """Parse `--design-symbols`: comma-separated, upper-cased, at least one distinct ticker."""
    symbols = [part.strip().upper() for part in raw.split(",") if part.strip()]
    if not symbols:
        raise argparse.ArgumentTypeError("--design-symbols needs at least one symbol")
    if len(set(symbols)) != len(symbols):
        raise argparse.ArgumentTypeError(f"--design-symbols contains duplicates: {symbols}")
    return symbols


def parse_alpha(raw: str) -> float:
    """Parse `--alpha`: a finite significance level in the open interval (0, 1)."""
    try:
        alpha = float(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"--alpha must be a number, got {raw!r}") from error
    if not (np.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise argparse.ArgumentTypeError(f"--alpha must be in (0, 1), got {raw!r}")
    return alpha


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Strategy Validation Analysis")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--symbol", default="AAPL", help="Market symbol to analyze (single-asset validation)")
    target.add_argument(
        "--symbols",
        type=parse_symbols,
        help="Comma-separated universe (e.g. XOM,CVX,COP) for panel validation; "
        "needs --strategy ma|breakout|meanrev, or custom with --custom-strategy",
    )
    parser.add_argument(
        "--design-symbols",
        type=parse_design_symbols,
        help="Comma-separated symbols the strategy was designed on (e.g. XOM,COP,SLB,KMI); must be disjoint "
        "from --symbols. Declared in the panel report and JSON; panel runs only",
    )
    parser.add_argument(
        "--alpha",
        type=parse_alpha,
        help=f"Significance level of the panel Layer 2 and Layer 4 verdicts (default {DEFAULT_PANEL_ALPHA}); "
        "recorded in panel_summary.json. Panel runs only",
    )
    parser.add_argument(
        "--strategy", choices=["ma", "breakout", "meanrev", "custom", "all"], default="all", help="Strategy to validate"
    )
    parser.add_argument("--custom-strategy", help="Specific custom strategy folder name to validate")
    parser.add_argument("--days", type=int, default=1095, help="Days of historical data")
    parser.add_argument("--config", help="JSON config file path")
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Run all validation layers without asking for confirmation between layers",
    )
    parser.add_argument(
        "--start-phase",
        type=int,
        default=1,
        choices=[1, 2, 3, 4, 5, 6],
        help="Start validation from this phase (1=optimization, 2=permutation, etc.)",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Disable persistent caching, recompute all layers from scratch"
    )
    return parser


def select_strategies(strategy: str, custom_strategy: Optional[str], custom_strategies: List[Dict[str, Any]]):
    """Resolve the strategy configs a `--strategy` selection names."""
    all_strategies = get_default_strategies()
    if strategy == "all":
        return all_strategies + custom_strategies
    if strategy == "ma":
        return [s for s in all_strategies if "MovingAverage" in s["name"]]
    if strategy == "breakout":
        return [s for s in all_strategies if "Breakout" in s["name"]]
    if strategy == "meanrev":
        return [s for s in all_strategies if "MeanReversion" in s["name"]]
    if custom_strategy:
        return [s for s in custom_strategies if s.get("folder", Path()).name == custom_strategy]
    return custom_strategies


def panel_output_dir(strategy: str, custom_strategy: Optional[str], symbols: List[str]) -> Path:
    """Panel reports: `strategies/<name>/reports/panel/` for custom strategies, else `test_outputs/panel_<symbols>/`."""
    if strategy == "custom":
        return Path("strategies") / custom_strategy / "reports" / "panel"
    return Path("test_outputs") / f"panel_{'_'.join(symbols).lower()}"


def run_panel_cli(args: argparse.Namespace) -> int:
    """Fetch every symbol, then run the panel pipeline for ONE strategy."""
    if args.strategy == "all" or (args.strategy == "custom" and not args.custom_strategy):
        print(
            "❌ Panel validation runs one strategy: use --strategy ma|breakout|meanrev, or custom with --custom-strategy"
        )
        return 1
    if args.strategy == "custom" and not (Path("strategies") / args.custom_strategy).is_dir():
        print(f"❌ Custom strategy folder not found: {args.custom_strategy}")
        return 1

    if args.design_symbols is not None:
        try:
            require_disjoint_design_symbols(args.design_symbols, args.symbols)
        except DesignLeakageError as error:
            print(f"❌ {error}")
            return 1

    strategies = select_strategies(args.strategy, args.custom_strategy, load_custom_strategies())
    if len(strategies) != 1:
        print(f"❌ Expected exactly one strategy for the panel run, found {len(strategies)}")
        return 1
    strategy_config = strategies[0]
    param_grid = resolve_param_grid(strategy_config)
    alpha = DEFAULT_PANEL_ALPHA if args.alpha is None else args.alpha

    end_date = date.today()
    start_date = end_date - timedelta(days=args.days)
    print(f"📊 Panel: {', '.join(args.symbols)} | {start_date} to {end_date} | alpha {alpha} (Layers 2 and 4)")
    print("💾 Persistent cache is forced OFF for panel runs (the orchestrator refuses it with a universe)")
    markets = [fetch_market_data(symbol, start_date, end_date)[0] for symbol in args.symbols]

    output_dir = panel_output_dir(args.strategy, args.custom_strategy, args.symbols)
    run = run_panel_validation(
        markets=markets,
        strategy_class=strategy_config["strategy_class"],
        strategy_name=strategy_config["name"],
        param_grid=param_grid,
        output_dir=output_dir,
        random_state=42,
        layer_configs=PanelLayerConfigs().with_alpha(alpha),
        design_symbols=args.design_symbols,
    )
    verdicts = {layer.layer: layer.verdict or layer.status for layer in run.summary.layers}
    print(f"\n✅ Panel validation complete: {verdicts}")
    print(f"📁 {run.html_path.absolute()}")
    print(f"📁 {run.json_path.absolute()}")
    return 0


def _load_validation_config(args: argparse.Namespace) -> ValidationConfig:
    """Build the base ValidationConfig from `--config` or from `--symbol` / `--days`."""
    if args.config and Path(args.config).exists():
        with open(args.config, "r") as f:
            config_data = json.load(f)
        return ValidationConfig(**config_data)
    return ValidationConfig(
        symbol=args.symbol, start_date=date.today() - timedelta(days=args.days), end_date=date.today()
    )


def _resolve_output_dir(args: argparse.Namespace, validation_config: ValidationConfig) -> Optional[Path]:
    """Create and return the report directory for the run, or None when a custom strategy folder is missing."""
    # Determine output directory based on strategy type
    if args.strategy == "custom" and args.custom_strategy:
        # Output to specific custom strategy folder
        custom_strategy_dir = Path("strategies") / args.custom_strategy
        if custom_strategy_dir.exists():
            output_dir = custom_strategy_dir / "reports"
            output_dir.mkdir(parents=True, exist_ok=True)
        else:
            print(f"❌ Custom strategy folder not found: {args.custom_strategy}")
            return None
    else:
        # Use default test_outputs location
        output_dir = Path("test_outputs") / f"{validation_config.symbol.lower()}_validation"
        output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _strategy_validation_config(
    strategy_config: Dict[str, Any], validation_config: ValidationConfig, days: int
) -> ValidationConfig:
    """Merge a strategy's own `validation_config` over the base config (the base itself when it has none)."""
    # Use strategy-specific validation config if available
    if "validation_config" in strategy_config and strategy_config["validation_config"]:
        # Get valid ValidationConfig parameters
        valid_params = set(inspect.signature(ValidationConfig.__init__).parameters.keys()) - {"self"}

        # Filter strategy validation config to only include valid parameters
        strategy_val_config = strategy_config["validation_config"]
        filtered_config = {k: v for k, v in strategy_val_config.items() if k in valid_params}

        # Handle days_history specially to calculate start_date
        days_to_use = days  # Default to command line argument
        if "days_history" in strategy_val_config:
            # Strategy config takes precedence, unless --days was explicitly provided
            days_to_use = strategy_val_config["days_history"]
            print(f"   📅 Using days_history from strategy config: {days_to_use} days")
            # If --days was explicitly provided (not default), use it as override
            if days != 1095:  # 1095 is the default
                days_to_use = days
                print(f"   📅 Overriding with --days argument: {days} days")

        # Merge strategy validation config with default config
        config_dict = validation_config.__dict__.copy()
        config_dict.update(filtered_config)

        # Update dates based on days_to_use
        config_dict["start_date"] = date.today() - timedelta(days=days_to_use)
        config_dict["end_date"] = date.today()

        strategy_validation_config = ValidationConfig(**config_dict)
        print(f"   📋 Using custom validation config: n_permutations={strategy_validation_config.permutation_tests}")
        print(f"   📊 Data period: {strategy_validation_config.start_date} to {strategy_validation_config.end_date}")
        return strategy_validation_config
    return validation_config


def main():
    """Main function for strategy validation analysis."""

    parser = build_arg_parser()
    args = parser.parse_args()

    if args.design_symbols is not None and not args.symbols:
        parser.error("--design-symbols requires --symbols (panel validation)")
    if args.alpha is not None and not args.symbols:
        parser.error("--alpha requires --symbols (panel validation)")
    if args.symbols:
        return run_panel_cli(args)

    print("🚀 Professional Strategy Validation Analysis")
    print("=" * 70)

    validation_config = _load_validation_config(args)

    # Load custom strategies
    print("🔍 Loading custom strategies...")
    custom_strategies = load_custom_strategies()

    output_dir = _resolve_output_dir(args, validation_config)
    if output_dir is None:
        return 1

    print(f"📊 Symbol: {validation_config.symbol}")
    print(f"📅 Period: {validation_config.start_date} to {validation_config.end_date}")
    print(f"💾 Output: {output_dir}")

    ohlc_data, price_data = fetch_market_data(
        validation_config.symbol, validation_config.start_date, validation_config.end_date
    )

    strategies_to_test = select_strategies(args.strategy, args.custom_strategy, custom_strategies)
    if args.strategy == "custom" and args.custom_strategy and not strategies_to_test:
        print(f"❌ Custom strategy not found: {args.custom_strategy}")
        return 1

    print(f"\n🎯 Validating {len(strategies_to_test)} strategies")

    validation_results = []

    for strategy_config in strategies_to_test:
        try:
            strategy_validation_config = _strategy_validation_config(strategy_config, validation_config, args.days)

            result = run_strategy_validation(
                strategy_config=strategy_config,
                validation_config=strategy_validation_config,
                ohlc_data=ohlc_data,
                price_data=price_data,
                output_dir=output_dir,
                interactive=not args.non_interactive,
                enable_cache=not args.no_cache,
                start_from_layer=args.start_phase,
            )
            validation_results.append(result)

        except Exception as e:
            print(f"   ❌ Validation failed: {str(e)}")
            validation_results.append(
                {
                    "strategy_name": strategy_config["name"],
                    "error": str(e),
                    "deployment_ready": False,
                    "overall_score": 0.0,
                }
            )

    create_summary_report(validation_results, output_dir, validation_config.symbol)

    print("\n✅ Validation analysis complete!")
    print(f"📁 Reports saved to: {output_dir.absolute()}")
    print("🌐 Open validation_summary.html to view results")

    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except KeyboardInterrupt:
        print("\n👋 Analysis interrupted by user")
        exit_code = 130
    except Exception as e:
        print(f"\n💥 Unexpected error: {str(e)}")
        traceback.print_exc()
        exit_code = 1

    sys.exit(exit_code)
