"""
Phase 1: In-Sample Optimization Report Generator

Generates detailed HTML reports for Phase 1 optimization results including:
- Parameter optimization surface plots and heatmaps
- Optimization convergence analysis
- Parameter sensitivity analysis
- Best parameter backtest with trades
- Asset price chart with trade signals
"""

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

import numpy as np
import pandas as pd

from src.visualization.core.chart_factory import ChartFactory, ChartType
from src.visualization.generators.phase_generators.base_phase_generator import BasePhaseGenerator

if TYPE_CHECKING:
    from src.core.result_types.optimization_results import OptimizationResult
    from src.preprocessing import OHLCData


class OptimizationReportGenerator(BasePhaseGenerator):
    """
    Generate Phase 1 In-Sample Optimization detailed reports.

    Creates comprehensive analysis of parameter optimization process including
    visual exploration of parameter spaces, convergence analysis, and
    detailed backtest results using the optimal parameters found.
    """

    def __init__(self, template_dir: Optional[str] = None):
        """Initialize optimization report generator."""
        super().__init__(template_dir)
        self.phase_number = 1
        self.phase_name = "In-Sample Optimization"

    def generate_phase_report(
        self,
        optimization_result: "OptimizationResult",
        output_path: Union[str, Path],
        strategy_info: Dict[str, Any],
        ohlc_data: Optional["OHLCData"] = None,
        title: Optional[str] = None,
        adaptive_min_trades: Optional[int] = None,
        best_n_trades: Optional[int] = None,
        **kwargs,
    ) -> Path:
        """
        Generate Phase 1 optimization detailed report.

        Parameters
        ----------
        optimization_result : OptimizationResult
            Results from Phase 1 optimization
        output_path : str or Path
            Output file path for HTML report
        strategy_info : Dict[str, Any]
            Information about the strategy being optimized
        ohlc_data : OHLCData, optional
            Original OHLC data for price charts
        title : str, optional
            Custom report title
        adaptive_min_trades : int, optional
            Adaptive minimum-trades threshold used to filter parameter
            combinations during Phase 1 optimization. Used to explain why
            best_metric_value may be non-finite (all combinations filtered).
        best_n_trades : int, optional
            Number of trades produced by the best-performing parameter set.
        **kwargs
            Additional parameters

        Returns
        -------
        Path
            Path to generated HTML report
        """
        if title is None:
            strategy_name = strategy_info.get("name", "Strategy")
            title = f"{strategy_name} - Phase 1: In-Sample Optimization"

        # Build template context
        context = self.get_phase_template_context(optimization_result, strategy_info, title)

        # Add optimization-specific data
        context.update(
            {
                "optimization_summary": self._create_optimization_summary(
                    optimization_result, strategy_info, adaptive_min_trades, best_n_trades
                ),
                "best_parameters": self._format_best_parameters(optimization_result.best_params),
                "optimization_charts": self._create_optimization_charts(optimization_result),
                "backtest_analysis": self._create_backtest_analysis(optimization_result),
                "convergence_analysis": self._create_convergence_analysis(optimization_result),
                "parameter_sensitivity": self._create_parameter_sensitivity(optimization_result),
                "signal_legend": strategy_info.get("signal_legend", {}),
                "allow_long": strategy_info.get("allow_long", True),
                "allow_short": strategy_info.get("allow_short", False),
                "deflation_panel": self._create_deflation_panel(optimization_result),
            }
        )

        # Add price chart if OHLC data and best signals available
        if ohlc_data and optimization_result.best_signals is not None:
            context["price_chart_with_trades"] = self._create_price_chart_from_signals(
                optimization_result.best_signals, optimization_result.best_strategy_returns, ohlc_data
            )

            # Add equity curve from best strategy returns if available
            if optimization_result.best_strategy_returns is not None:
                context["equity_chart_optimized"] = self._create_equity_chart_from_returns(
                    optimization_result.best_strategy_returns
                )

        # Generate report using optimization template
        return self.generate_report("optimization_report.html", output_path, context)

    def _resolve_optimization_method_label(self, strategy_info: Dict[str, Any]) -> str:
        """
        Derive a human-readable optimizer method label without hardcoding a
        specific optimizer name.

        OptimizationLayer._generate_phase_report sets strategy_info['description']
        to f"Phase 1 optimization using {context.optimizer.__class__.__name__}"
        (e.g. "Phase 1 optimization using HybridBayesianOptimizer"). We parse the
        real optimizer class name out of that description rather than assuming
        which optimizer implementation was used.
        """
        description = strategy_info.get("description") or ""
        match = re.search(r"using\s+([A-Za-z0-9_]+)", description)
        if match:
            class_name = match.group(1)
            # Insert spaces between camelCase words: HybridBayesianOptimizer -> Hybrid Bayesian Optimizer
            return re.sub(r"(?<!^)(?=[A-Z])", " ", class_name).strip()
        return description or "Optimization method not available"

    def _create_optimization_summary(
        self,
        result: "OptimizationResult",
        strategy_info: Dict[str, Any],
        adaptive_min_trades: Optional[int] = None,
        best_n_trades: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Create optimization summary statistics.

        best_metric_value can be -inf when every parameter combination was
        filtered by the adaptive min-trades gate (n_filtered_by_min_trades ==
        n_evaluations). In that case the raw value must never be shown to the
        user — display an explicit "Not measurable" state with a caption
        explaining why, instead of leaking "-inf".
        """
        best_metric_finite = np.isfinite(result.best_metric_value)
        n_filtered = result.n_filtered_by_min_trades
        metric_label = result.objective_metric.replace("_", " ").title()

        if not best_metric_finite:
            # n_filtered only explains the non-finite result when it actually filtered
            # something (0 < n_filtered <= n_evaluations). n_filtered == 0 means the
            # min-trades gate is NOT the reason (e.g. no evaluation ever succeeded) —
            # blaming the gate in that case would be an inaccurate caption.
            if adaptive_min_trades is not None and n_filtered >= result.n_evaluations:
                not_measurable_caption = (
                    f"All {result.n_evaluations} parameter combinations produced fewer than "
                    f"{adaptive_min_trades} in-sample trades (adaptive minimum for this period). "
                    f"{metric_label} cannot be reliably computed."
                )
            elif adaptive_min_trades is not None and 0 < n_filtered < result.n_evaluations:
                not_measurable_caption = (
                    f"{n_filtered} of {result.n_evaluations} parameter combinations produced fewer than "
                    f"{adaptive_min_trades} in-sample trades (adaptive minimum for this period); "
                    f"none of the remaining combinations produced a measurable {metric_label}."
                )
            else:
                not_measurable_caption = (
                    f"{metric_label} could not be reliably computed for any of the "
                    f"{result.n_evaluations} parameter combinations evaluated."
                )
            threshold_caption = None
            overall_status_icon = "⚠️"
            overall_status_class = "neutral"
            overall_status_label = "Not Measurable"
        else:
            not_measurable_caption = None
            if adaptive_min_trades is not None:
                threshold_caption = (
                    f"{adaptive_min_trades}-trade minimum; {n_filtered} of {result.n_evaluations} combinations filtered"
                )
            elif n_filtered > 0:
                threshold_caption = f"{n_filtered} of {result.n_evaluations} combinations filtered by min-trades gate"
            else:
                threshold_caption = None

            # Surface the best combination's trade count alongside the threshold
            # context (best_n_trades is threaded through generate_phase_report but
            # was previously computed and never rendered).
            if best_n_trades is not None:
                if threshold_caption is not None:
                    threshold_caption = f"{threshold_caption} (best combination: {best_n_trades} trades)"
                else:
                    threshold_caption = f"Best combination: {best_n_trades} trades"

            if result.optimization_success:
                overall_status_icon = "✅"
                overall_status_class = "positive"
                overall_status_label = "Success"
            else:
                overall_status_icon = "❌"
                overall_status_class = "negative"
                overall_status_label = "Failed"

        summary = {
            "optimization_success": result.optimization_success,
            "n_evaluations": result.n_evaluations,
            "objective_metric": result.objective_metric,
            "best_metric_value": result.best_metric_value,
            "best_metric_finite": bool(best_metric_finite),
            "best_metric_display": f"{result.best_metric_value:.4f}" if best_metric_finite else "Not measurable",
            "optimization_method": self._resolve_optimization_method_label(strategy_info),
            "n_filtered_by_min_trades": n_filtered,
            "adaptive_min_trades": adaptive_min_trades,
            "best_n_trades": best_n_trades,
            "not_measurable_caption": not_measurable_caption,
            "threshold_caption": threshold_caption,
            "overall_status_icon": overall_status_icon,
            "overall_status_class": overall_status_class,
            "overall_status_label": overall_status_label,
        }

        # Add error information if optimization failed
        if not result.optimization_success and result.error:
            summary["error_message"] = result.error

        return summary

    def _create_deflation_panel(self, result: "OptimizationResult") -> Dict[str, Any]:
        """P10 deflation triplet (VT6/RS5): raw Sharpe next to its DSR and measured N_eff.

        `result.deflated_sharpe`/`min_btl`/`participation_ratio` are REPORTING ONLY
        (D9/D5) and are `None` whenever the underlying study could not run (too few
        trades, a degenerate correlation matrix, a non-positive variance factor).
        The renderer surfaces that absence explicitly rather than inventing a 0.0 or
        skipping the section silently — a reader must be able to tell "not computed"
        from "computed and zero".
        """
        deflated = result.deflated_sharpe
        min_btl = result.min_btl
        participation = result.participation_ratio

        panel: Dict[str, Any] = {
            "deflated_sharpe_available": deflated is not None,
            "min_btl_available": min_btl is not None,
            "participation_ratio_available": participation is not None,
        }

        if deflated is not None:
            panel.update(
                {
                    "sr_hat_fmt": f"{deflated.sr_hat:.4f}",
                    "dsr_fmt": f"{deflated.dsr:.4f}",
                    "sr0_fmt": f"{deflated.sr0:.4f}",
                    "expected_max_sr_fmt": f"{deflated.expected_max_sr:.4f}",
                    "skew_fmt": f"{deflated.skew:.4f}",
                    "kurtosis_raw_fmt": f"{deflated.kurtosis_raw:.4f}",
                    "n_trials": deflated.n_trials,
                    "n_periods": deflated.n_periods,
                }
            )

        if participation is not None:
            panel.update(
                {
                    "n_eff_fmt": f"{participation.n_eff:.2f}",
                    "n_measured": participation.n_measured,
                    "avg_pairwise_correlation_fmt": f"{participation.avg_pairwise_correlation:.4f}",
                }
            )

        if min_btl is not None:
            panel.update(
                {
                    "min_btl_years_fmt": f"{min_btl.min_btl_years:.4f}",
                    "upper_bound_years_fmt": f"{min_btl.upper_bound_years:.4f}",
                    "sr_target_fmt": f"{min_btl.sr_target:.4f}",
                }
            )

        return panel

    def _format_best_parameters(self, params: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Format best parameters for display."""
        formatted = {}
        for param, value in params.items():
            formatted[param] = {
                "value": value,
                "display_value": f"{value:.4f}" if isinstance(value, float) else str(value),
                "parameter_name": param.replace("_", " ").title(),
            }
        return formatted

    def _create_optimization_charts(self, result: "OptimizationResult") -> Dict[str, str]:
        """Create optimization-specific charts."""
        charts = {}

        # For now, create placeholder charts - these would be enhanced with actual optimization data
        # In a real implementation, we'd extract iteration data from the HybridBayesianOptimizer

        # Placeholder for parameter optimization surface (would need 2D parameter data)
        charts["parameter_surface"] = self._create_placeholder_chart("Parameter Optimization Surface")

        # Placeholder for optimization convergence (would need iteration history)
        charts["convergence_plot"] = self._create_placeholder_chart("Optimization Convergence")

        # Placeholder for parameter correlation (would need parameter sweep data)
        charts["parameter_correlation"] = self._create_placeholder_chart("Parameter Correlation Matrix")

        return charts

    def _create_backtest_analysis(self, result: "OptimizationResult") -> Dict[str, Any]:
        """Create backtest analysis from optimization result."""
        if (
            result.best_signals is None
            or result.best_strategy_returns is None
            or (hasattr(result.best_signals, "empty") and result.best_signals.empty)
            or (hasattr(result.best_strategy_returns, "empty") and result.best_strategy_returns.empty)
        ):
            return {"available": False}

        analysis = {
            "available": True,
            "equity_chart": self._create_equity_chart_from_returns(result.best_strategy_returns),
            "performance_metrics": self._extract_performance_metrics_from_signals(result),
            "note": "Analysis generated from optimization signals and returns",
        }

        return analysis

    def _create_convergence_analysis(self, result: "OptimizationResult") -> Dict[str, Any]:
        """Create convergence analysis section.

        Note: when best_metric_value is non-finite (-inf), the optimization
        loop may still have "succeeded" (no exception), but the objective was
        never actually measurable. In that case the status must show a
        neutral/warning state, not a misleading green "Achieved".
        """
        final_objective_finite = np.isfinite(result.best_metric_value)

        if not final_objective_finite:
            status_label = "Not Measurable"
            status_class = "neutral"
        elif result.optimization_success:
            status_label = "Achieved"
            status_class = "positive"
        else:
            status_label = "Failed"
            status_class = "negative"

        return {
            "total_evaluations": result.n_evaluations,
            "convergence_achieved": result.optimization_success,
            "final_objective_value": result.best_metric_value,
            "final_objective_finite": bool(final_objective_finite),
            "final_objective_display": (
                f"{result.best_metric_value:.6f}" if final_objective_finite else "Not measurable"
            ),
            "status_label": status_label,
            "status_class": status_class,
        }

    def _create_parameter_sensitivity(self, result: "OptimizationResult") -> Dict[str, Any]:
        """Create parameter sensitivity analysis."""
        # Placeholder - would analyze how sensitive performance is to parameter changes
        return {
            "analysis_available": False,
            "note": "Parameter sensitivity analysis would be implemented with optimization history data",
        }

    def _extract_performance_metrics_from_signals(self, result: "OptimizationResult") -> Dict[str, Any]:
        """Extract performance metrics from optimization results.

        Note: best_strategy_returns are LOG RETURNS. Convert to simple returns for display.
        """
        if (
            result.best_strategy_returns is None
            or result.best_signals is None
            or (hasattr(result.best_strategy_returns, "empty") and result.best_strategy_returns.empty)
            or (hasattr(result.best_signals, "empty") and result.best_signals.empty)
        ):
            return {}

        # Use the pre-filtered strategy returns directly from optimization (log returns)
        strategy_returns = result.best_strategy_returns.dropna()
        signals = result.best_signals

        if len(strategy_returns) == 0:
            return {}

        # Total return: sum of log returns, convert to simple return
        total_log_return = strategy_returns.sum()
        total_return = np.exp(total_log_return) - 1  # Convert to simple return

        num_signals = len([s for s in signals if s != 0])

        # Only consider non-zero strategy returns for win rate calculation
        non_zero_returns = strategy_returns[strategy_returns != 0]
        winning_returns = non_zero_returns[non_zero_returns > 0]

        # Convert individual returns from log to simple for display
        avg_log = non_zero_returns.mean() if len(non_zero_returns) > 0 else 0.0
        best_log = non_zero_returns.max() if len(non_zero_returns) > 0 else 0.0
        worst_log = non_zero_returns.min() if len(non_zero_returns) > 0 else 0.0

        metrics = {
            "total_return": total_return,
            "num_signals": num_signals,
            "winning_periods": len(winning_returns),
            "win_rate": len(winning_returns) / len(non_zero_returns) if len(non_zero_returns) > 0 else 0.0,
            "average_return": np.exp(avg_log) - 1 if avg_log != 0 else 0.0,
            "best_return": np.exp(best_log) - 1 if best_log != 0 else 0.0,
            "worst_return": np.exp(worst_log) - 1 if worst_log != 0 else 0.0,
        }

        return self._format_phase_metrics(metrics)

    def _create_price_chart_from_signals(
        self, best_signals: pd.Series, best_strategy_returns: Optional[pd.Series], ohlc_data: "OHLCData"
    ) -> str:
        """Create price chart with signal triangles (green=buy, red=sell)."""
        # Get in-sample data only (same period as signals)
        insample_data_length = len(best_signals)
        insample_ohlc = ohlc_data.slice_by_index(0, insample_data_length)

        # Convert to price space for chart
        price_ohlc = insample_ohlc.to_price_space()
        close_prices = price_ohlc.data["Close"]

        # Extract buy and sell timestamps from signals
        buy_timestamps = []
        sell_timestamps = []

        for date, signal in best_signals.items():
            if signal == 1:  # Buy signal
                buy_timestamps.append(date)
            elif signal == -1:  # Sell signal
                sell_timestamps.append(date)

        # Use ChartFactory to create candlestick chart with signal overlays
        figure = ChartFactory.create_price_chart_with_trades(
            price_data=close_prices,
            buy_timestamps=buy_timestamps,
            sell_timestamps=sell_timestamps,
            title="Asset Price with Optimized Strategy Signals (In-Sample)",
            chart_type=ChartType.CANDLESTICK,
            ohlc_data=price_ohlc.data[["Open", "High", "Low", "Close"]],
        )
        return self.serialize_chart(figure)

    def _create_equity_chart_from_returns(
        self,
        strategy_returns: pd.Series,
    ) -> str:
        """
        Create equity curve from pre-filtered strategy returns.

        Note: strategy_returns are LOG RETURNS (signal * log_return).
        For log returns, cumulative equity = exp(cumsum(log_returns)).
        """
        # Filter NaN values
        returns = strategy_returns.fillna(0.0)

        # For log returns: cumulative sum then exp() to get equity multiplier
        cumulative_log = returns.cumsum()
        equity_multiplier = np.exp(cumulative_log)

        # Create equity curve series (as percentage return from 1.0)
        # equity_multiplier of 1.02 means 2% total return
        equity_series = pd.Series(equity_multiplier, index=strategy_returns.index)

        # Create equity chart
        figure = ChartFactory.create_line_chart(
            equity_series, title="Equity Curve - Optimized Strategy (In-Sample)", y_label="Cumulative Return"
        )
        return self.serialize_chart(figure)

    def _create_placeholder_chart(self, title: str) -> str:
        """Create placeholder chart for features not yet implemented."""
        # Create simple placeholder chart
        dummy_data = pd.Series([0, 1, 0], index=pd.date_range("2024-01-01", periods=3))
        figure = ChartFactory.create_line_chart(dummy_data, title=f"{title} (Coming Soon)", y_label="Value")
        return self.serialize_chart(figure)
