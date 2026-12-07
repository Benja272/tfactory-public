"""
Interactive Visualization Module for Trading Factory

This module provides interactive charts and dashboards for strategy analysis,
validation results, and performance visualization using Plotly and Jinja2 templates.

The module is organized into:
- charts: Chart creation modules (MetricsCharts, RegimeCharts)
- core: Core chart factory and static export utilities
- generators: Jinja2-based HTML report generators
- templates: HTML templates for reports
- static: CSS and assets
"""

# Core chart creation
from src.visualization.charts.metrics_charts import MetricsCharts
from src.visualization.charts.regime_charts import RegimeCharts
from src.visualization.core.chart_factory import ChartFactory, ChartType

# Static export utilities (PNG/PDF only)
from src.visualization.core.export_utils import export_to_pdf, export_to_png

# Template-based HTML generators
from src.visualization.generators import BaseGenerator, StrategyReportGenerator

__all__ = [
    # Chart creation
    "ChartFactory",
    "ChartType",
    "MetricsCharts",
    "RegimeCharts",
    # Static exports
    "export_to_png",
    "export_to_pdf",
    # HTML generators
    "BaseGenerator",
    "StrategyReportGenerator",
]
