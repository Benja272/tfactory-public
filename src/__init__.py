"""
Modular Algorithmic Trading Library - Phase 1

Basic infrastructure for data acquisition, preprocessing, and backtesting.
"""

from .data_fetcher import DataFetcher
from .preprocessing import (
    compute_log_returns, 
    align_signals_and_prices,
    validate_data_quality,
    fill_missing_data
)
from .backtest import Backtester

__version__ = "0.1.0"
__author__ = "Trading Factory"

# Phase 1 exports only
__all__ = [
    "DataFetcher",
    "compute_log_returns",
    "align_signals_and_prices",
    "validate_data_quality", 
    "fill_missing_data",
    "Backtester",
] 