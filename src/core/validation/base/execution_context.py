"""
Shared execution context for all validation layers.

This module provides the LayerExecutionContext dataclass that contains
all shared state and dependencies needed by validation layers.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from jinja2 import TemplateError

from src.core.cache import StrategyCache, StrategyFingerprint
from src.core.optimization import BaseOptimizer
from src.core.validation.base.config_classes import PortfolioValidationConfig, WalkForwardLayerConfig
from src.preprocessing import MultiMarketOHLC, OHLCData

# Failures of rendering/writing one HTML report: a missing or broken template, a bad
# value reaching it, or an unwritable path. Programming errors are not in this set, so a
# report handler built on it never hides a bug while still sparing the finished result.
REPORT_RENDER_ERRORS = (OSError, TemplateError, ValueError, KeyError)


@dataclass
class LayerExecutionContext:
    """
    Shared execution context for all validation layers.

    Contains all necessary dependencies and shared state that layers need
    to execute validation logic.
    """

    # Core data and strategy
    data: OHLCData
    strategy_class: type
    optimizer: BaseOptimizer

    # Caching infrastructure
    persistent_cache: Optional[StrategyCache] = None
    strategy_fingerprint: Optional[StrategyFingerprint] = None
    memory_cache: Optional[Dict[str, Any]] = None

    # Execution settings
    random_state: Optional[int] = None
    enable_logging: bool = True

    # The Layer 3 configuration that produced the cached walk-forward windows.
    # Layer 4 rebuilds every window's null from those caches, but the caches
    # carry neither the indicator warm-up nor the direction overrides, so the
    # instance Layer 3 ran with has to travel here. The orchestrator publishes
    # it when it executes Layer 3; None means no walk-forward has run yet.
    walk_forward_config: Optional[WalkForwardLayerConfig] = None

    # Data boundaries (from original TesterCore)
    data_boundaries: Optional[Dict[str, int]] = None

    # Backtester instances (from original TesterCore)
    backtester_insample: Optional[Any] = None  # Backtester
    backtester_oos: Optional[Any] = None  # Backtester

    # Phase report generation settings
    enable_phase_reports: bool = False
    output_dir: Optional[Path] = None
    strategy_name: Optional[str] = None

    # Portfolio panel dispatch (design §1, dispatch lock): every layer's panel
    # branch is entered ONLY when `universe is not None`. Defaults to `None`,
    # and no existing single-asset constructor sets it -- the single-asset
    # call path is byte-identical.
    universe: Optional[MultiMarketOHLC] = None
    portfolio_config: Optional[PortfolioValidationConfig] = None

    def get_memory_cache(self) -> Dict[str, Any]:
        """Get or create memory cache."""
        if self.memory_cache is None:
            self.memory_cache = {}
        return self.memory_cache

    def get_insample_data(self) -> OHLCData:
        """
        Get data for in-sample testing (Layers 1-2).

        Returns:
            OHLCData object containing only the in-sample portion (oldest data)
        """
        if self.data_boundaries is None:
            raise RuntimeError("Data boundaries not calculated. Initialize context properly.")

        boundaries = self.data_boundaries
        return self.data.slice_by_index(boundaries["insample_start"], boundaries["insample_end"])

    def get_oos_data(self) -> OHLCData:
        """
        Get data for out-of-sample testing (Layers 3-5).

        Returns:
            OHLCData object containing only the OOS portion (newer data)
        """
        if self.data_boundaries is None:
            raise RuntimeError("Data boundaries not calculated. Initialize context properly.")

        boundaries = self.data_boundaries
        return self.data.slice_by_index(boundaries["oos_start"], boundaries["oos_end"])

    def get_insample_universe(self) -> MultiMarketOHLC:
        """
        Get the declared panel universe's in-sample slice (design §3, panel
        Layer 1's dispatch lock).

        Returns:
            MultiMarketOHLC containing only the in-sample portion (oldest data)

        Raises:
            RuntimeError: If no panel universe is declared, or data boundaries
                were never calculated.
            ValueError: If the universe's calendar length disagrees with
                `data_boundaries["total_rows"]` -- the boundaries are computed
                on the representative single-asset `data` (orchestrator.py:190)
                and assume an aligned calendar across the whole universe.
        """
        if self.universe is None:
            raise RuntimeError("get_insample_universe() requires a declared panel universe (context.universe is None).")
        if self.data_boundaries is None:
            raise RuntimeError("Data boundaries not calculated. Initialize context properly.")

        boundaries = self.data_boundaries
        if len(self.universe.index) != boundaries["total_rows"]:
            raise ValueError(
                f"Universe length {len(self.universe.index)} does not match "
                f"data_boundaries['total_rows']={boundaries['total_rows']}."
            )
        return self.universe.slice_by_index(boundaries["insample_start"], boundaries["insample_end"])
