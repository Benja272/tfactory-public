"""
Strategy Fingerprinting System

Generates unique fingerprints for strategy configurations based on metadata.
"""

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Union

from src.core.cache.algo_registry import registered_tokens
from src.preprocessing import OHLCData

if TYPE_CHECKING:
    from src.core.validation.base.config_classes import PositionSizingLayerConfig, WalkForwardLayerConfig


@dataclass
class StrategyFingerprint:
    """Strategy fingerprint with metadata."""

    fingerprint: str
    strategy_class: str
    optimizer_id: str  # Unique identifier from optimizer
    data_metadata: Dict[str, Union[str, int]]
    config_hash: str

    @property
    def directory_name(self) -> str:
        """Get filesystem-safe directory name for this fingerprint."""
        return self.fingerprint


def extract_data_metadata(ohlc_data: OHLCData) -> Dict[str, Union[str, int]]:
    """
    Extract lightweight metadata from OHLCData for fingerprinting.

    Args:
        ohlc_data: OHLCData object

    Returns:
        Dictionary with metadata (NOT actual data)
    """
    data = ohlc_data.data

    return {
        "symbol": ohlc_data.symbol,
        "timeframe": ohlc_data.timeframe,
        "start_date": data.index[0].strftime("%Y-%m-%d"),
        "end_date": data.index[-1].strftime("%Y-%m-%d"),
        "n_rows": len(data),
    }


def generate_config_hash(wf_config: "WalkForwardLayerConfig", sizing_config: "PositionSizingLayerConfig") -> str:
    """
    Generate hash from configuration objects.

    Args:
        wf_config: Walk-forward layer configuration
        sizing_config: Position sizing layer configuration

    Returns:
        Short hash string representing configuration
    """
    config_dict = {
        # Bump when a cached statistic's algorithm changes so stale fingerprints
        # miss cleanly. v2: per-path max drawdown (was concatenated-path cummax).
        "drawdown_algo_version": 2,
        # D3: every registered algo token (name -> version), e.g. execution_contract
        # -> contract_a_v1 (P1). A phase bumps its own token's version by calling
        # register_algo_token(...) from a module it owns — never by editing this
        # file. A missing/older registration only causes an extra cache MISS.
        "algo_tokens": tuple((token.name, token.version) for token in registered_tokens()),
        "wf_config": {
            "train_size": wf_config.train_size,
            "step_size": wf_config.step_size,
            "window_type": wf_config.window_type.value,
            "metric": wf_config.metric.value,
            "alpha": wf_config.alpha,
            "oos_start_ratio": wf_config.oos_start_ratio,
            "minimum_oos_periods": wf_config.minimum_oos_periods,
        },
        "sizing_config": {
            "min_trades_for_sizing": sizing_config.min_trades_for_sizing,
            "n_clusters": sizing_config.n_clusters,
            "max_dd_threshold": sizing_config.max_dd_threshold,
            "use_car": sizing_config.use_car,
            "car_confidence": sizing_config.car_confidence,
            "ruin_threshold": sizing_config.ruin_threshold,
            "optimization_method": sizing_config.optimization_method,
        },
    }

    # Create deterministic string representation
    config_str = str(sorted(str(config_dict).encode()))
    return hashlib.md5(config_str.encode()).hexdigest()[:6]


# generate_param_hash function removed - now using optimizer_id directly


def generate_strategy_fingerprint(
    strategy_class: str,
    optimizer_id: str,
    ohlc_data: OHLCData,
    wf_config: "WalkForwardLayerConfig",
    sizing_config: "PositionSizingLayerConfig",
) -> StrategyFingerprint:
    """
    Generate unique fingerprint for strategy configuration.

    Args:
        strategy_class: Strategy class name
        optimizer_id: Unique identifier from optimizer (includes param grid)
        ohlc_data: OHLC data object
        wf_config: Walk-forward layer configuration
        sizing_config: Position sizing layer configuration

    Returns:
        StrategyFingerprint object with unique identifier
    """
    # Extract lightweight data metadata
    data_metadata = extract_data_metadata(ohlc_data)

    # Generate configuration hash
    config_hash = generate_config_hash(wf_config, sizing_config)

    # Create readable fingerprint using optimizer_id (which already includes param info)
    fingerprint = (
        f"{strategy_class}_{data_metadata['symbol']}_{data_metadata['timeframe']}_"
        f"{data_metadata['start_date']}_{data_metadata['end_date']}_"
        f"{data_metadata['n_rows']}rows_opt{optimizer_id}_c{config_hash}"
    )

    # Ensure filesystem safety
    fingerprint = _make_filesystem_safe(fingerprint)

    return StrategyFingerprint(
        fingerprint=fingerprint,
        strategy_class=strategy_class,
        optimizer_id=optimizer_id,
        data_metadata=data_metadata,
        config_hash=config_hash,
    )


def _make_filesystem_safe(fingerprint: str) -> str:
    """
    Ensure fingerprint is safe for filesystem use.

    Args:
        fingerprint: Original fingerprint string

    Returns:
        Filesystem-safe fingerprint
    """
    # Replace unsafe characters
    unsafe_chars = ["/", "\\", ":", "*", "?", '"', "<", ">", "|", " "]
    safe_fingerprint = fingerprint

    for char in unsafe_chars:
        safe_fingerprint = safe_fingerprint.replace(char, "_")

    return safe_fingerprint
