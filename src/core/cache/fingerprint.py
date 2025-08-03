"""
Strategy Fingerprinting System

Generates unique fingerprints for strategy configurations based on metadata.
"""

import hashlib
from typing import Dict, Any, TYPE_CHECKING
from dataclasses import dataclass

from ...preprocessing import OHLCData

if TYPE_CHECKING:
    from ..tester import WalkForwardConfig, PositionSizingConfig


@dataclass
class StrategyFingerprint:
    """Strategy fingerprint with metadata."""
    fingerprint: str
    strategy_class: str
    param_grid: Dict[str, Any]
    data_metadata: Dict[str, Any]
    config_hash: str
    
    @property
    def directory_name(self) -> str:
        """Get filesystem-safe directory name for this fingerprint."""
        return self.fingerprint


def extract_data_metadata(ohlc_data: OHLCData) -> Dict[str, Any]:
    """
    Extract lightweight metadata from OHLCData for fingerprinting.
    
    Args:
        ohlc_data: OHLCData object
        
    Returns:
        Dictionary with metadata (NOT actual data)
    """
    data = ohlc_data.data
    
    return {
        'symbol': ohlc_data.symbol,
        'timeframe': ohlc_data.timeframe,
        'start_date': data.index[0].strftime('%Y-%m-%d'),
        'end_date': data.index[-1].strftime('%Y-%m-%d'),
        'n_rows': len(data)
    }


def generate_config_hash(wf_config: "WalkForwardConfig", sizing_config: "PositionSizingConfig") -> str:
    """
    Generate hash from configuration objects.
    
    Args:
        wf_config: Walk-forward configuration
        sizing_config: Position sizing configuration
        
    Returns:
        Short hash string representing configuration
    """
    config_dict = {
        'wf_config': {
            'train_size': wf_config.train_size,
            'step_size': wf_config.step_size,
            'window_type': wf_config.window_type.value,
            'metric': wf_config.metric.value,
            'n_permutations': wf_config.n_permutations,
            'preserve_trend': wf_config.preserve_trend,
            'alpha': wf_config.alpha
        },
        'sizing_config': {
            'min_trades_for_sizing': sizing_config.min_trades_for_sizing,
            'n_clusters': sizing_config.n_clusters,
            'max_dd_threshold': sizing_config.max_dd_threshold,
            'use_car': sizing_config.use_car,
            'car_confidence': sizing_config.car_confidence,
            'ruin_threshold': sizing_config.ruin_threshold,
            'optimization_method': sizing_config.optimization_method
        }
    }
    
    # Create deterministic string representation
    config_str = str(sorted(str(config_dict).encode()))
    return hashlib.md5(config_str.encode()).hexdigest()[:6]


def generate_param_hash(param_grid: Dict[str, Any]) -> str:
    """
    Generate hash from parameter grid.
    
    Args:
        param_grid: Strategy parameter grid
        
    Returns:
        Short hash string representing parameters
    """
    param_str = str(sorted(param_grid.items()))
    return hashlib.md5(param_str.encode()).hexdigest()[:4]


def generate_strategy_fingerprint(
    strategy_class: str,
    param_grid: Dict[str, Any],
    ohlc_data: OHLCData,
    wf_config: "WalkForwardConfig",
    sizing_config: "PositionSizingConfig"
) -> StrategyFingerprint:
    """
    Generate unique fingerprint for strategy configuration.
    
    Args:
        strategy_class: Strategy class name
        param_grid: Parameter grid dictionary
        ohlc_data: OHLC data object
        wf_config: Walk-forward configuration
        sizing_config: Position sizing configuration
        
    Returns:
        StrategyFingerprint object with unique identifier
    """
    # Extract lightweight data metadata
    data_metadata = extract_data_metadata(ohlc_data)
    
    # Generate configuration hash
    config_hash = generate_config_hash(wf_config, sizing_config)
    
    # Generate parameter hash
    param_hash = generate_param_hash(param_grid)
    
    # Create readable fingerprint
    fingerprint = (
        f"{strategy_class}_{data_metadata['symbol']}_{data_metadata['timeframe']}_"
        f"{data_metadata['start_date']}_{data_metadata['end_date']}_"
        f"{data_metadata['n_rows']}rows_p{param_hash}_c{config_hash}"
    )
    
    # Ensure filesystem safety
    fingerprint = _make_filesystem_safe(fingerprint)
    
    return StrategyFingerprint(
        fingerprint=fingerprint,
        strategy_class=strategy_class,
        param_grid=param_grid,
        data_metadata=data_metadata,
        config_hash=config_hash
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
    unsafe_chars = ['/', '\\', ':', '*', '?', '"', '<', '>', '|', ' ']
    safe_fingerprint = fingerprint
    
    for char in unsafe_chars:
        safe_fingerprint = safe_fingerprint.replace(char, '_')
    
    return safe_fingerprint