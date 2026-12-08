"""
Strategy Fingerprinting System

Generates unique fingerprints for strategy configurations based on metadata.
"""

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union

from src.core.cache.algo_registry import registered_tokens
from src.core.result_types.cache_results import DataMetadata
from src.preprocessing import MultiMarketOHLC, OHLCData

if TYPE_CHECKING:
    from src.core.validation.base.config_classes import PositionSizingLayerConfig, WalkForwardLayerConfig
    from src.simulation.permutation_scheme import PermutationScheme


@dataclass
class StrategyFingerprint:
    """Strategy fingerprint with metadata."""

    fingerprint: str
    strategy_class: str
    optimizer_id: str  # Unique identifier from optimizer
    data_metadata: DataMetadata
    config_hash: str

    @property
    def directory_name(self) -> str:
        """Get filesystem-safe directory name for this fingerprint."""
        return self.fingerprint


def extract_data_metadata(
    ohlc_data: Union[OHLCData, MultiMarketOHLC], as_of_date: Optional[str] = None
) -> DataMetadata:
    """
    Extract lightweight metadata from OHLCData (or a portfolio universe) for
    fingerprinting.

    Cache lock #2 (design §1): a ``MultiMarketOHLC`` universe emits
    ``symbol = "UNIVERSE:<sha1 of sorted symbols>@<as_of_date>"`` — structurally
    different from any single-asset symbol, so a portfolio fingerprint can
    never collide with (or be read by) the single-asset path, and vice versa.

    Args:
        ohlc_data: OHLCData object, or a MultiMarketOHLC universe
        as_of_date: Universe as-of date to embed in the symbol token. Defaults
            to the universe's last shared timestamp. Ignored for a single
            OHLCData input.

    Returns:
        DataMetadata record (NOT actual data)
    """
    if isinstance(ohlc_data, MultiMarketOHLC):
        sorted_symbols = sorted(ohlc_data.symbols)
        symbols_digest = hashlib.sha1(",".join(sorted_symbols).encode()).hexdigest()
        resolved_as_of_date = as_of_date if as_of_date is not None else ohlc_data.index[-1].strftime("%Y-%m-%d")
        return DataMetadata(
            symbol=f"UNIVERSE:{symbols_digest}@{resolved_as_of_date}",
            timeframe=ohlc_data.markets[0].timeframe,
            start_date=ohlc_data.index[0].strftime("%Y-%m-%d"),
            end_date=ohlc_data.index[-1].strftime("%Y-%m-%d"),
            n_rows=len(ohlc_data.index),
        )

    data = ohlc_data.data

    return DataMetadata(
        symbol=ohlc_data.symbol,
        timeframe=ohlc_data.timeframe,
        start_date=data.index[0].strftime("%Y-%m-%d"),
        end_date=data.index[-1].strftime("%Y-%m-%d"),
        n_rows=len(data),
    )


def generate_config_hash(
    wf_config: "WalkForwardLayerConfig",
    sizing_config: "PositionSizingLayerConfig",
    scheme: Optional["PermutationScheme"] = None,
    universe_token: Optional[str] = None,
) -> str:
    """
    Generate hash from configuration objects.

    Args:
        wf_config: Walk-forward layer configuration
        sizing_config: Position sizing layer configuration
        scheme: Portfolio permutation scheme (cache lock #2, design §1). None
            on the single-asset path — existing single-asset fingerprints are
            unchanged since this key is only added when a scheme is present.
        universe_token: The universe's own metadata symbol token (from
            ``extract_data_metadata``'s ``MultiMarketOHLC`` branch), folded in
            here too so a config-only change on the SAME universe still busts
            the cache. None on the single-asset path.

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
    if scheme is not None:
        config_dict["portfolio_scheme"] = scheme.value
    if universe_token is not None:
        config_dict["universe_token"] = universe_token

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
        f"{strategy_class}_{data_metadata.symbol}_{data_metadata.timeframe}_"
        f"{data_metadata.start_date}_{data_metadata.end_date}_"
        f"{data_metadata.n_rows}rows_opt{optimizer_id}_c{config_hash}"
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
