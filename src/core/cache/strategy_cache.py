"""
Strategy Cache Engine

Main caching engine for strategy validation results.
"""

import json
import shutil
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.cache.fingerprint import StrategyFingerprint
from src.core.cache.serialization import CacheSerializer
from src.core.result_types.cache_results import (
    CachedStrategyEntry,
    CachedStrategySummary,
    CacheStats,
    PhaseCacheEntry,
)
from src.logger_instance import validation_logger


class StrategyCache:
    """Main caching engine for strategy validation results."""

    def __init__(self, cache_dir: str = "cache"):
        """
        Initialize strategy cache.

        Args:
            cache_dir: Root directory for cache storage
        """
        self.cache_dir = Path(cache_dir)
        self.strategies_dir = self.cache_dir / "strategies"
        self.index_file = self.cache_dir / "index.json"

        # Create directory structure
        self._ensure_directories()

        # Load or create cache index
        self._index = self._load_index()

    def _ensure_directories(self) -> None:
        """Create cache directory structure if it doesn't exist."""
        self.cache_dir.mkdir(exist_ok=True)
        self.strategies_dir.mkdir(exist_ok=True)

        # Create .gitignore file to ignore cache contents
        gitignore_path = self.cache_dir / ".gitignore"
        if not gitignore_path.exists():
            with open(gitignore_path, "w") as f:
                f.write("# Ignore all cache contents\n")
                f.write("strategies/\n")
                f.write("index.json\n")
                f.write("\n")
                f.write("# But keep this .gitignore\n")
                f.write("!.gitignore\n")

    def _load_index(self) -> Dict[str, Any]:
        """Load cache index or create empty one."""
        if self.index_file.exists():
            try:
                with open(self.index_file, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                # Intended fallback: the index is a rebuildable listing, so an unreadable
                # one is replaced by an empty index (logged, never silent).
                validation_logger.log_progress(f"Cache index unreadable, starting a new one: {e}")

        return {"version": "1.0.0", "created_at": datetime.now().isoformat(), "strategies": {}}

    def _save_index(self) -> None:
        """Save cache index to file."""
        self._index["last_updated"] = datetime.now().isoformat()

        with open(self.index_file, "w") as f:
            json.dump(self._index, f, indent=2, sort_keys=True)

    def get_strategy_dir(self, fingerprint: StrategyFingerprint) -> Path:
        """
        Get directory path for strategy fingerprint.

        Args:
            fingerprint: Strategy fingerprint

        Returns:
            Path to strategy cache directory
        """
        return self.strategies_dir / fingerprint.directory_name

    def save_phase_result(
        self, fingerprint: StrategyFingerprint, phase: str, result_object: Any, computation_time: Optional[float] = None
    ) -> None:
        """
        Save phase result to cache.

        Args:
            fingerprint: Strategy fingerprint
            phase: Phase identifier (e.g., 'layer_2_permutation')
            result_object: Result object to cache
            computation_time: Time taken for computation in seconds
        """
        strategy_dir = self.get_strategy_dir(fingerprint)
        strategy_dir.mkdir(exist_ok=True)

        # Save fingerprint metadata
        self._save_strategy_metadata(fingerprint, strategy_dir)

        # Prepare metadata
        metadata = {"phase": phase, "computation_time": computation_time, "cached_at": datetime.now().isoformat()}

        # Save result using serializer
        base_path = strategy_dir / phase
        CacheSerializer.save_result(result_object, base_path, metadata)

        # Update index
        self._update_index(fingerprint, phase, metadata)

        validation_logger.log_progress(f"Cached {phase} result for {fingerprint.fingerprint}")

    def load_phase_result(self, fingerprint: StrategyFingerprint, phase: str) -> Optional[Any]:
        """
        Load phase result from cache.

        Args:
            fingerprint: Strategy fingerprint
            phase: Phase identifier

        Returns:
            Cached result object or None if not found
        """
        strategy_dir = self.get_strategy_dir(fingerprint)
        base_path = strategy_dir / phase

        if not CacheSerializer.cache_exists(base_path):
            return None

        try:
            result = CacheSerializer.load_result(base_path)
            validation_logger.log_progress(f"Loaded cached {phase} result for {fingerprint.fingerprint}")
            return result
        except Exception as e:  # Intended: any unreadable cache entry degrades to a cache miss.
            validation_logger.log_progress(f"Cache load failed for {phase}: {e}")
            return None

    def has_phase_result(self, fingerprint: StrategyFingerprint, phase: str) -> bool:
        """
        Check if phase result exists in cache.

        Args:
            fingerprint: Strategy fingerprint
            phase: Phase identifier

        Returns:
            True if cached result exists
        """
        strategy_dir = self.get_strategy_dir(fingerprint)
        base_path = strategy_dir / phase

        return CacheSerializer.cache_exists(base_path)

    def get_cached_phases(self, fingerprint: StrategyFingerprint) -> List[str]:
        """
        Get list of cached phases for strategy.

        Args:
            fingerprint: Strategy fingerprint

        Returns:
            List of phase identifiers that are cached
        """
        return self._cached_phases_in(self.get_strategy_dir(fingerprint))

    @staticmethod
    def _cached_phases_in(strategy_dir: Path) -> List[str]:
        """Phases whose pickle + JSON files both exist in a strategy directory."""
        if not strategy_dir.exists():
            return []

        cached_phases = []
        for pkl_file in strategy_dir.glob("*.pkl"):
            phase = pkl_file.stem
            if CacheSerializer.cache_exists(strategy_dir / phase):
                cached_phases.append(phase)

        return cached_phases

    def get_strategy_summary(self, strategy_key: str) -> Optional[CachedStrategySummary]:
        """
        Get summary of cached strategy results.

        Args:
            strategy_key: Fingerprint string of the cached strategy

        Returns:
            Summary or None if strategy not cached
        """
        if strategy_key not in self._index["strategies"]:
            return None

        entry = self._entry_from_index(strategy_key, self._index["strategies"][strategy_key])
        return CachedStrategySummary(
            entry=entry, cached_phases=self._cached_phases_in(self.strategies_dir / strategy_key)
        )

    def clear_strategy_cache(self, strategy_key: str) -> bool:
        """
        Clear all cached results for a strategy.

        Args:
            strategy_key: Fingerprint string of the cached strategy

        Returns:
            True if cache was cleared
        """
        strategy_dir = self.strategies_dir / strategy_key

        if not strategy_dir.exists():
            return False

        # Remove all files in strategy directory
        shutil.rmtree(strategy_dir)

        # Remove from index
        if strategy_key in self._index["strategies"]:
            del self._index["strategies"][strategy_key]
            self._save_index()

        validation_logger.log_progress(f"Cleared cache for {strategy_key}")
        return True

    def list_all_strategies(self) -> List[CachedStrategyEntry]:
        """
        List all cached strategies.

        Returns:
            List of index entries
        """
        return [self._entry_from_index(key, info) for key, info in self._index["strategies"].items()]

    @staticmethod
    def _entry_from_index(strategy_key: str, info: Dict[str, Any]) -> CachedStrategyEntry:
        """Build a typed entry from its raw index.json record (an on-disk format that stays a dict)."""
        phases = {
            phase: PhaseCacheEntry(
                phase=phase_info.get("phase", phase),
                computation_time=phase_info.get("computation_time"),
                cached_at=phase_info.get("cached_at", "Unknown"),
            )
            for phase, phase_info in info.get("phases", {}).items()
        }
        return CachedStrategyEntry(
            fingerprint=strategy_key,
            strategy_class=info.get("strategy_class", "Unknown"),
            data_symbol=info.get("data_symbol", "Unknown"),
            data_timeframe=info.get("data_timeframe", "Unknown"),
            data_rows=info.get("data_rows", 0),
            first_cached=info.get("first_cached"),
            last_updated=info.get("last_updated"),
            phases=phases,
        )

    def get_cache_stats(self) -> CacheStats:
        """
        Get cache statistics.

        Returns:
            Cache statistics
        """
        total_strategies = len(self._index["strategies"])
        total_size = 0
        phase_counts = {}

        # Calculate total size and phase distribution
        if self.strategies_dir.exists():
            for strategy_dir in self.strategies_dir.iterdir():
                if strategy_dir.is_dir():
                    for file_path in strategy_dir.rglob("*"):
                        if file_path.is_file():
                            total_size += file_path.stat().st_size

                            if file_path.suffix == ".pkl":
                                phase = file_path.stem
                                phase_counts[phase] = phase_counts.get(phase, 0) + 1

        return CacheStats(
            total_strategies=total_strategies,
            total_size_bytes=total_size,
            total_size_mb=round(total_size / (1024 * 1024), 2),
            phase_distribution=phase_counts,
            cache_directory=str(self.cache_dir),
            index_version=self._index.get("version", "unknown"),
        )

    def _save_strategy_metadata(self, fingerprint: StrategyFingerprint, strategy_dir: Path) -> None:
        """Save strategy metadata files."""
        # Save fingerprint info
        fingerprint_file = strategy_dir / "fingerprint.txt"
        with open(fingerprint_file, "w") as f:
            f.write(fingerprint.fingerprint)

        # Save detailed metadata
        metadata_file = strategy_dir / "metadata.json"
        metadata = {
            "fingerprint": fingerprint.fingerprint,
            "strategy_class": fingerprint.strategy_class,
            "optimizer_id": fingerprint.optimizer_id,
            "data_metadata": asdict(fingerprint.data_metadata),
            "config_hash": fingerprint.config_hash,
            "created_at": datetime.now().isoformat(),
        }

        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2, sort_keys=True)

    def _update_index(self, fingerprint: StrategyFingerprint, phase: str, metadata: Dict[str, Any]) -> None:
        """Update cache index with new entry."""
        strategy_key = fingerprint.fingerprint

        if strategy_key not in self._index["strategies"]:
            self._index["strategies"][strategy_key] = {
                "strategy_class": fingerprint.strategy_class,
                "data_symbol": fingerprint.data_metadata.symbol,
                "data_timeframe": fingerprint.data_metadata.timeframe,
                "data_rows": fingerprint.data_metadata.n_rows,
                "first_cached": datetime.now().isoformat(),
                "phases": {},
            }

        # Update phase information
        self._index["strategies"][strategy_key]["phases"][phase] = metadata
        self._index["strategies"][strategy_key]["last_updated"] = datetime.now().isoformat()

        # Save updated index
        self._save_index()
