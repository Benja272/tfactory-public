"""
Cache Result Objects

Typed records for the persistent strategy cache: data metadata used in
fingerprints, index entries, statistics, and the outcomes of cleanup,
integrity validation, and repair operations.

Mappings keyed by data values (phase name -> count, age bucket -> count) stay
dictionaries; every record with fixed field names is a frozen dataclass.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class DataMetadata:
    """Lightweight description of the data a fingerprint was built from (NOT the data itself)."""

    symbol: str
    timeframe: str
    start_date: str
    end_date: str
    n_rows: int


@dataclass(frozen=True)
class PhaseCacheEntry:
    """Index record of one cached validation phase."""

    phase: str
    computation_time: Optional[float]
    cached_at: str


@dataclass(frozen=True)
class CachedStrategyEntry:
    """Index record of one cached strategy."""

    fingerprint: str
    strategy_class: str
    data_symbol: str
    data_timeframe: str
    data_rows: int
    first_cached: Optional[str]
    last_updated: Optional[str]
    phases: Dict[str, PhaseCacheEntry]

    @property
    def last_activity(self) -> Optional[str]:
        """ISO timestamp of the last update, falling back to the first caching time."""
        return self.last_updated if self.last_updated is not None else self.first_cached


@dataclass(frozen=True)
class CachedStrategySummary:
    """An index entry plus the phases whose result files are actually present on disk."""

    entry: CachedStrategyEntry
    cached_phases: List[str]


@dataclass(frozen=True)
class CacheStats:
    """Size and content statistics of the cache directory."""

    total_strategies: int
    total_size_bytes: int
    total_size_mb: float
    phase_distribution: Dict[str, int]
    cache_directory: str
    index_version: str


@dataclass(frozen=True)
class CacheCleanupResult:
    """Outcome (or dry-run projection) of an age-based cleanup."""

    cleaned_strategies: int
    strategy_keys: List[str]
    size_freed_bytes: int
    size_freed_mb: float


@dataclass(frozen=True)
class CacheIntegrityReport:
    """Outcome of validating every cached strategy against its files on disk."""

    total_strategies: int
    valid_strategies: int
    invalid_strategies: int
    invalid_strategy_keys: List[str]
    issues: List[str]
    is_healthy: bool


@dataclass(frozen=True)
class CacheRepairResult:
    """Outcome of repairing a cache; all-zero when the cache was already healthy."""

    repaired_strategies: int
    removed_strategies: int
    repaired_keys: List[str]
    removed_keys: List[str]


@dataclass(frozen=True)
class CacheHealthSummary:
    """Condensed integrity status shown in the cache overview."""

    is_healthy: bool
    total_issues: int
    invalid_strategies: int


@dataclass(frozen=True)
class RecentStrategyActivity:
    """A strategy updated within the recent-activity window."""

    fingerprint: str
    strategy_class: str
    last_updated: str
    phases: List[str]


@dataclass(frozen=True)
class RecentCacheActivity:
    """Strategies updated within the last ``period_days`` days."""

    period_days: int
    active_strategies: int
    strategies: List[RecentStrategyActivity]


@dataclass(frozen=True)
class CacheOverview:
    """Comprehensive cache overview: statistics, health, age distribution, recent activity."""

    statistics: CacheStats
    health: CacheHealthSummary
    age_distribution: Dict[str, int]
    recent_activity: RecentCacheActivity
