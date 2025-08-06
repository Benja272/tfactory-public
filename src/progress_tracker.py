"""
Progress Tracking Utilities

Provides progress tracking for long-running validation operations.
"""

import time
from typing import Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class ProgressStats:
    """Statistics for a progress tracking operation."""
    current: int
    total: int
    percentage: float
    elapsed: float
    eta: float
    rate: float
    is_complete: bool


class ProgressTracker:
    """Enhanced progress tracker with rate calculation and ETA."""
    
    def __init__(self, total: int, description: str, show_bar: bool = True):
        self.total = total
        self.description = description
        self.show_bar = show_bar
        self.current = 0
        self.start_time = time.time()
        self.last_update = 0
        self._rate_window: list = []  # for smoothed rate calculation
        self._window_size = 10
        
    def update(self, increment: int = 1) -> ProgressStats:
        """Update progress and return comprehensive stats."""
        self.current = min(self.current + increment, self.total)
        now = time.time()
        elapsed = now - self.start_time
        
        # Calculate rate with smoothing
        if elapsed > 0:
            current_rate = self.current / elapsed
            self._rate_window.append(current_rate)
            if len(self._rate_window) > self._window_size:
                self._rate_window.pop(0)
            smoothed_rate = sum(self._rate_window) / len(self._rate_window)
        else:
            smoothed_rate = 0
            
        # Calculate ETA
        if smoothed_rate > 0 and self.current < self.total:
            eta = (self.total - self.current) / smoothed_rate
        else:
            eta = 0
            
        return ProgressStats(
            current=self.current,
            total=self.total,
            percentage=(self.current / self.total) * 100 if self.total > 0 else 0,
            elapsed=elapsed,
            eta=eta,
            rate=smoothed_rate,
            is_complete=self.current >= self.total
        )
        
    def reset(self):
        """Reset progress tracker."""
        self.current = 0
        self.start_time = time.time()
        self.last_update = 0
        self._rate_window.clear()


class PhaseContext:
    """Context information for a validation phase with enhanced tracking."""
    
    def __init__(self, phase_num: int, phase_name: str, total_phases: int):
        self.phase_num = phase_num
        self.phase_name = phase_name
        self.total_phases = total_phases
        self.start_time = time.time()
        
        # Enhanced tracking
        self.operations: list = []
        self.decisions: Dict[str, str] = {}  # execution decisions
        self.metrics: Dict[str, Any] = {}    # performance metrics
        self.warnings: list = []             # phase warnings
        self.cache_stats: Dict[str, int] = {'hits': 0, 'misses': 0}
        
    def add_decision(self, decision_type: str, decision: str, details: str = ""):
        """Record an execution decision with optional details."""
        decision_info = decision
        if details:
            decision_info += f" ({details})"
        self.decisions[decision_type] = decision_info
        
    def add_operation(self, operation: str, duration: Optional[float] = None):
        """Record an operation with optional timing."""
        op_info = {'operation': operation, 'timestamp': time.time()}
        if duration:
            op_info['duration'] = duration
        self.operations.append(op_info)
        
    def add_metric(self, name: str, value: Any):
        """Record a performance metric."""
        self.metrics[name] = value
        
    def add_warning(self, warning: str):
        """Record a warning."""
        self.warnings.append(warning)
        
    def record_cache_hit(self):
        """Record a cache hit."""
        self.cache_stats['hits'] += 1
        
    def record_cache_miss(self):
        """Record a cache miss."""
        self.cache_stats['misses'] += 1
        
    @property
    def elapsed_time(self) -> float:
        """Time elapsed since phase start."""
        return time.time() - self.start_time
        
    @property
    def cache_hit_rate(self) -> float:
        """Calculate cache hit rate."""
        total = self.cache_stats['hits'] + self.cache_stats['misses']
        return self.cache_stats['hits'] / total if total > 0 else 0.0