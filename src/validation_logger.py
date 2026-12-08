"""
Context-Aware Validation Logger

Provides intelligent logging for validation phases with progress tracking,
execution context awareness, and smart message deduplication.
"""

import logging
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


class LogLevel(Enum):
    """Logging verbosity levels for validation."""

    MINIMAL = "minimal"  # Only phase transitions and final results
    NORMAL = "normal"  # Phase progress + key milestones
    VERBOSE = "verbose"  # Detailed operation logging


class Colors:
    """ANSI color codes for console output."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"

    # Phase colors
    BLUE = "\033[94m"  # Layer headers
    GREEN = "\033[92m"  # Success/PASSED
    RED = "\033[91m"  # Failed
    YELLOW = "\033[93m"  # Warnings/decisions
    CYAN = "\033[96m"  # Operations
    MAGENTA = "\033[95m"  # Results
    WHITE = "\033[97m"  # Default text
    GRAY = "\033[37m"  # Secondary info

    # Special markers
    SUCCESS = f"{GREEN}✓{RESET}"
    FAILED = f"{RED}✗{RESET}"
    WARNING = f"{YELLOW}⚠{RESET}"
    ARROW = f"{GRAY}└─{RESET}"


@dataclass
class ValidationLoggerConfig:
    """Configuration for validation logging system."""

    # Core logging settings
    level: LogLevel = LogLevel.NORMAL
    console_output: bool = True
    file_output: bool = False  # Disable file output by default to avoid duplicate console logs
    log_file_path: Optional[Path] = None

    # Color settings
    use_colors: bool = True
    force_colors: bool = False  # Force colors even if not in TTY

    # Progress tracking
    show_progress_bars: bool = False  # Disabled detailed progress bars
    show_timing: bool = True
    show_eta: bool = True
    progress_update_interval: float = 5.0  # seconds (increased for higher-level tracking)

    # Message filtering
    deduplicate_messages: bool = True
    max_duplicate_count: int = 2  # Reduced from 3
    collapse_repetitive: bool = True

    # Context awareness
    show_execution_context: bool = True  # vectorized vs sequential, etc.
    show_memory_usage: bool = False
    show_cache_status: bool = True

    # Formatting
    indent_size: int = 2
    max_line_length: int = 100
    timestamp_format: str = "%H:%M:%S"

    def __post_init__(self):
        """Set default log file path if not provided."""
        if self.file_output and self.log_file_path is None:
            self.log_file_path = Path("validation.log")


class PhaseContext:
    """Context information for a validation phase."""

    def __init__(self, phase_num: int, phase_name: str, total_phases: int):
        self.phase_num = phase_num
        self.phase_name = phase_name
        self.total_phases = total_phases
        self.start_time = time.time()
        self.operations: List[str] = []
        self.decisions: Dict[str, str] = {}  # execution decisions (vectorized, etc.)

    def add_decision(self, decision_type: str, decision: str):
        """Record an execution decision."""
        self.decisions[decision_type] = decision

    def add_operation(self, operation: str):
        """Record an operation."""
        self.operations.append(operation)

    @property
    def elapsed_time(self) -> float:
        """Time elapsed since phase start."""
        return time.time() - self.start_time


@dataclass(frozen=True)
class ProgressStats:
    """Snapshot of a tracked operation's progress."""

    current: int
    total: int
    percentage: float
    elapsed: float
    eta: float
    rate: float


class ProgressTracker:
    """Tracks progress for long-running operations."""

    def __init__(self, total: int, description: str, show_bar: bool = True):
        self.total = total
        self.description = description
        self.show_bar = show_bar
        self.current = 0
        self.start_time = time.time()
        self.last_update = 0.0

    def update(self, increment: int = 1) -> ProgressStats:
        """Update progress and return stats."""
        self.current += increment
        now = time.time()
        elapsed = now - self.start_time

        if self.current > 0:
            rate = self.current / elapsed
            eta = (self.total - self.current) / rate if rate > 0 else 0
        else:
            rate = 0
            eta = 0

        return ProgressStats(
            current=self.current,
            total=self.total,
            percentage=(self.current / self.total) * 100,
            elapsed=elapsed,
            eta=eta,
            rate=rate,
        )

    def is_complete(self) -> bool:
        """Check if progress is complete."""
        return self.current >= self.total


class ValidationLogger:
    """Context-aware validation logger with progress tracking."""

    def __init__(self, config: ValidationLoggerConfig):
        self.config = config
        self._setup_logging()

        # Context tracking
        self._current_phase: Optional[PhaseContext] = None
        self._phase_stack: List[PhaseContext] = []

        # Message deduplication
        self._message_counts: Dict[str, int] = {}
        self._last_messages: List[str] = []

        # Progress tracking
        self._progress_trackers: Dict[str, ProgressTracker] = {}

        # Thread safety
        self._lock = threading.Lock()

    def _setup_logging(self):
        """Initialize logging system with direct console output and optional file logging."""
        # Check if colors should be used
        self._use_colors = self.config.use_colors and (sys.stdout.isatty() or self.config.force_colors)

        # Only set up file logging, we'll handle console output directly
        if self.config.file_output and self.config.log_file_path:
            self.file_logger = logging.getLogger("validation_file")
            self.file_logger.setLevel(logging.INFO)

            # Clear existing handlers
            for handler in self.file_logger.handlers[:]:
                self.file_logger.removeHandler(handler)

            file_formatter = logging.Formatter("%(asctime)s - %(message)s", datefmt=self.config.timestamp_format)

            file_handler = logging.FileHandler(self.config.log_file_path)
            file_handler.setFormatter(file_formatter)
            self.file_logger.addHandler(file_handler)
        else:
            self.file_logger = None

    def _colorize(self, text: str, color: str) -> str:
        """Apply color to text if colors are enabled."""
        if self._use_colors:
            return f"{color}{text}{Colors.RESET}"
        return text

    def _print_and_log(self, message: str, color: str = Colors.WHITE):
        """Print to console with colors and log to file without colors."""
        # Console output with colors
        if self.config.console_output:
            if color != Colors.WHITE:
                colored_message = self._colorize(message, color)
                print(colored_message)
            else:
                print(message)

        # File logging without colors (if enabled)
        if self.file_logger:
            # Remove any ANSI codes for file logging
            clean_message = message
            for attr in dir(Colors):
                if not attr.startswith("_"):
                    clean_message = clean_message.replace(getattr(Colors, attr), "")
            self.file_logger.info(clean_message)

    @contextmanager
    def phase(self, phase_num: int, phase_name: str, total_phases: int = 5):
        """Context manager for validation phases."""
        phase_context = PhaseContext(phase_num, phase_name, total_phases)

        with self._lock:
            self._phase_stack.append(phase_context)
            self._current_phase = phase_context

        # Log phase start
        self._log_phase_start(phase_context)

        try:
            yield phase_context
        finally:
            # Log phase end
            self._log_phase_end(phase_context)

            with self._lock:
                self._phase_stack.pop()
                self._current_phase = self._phase_stack[-1] if self._phase_stack else None

    def _log_phase_start(self, phase: PhaseContext):
        """Log the start of a validation phase."""
        if self.config.level in [LogLevel.MINIMAL, LogLevel.NORMAL, LogLevel.VERBOSE]:
            message = f"[Layer {phase.phase_num}/{phase.total_phases}] {phase.phase_name}"
            self._print_and_log(message, Colors.BLUE + Colors.BOLD)

    def _log_phase_end(self, phase: PhaseContext):
        """Log the end of a validation phase with summary."""
        if self.config.level in [LogLevel.MINIMAL, LogLevel.NORMAL, LogLevel.VERBOSE]:
            elapsed = phase.elapsed_time

            # Create summary
            summary_parts = []
            if self.config.show_timing:
                summary_parts.append(f"completed in {elapsed:.1f}s")

            if phase.decisions and self.config.show_execution_context:
                decisions_str = ", ".join([f"{k}: {v}" for k, v in phase.decisions.items()])
                summary_parts.append(f"decisions: {decisions_str}")

            if summary_parts:
                summary = " | ".join(summary_parts)
                message = f"  {Colors.ARROW} {summary}"
                self._print_and_log(message, Colors.GRAY)

    def log_decision(self, decision_type: str, decision: str, details: str = ""):
        """Log an execution decision (vectorized vs sequential, etc.)."""
        if self._current_phase:
            self._current_phase.add_decision(decision_type, decision)

        if self.config.level in [LogLevel.NORMAL, LogLevel.VERBOSE] and self.config.show_execution_context:
            message = f"  {Colors.ARROW} {decision_type.title()}: {decision}"
            if details:
                message += f" ({details})"
            self._log_with_deduplication(message, Colors.YELLOW)

    def log_operation(self, operation: str, details: str = "", show_in_normal: bool = False):
        """Log a validation operation."""
        if self._current_phase:
            self._current_phase.add_operation(operation)

        # Show in VERBOSE or if specifically requested for NORMAL level
        should_show = self.config.level == LogLevel.VERBOSE or (self.config.level == LogLevel.NORMAL and show_in_normal)

        if should_show:
            message = f"  {Colors.ARROW} {operation}"
            if details:
                message += f": {details}"
            self._log_with_deduplication(message, Colors.CYAN)

    def log_progress(self, message: str):
        """Log progress information that should be visible in NORMAL level."""
        if self.config.level in [LogLevel.NORMAL, LogLevel.VERBOSE]:
            # Add timestamp to progress messages if timing is enabled
            if self.config.show_timing:
                timestamp = time.strftime(self.config.timestamp_format)
                progress_msg = f"  {Colors.ARROW} [{timestamp}] {message}"
            else:
                progress_msg = f"  {Colors.ARROW} {message}"
            self._print_and_log(progress_msg, Colors.CYAN)

    def log_result(self, result_type: str, value: Any, passed: Optional[bool] = None, warning: bool = False):
        """
        Log a validation result.

        Args:
            result_type: Label for the result (e.g. "Best sharpe_ratio").
            value: Result value to display.
            passed: True/False renders a PASSED/FAILED marker. Ignored when warning=True.
            warning: When True, renders a WARNING marker instead of PASSED/FAILED --
                use for results that are not measurable/computable (e.g. non-finite
                metrics), never a real pass or fail. Takes precedence over `passed`.
        """
        if self.config.level in [LogLevel.MINIMAL, LogLevel.NORMAL, LogLevel.VERBOSE]:
            # Format value
            if isinstance(value, float):
                value_str = f"{value:.4f}" if abs(value) < 1 else f"{value:.2f}"
            else:
                value_str = str(value)

            message = f"  {Colors.ARROW} {result_type}: {value_str}"

            # Add pass/fail/warning indicator and choose color
            color = Colors.MAGENTA
            if warning:
                status = f"{Colors.WARNING} WARNING"
                color = Colors.YELLOW
                message += f" ({status})"
            elif passed is not None:
                if passed:
                    status = f"{Colors.SUCCESS} PASSED"
                    color = Colors.GREEN
                else:
                    status = f"{Colors.FAILED} FAILED"
                    color = Colors.RED
                message += f" ({status})"

            self._print_and_log(message, color)

    def create_progress_tracker(self, name: str, total: int, description: str) -> ProgressTracker:
        """Create a progress tracker for long operations."""
        tracker = ProgressTracker(total, description, self.config.show_progress_bars)
        self._progress_trackers[name] = tracker
        return tracker

    def update_progress(self, name: str, increment: int = 1, force_log: bool = False):
        """Update progress for a tracked operation."""
        if name not in self._progress_trackers:
            return

        tracker = self._progress_trackers[name]
        stats = tracker.update(increment)

        # Log progress based on interval or force
        now = time.time()
        should_log = (
            force_log or tracker.is_complete() or (now - tracker.last_update) >= self.config.progress_update_interval
        )

        if should_log and self.config.level in [LogLevel.NORMAL, LogLevel.VERBOSE]:
            self._log_progress(tracker, stats)
            tracker.last_update = now

    def _log_progress(self, tracker: ProgressTracker, stats: ProgressStats):
        """Log progress information."""
        if self.config.show_progress_bars and tracker.show_bar:
            # Create colored progress bar
            bar_width = 30
            filled = int(bar_width * stats.percentage / 100)
            bar = f"{Colors.GREEN}{'█' * filled}{Colors.GRAY}{'░' * (bar_width - filled)}{Colors.RESET}"
            progress_str = f"[{bar}] {stats.percentage:.1f}%"
        else:
            progress_str = f"{stats.current}/{stats.total} ({stats.percentage:.1f}%)"

        message_parts = [f"  {Colors.ARROW} {tracker.description}: {progress_str}"]

        if self.config.show_timing and stats.elapsed > 1:
            message_parts.append(f"{stats.elapsed:.1f}s elapsed")

        if self.config.show_eta and stats.eta > 1 and not tracker.is_complete():
            message_parts.append(f"ETA: {stats.eta:.1f}s")

        message = " | ".join(message_parts)
        self._print_and_log(message, Colors.CYAN)

    def _log_with_deduplication(self, message: str, color: str = Colors.WHITE):
        """Log message with smart deduplication."""
        if not self.config.deduplicate_messages:
            self._print_and_log(message, color)
            return

        # Check for duplicates
        if message in self._message_counts:
            self._message_counts[message] += 1

            # Only log first few occurrences
            if self._message_counts[message] <= self.config.max_duplicate_count:
                self._print_and_log(message, color)
            elif self._message_counts[message] == self.config.max_duplicate_count + 1:
                suppression_msg = (
                    f"  {Colors.ARROW} (suppressing {self.config.max_duplicate_count}+ duplicate messages)"
                )
                self._print_and_log(suppression_msg, Colors.GRAY)
        else:
            self._message_counts[message] = 1
            self._print_and_log(message, color)

    def log_summary(self, title: str, data: Dict[str, Any]):
        """Log a summary of results."""
        if self.config.level in [LogLevel.MINIMAL, LogLevel.NORMAL, LogLevel.VERBOSE]:
            self._print_and_log(f"\n{title}", Colors.BLUE + Colors.BOLD)
            self._print_and_log("-" * len(title), Colors.BLUE)

            for key, value in data.items():
                if isinstance(value, bool):
                    value_str = "YES" if value else "NO"
                    color = Colors.GREEN if value else Colors.RED
                elif isinstance(value, float):
                    value_str = f"{value:.4f}" if abs(value) < 1 else f"{value:.2f}"
                    color = Colors.WHITE
                else:
                    value_str = str(value)
                    color = Colors.WHITE

                self._print_and_log(f"  {key}: {value_str}", color)

    def log_cache_info(self, cache_hit: bool, cache_type: str = ""):
        """Log cache information."""
        if self.config.show_cache_status and self.config.level in [LogLevel.NORMAL, LogLevel.VERBOSE]:
            status = "HIT" if cache_hit else "MISS"
            cache_info = f" ({cache_type})" if cache_type else ""
            message = f"  {Colors.ARROW} Cache: {status}{cache_info}"
            color = Colors.GREEN if cache_hit else Colors.YELLOW
            self._print_and_log(message, color)

    def cleanup_progress_tracker(self, name: str):
        """Remove a completed progress tracker."""
        if name in self._progress_trackers:
            del self._progress_trackers[name]
