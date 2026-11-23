"""Typed errors of the carry core. Every failure is explicit; nothing is clipped or defaulted."""


class CarryDataError(ValueError):
    """Base class of all carry data errors."""


class WindowLeakError(CarryDataError):
    """A stamp or day lies outside the data window or inside a market exclusion."""


class SeriesFormatError(CarryDataError):
    """A series is unsorted, duplicated, misaligned or out of its value domain."""


class MarketSpanError(CarryDataError):
    """A path holds a market outside its first_day..end_day span."""


class MissingSpreadError(CarryDataError):
    """A market has no spread series, or a fill has no spread observation at or before it."""


class FeeScheduleError(CarryDataError):
    """A fee schedule is malformed or has no rate in force on a fill day."""


class CoverageRuleError(CarryDataError):
    """The minimum covered hours is outside (0, 24]."""


class CarryCapitalError(CarryDataError):
    """Capital per unit notional is not finite or not positive."""


class CarryRuinError(CarryDataError):
    """A daily net return is at or below minus the capital per unit notional."""


class UnsupportedSeriesKindError(CarryDataError):
    """The requested return series kind is not supported for carry ledgers in this slice."""


class ChunkPlanError(CarryDataError):
    """A chunk plan cannot be built from the given window, step and page limit."""


class ChunkTruncationError(CarryDataError):
    """A fetched page is full, so the venue may have truncated it."""


class ConflictingDuplicateError(CarryDataError):
    """Two fetched rows share a stamp but carry unequal values."""
