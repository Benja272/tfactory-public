"""Typed errors of the Argentine sovereign bond domain. Every failure is explicit; nothing is clipped or defaulted."""


class ArBondsError(ValueError):
    """Base class of all ar_bonds errors."""


class HeldOutError(ArBondsError):
    """A row dated after the caller's admission end would enter a computation."""


class UnknownSeriesError(ArBondsError):
    """A series code or ticker is not one of the 2020-restructuring Bonares/Globales."""


class ScheduleError(ArBondsError):
    """A cash-flow schedule has unsorted dates or misaligned or non-finite amounts."""


class SettlementRegimeError(ArBondsError):
    """A settlement regime is empty, unsorted, duplicated, has a non-positive lag, or does not cover a date."""


class CalendarError(ArBondsError):
    """A market calendar is not a sorted, unique, tz-naive DatetimeIndex."""


class PriceSeriesError(ArBondsError):
    """A price series is unsorted, duplicated, misaligned, or holds a non-finite or non-positive value."""


class SnapshotFormatError(ArBondsError):
    """A snapshot file is missing, holds a vendor error instead of rows, or lacks a required field."""


class PairMismatchError(ArBondsError):
    """Pair legs or the flow table do not belong to the twin pair."""


class ExDateCollisionError(ArBondsError):
    """Two payments of one schedule fall on the same ex-date."""


class RemainingFlowError(ArBondsError):
    """A flow still attached to the price is paid on or before the settlement date."""


class YieldNotBracketedError(ArBondsError):
    """No yield in the search bracket reprices the cash flows to the given price."""


class QuotePayloadError(ArBondsError):
    """A live quote payload is not a non-empty list of rows with the expected fields and types."""
