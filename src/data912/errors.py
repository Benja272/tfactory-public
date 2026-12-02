"""Typed errors of the data912 recorders. Every failure is explicit; nothing is clipped or defaulted."""


class Data912Error(ValueError):
    """Base class of all data912 errors."""


class UnknownEndpointError(Data912Error):
    """A live endpoint name is not one of the data912 ``/live`` boards."""


class TickerFormatError(Data912Error):
    """A ticker is not an upper-case alphanumeric data912 symbol."""


class QuotePayloadError(Data912Error):
    """A live quote payload is not a non-empty list of rows with the expected fields and types."""


class HistoryPayloadError(Data912Error):
    """A daily-history payload is not a non-empty list of rows with every required field and an ISO date."""


class VintageExistsError(Data912Error):
    """A daily-history vintage of this ticker and day is already stored; a vintage is never overwritten."""
