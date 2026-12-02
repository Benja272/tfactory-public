"""Argentine sovereign bonds (2020-restructuring Bonares/Globales 29, 30, 35, 38, 41): cash-flow schedules,
settlement-regime ex-dates, total-return series, twin-pair relative series, YTM, and price sources behind a port.

Bars are a typed ``DirtyPriceSeries``, not ``OHLCData``: vendor closes are dirty prices per 100 original face that
drop by each coupon and amortization on the ex-date, so a close-to-close log return (what ``OHLCData`` and the
backtester treat as P&L) books every cash flow as a loss. Returns are only valid after crediting flows on ex-dates
(``src.ar_bonds.total_return``); only close and volume are used. No re-exports.
"""
