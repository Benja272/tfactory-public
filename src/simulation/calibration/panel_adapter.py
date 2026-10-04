"""N6PanelOHLCAdapter: turns a correlated N6 asset-return panel into a
synthetic `MultiMarketOHLC`, so `TIME_ALIGNED_JOINT`/`INDEPENDENT_PER_ASSET`
size is measured through the REAL portfolio permutation machinery
(`generate_portfolio_permutation_batch`) rather than on bare return matrices
(design §5, SC12).
"""

import numpy as np
import pandas as pd

from src.preprocessing import MultiMarketOHLC, OHLCData
from src.simulation.calibration.null_generators import NullSample

_INTRABAR_ENVELOPE = 0.002  # fixed log-space high/low envelope around each bar


class N6PanelOHLCAdapter:
    """Converts one N6 `NullSample` (shape `(n_obs, n_assets)` correlated log
    returns) into a `MultiMarketOHLC` of synthetic OHLC price paths:
    `close = exp(cumsum(log_returns))`, `open = previous close` (zero gap —
    N6 is i.i.d. over time, so no serial gap structure is being modeled),
    `high`/`low` a fixed envelope around `max/min(open, close)`.
    """

    def __init__(self, symbol_prefix: str = "ASSET", timeframe: str = "1d", start_date: str = "2020-01-01"):
        self.symbol_prefix = symbol_prefix
        self.timeframe = timeframe
        self.start_date = start_date

    def build(self, sample: NullSample) -> MultiMarketOHLC:
        """Builds directly in LOG SPACE (`is_log_space=True`): `sample.values`
        are already log returns, so `cumsum` is the log-close series with no
        exp/log round-trip. This matters for calibration correctness — a
        permuted replicate from `generate_portfolio_permutation_batch` is
        ALWAYS log space (project convention), so the observed universe must
        be built in the same space or "observed vs. null" compares different
        units.
        """
        return self.build_from_log_returns(sample.values)

    def build_from_log_returns(self, values: np.ndarray) -> MultiMarketOHLC:
        """Same construction as `build` for a bare `(n_obs, n_assets)` log-return
        matrix, so a non-null panel (a known-edge power design) is built by the
        identical adapter without being labeled as a null-generator sample."""
        n_obs, n_assets = values.shape
        dates = pd.date_range(self.start_date, periods=n_obs, freq="D")

        markets = []
        for j in range(n_assets):
            log_close = np.cumsum(values[:, j])
            log_open = np.empty_like(log_close)
            log_open[0] = 0.0
            log_open[1:] = log_close[:-1]
            log_high = np.maximum(log_open, log_close) + _INTRABAR_ENVELOPE
            log_low = np.minimum(log_open, log_close) - _INTRABAR_ENVELOPE
            df = pd.DataFrame({"Open": log_open, "High": log_high, "Low": log_low, "Close": log_close}, index=dates)
            symbol = f"{self.symbol_prefix}_{j}"
            markets.append(OHLCData(data=df, symbol=symbol, timeframe=self.timeframe, is_log_space=True))

        return MultiMarketOHLC(markets)
