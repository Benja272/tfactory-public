"""WS.F7c-f2: compute_portfolio_lsm_metrics' vince_rrr NaN guard.

Ground truth: the SAME guard already applied at metrics.py:1038 and
optimization.py:431 — a NaN rrr (produced whenever vince_drawdown_risk gets
no horizon: no periods_per_year/horizon_bars) must never reach a caller
un-guarded.
"""

import numpy as np

from src.core.metrics import compute_portfolio_lsm_metrics


class TestPortfolioLSMVinceRRRNaNGuard:
    def test_vince_rrr_is_minus_inf_not_nan_without_a_horizon(self):
        rng = np.random.default_rng(0)
        # Two systems, enough trades for empirical clustering.
        log_returns_matrix = rng.normal(0.001, 0.02, size=(40, 2))
        # f = 1 per system is the book's ruin point (each worst trade alone has HPR 0), so the sized
        # account must use fractions below it; the NaN guard does not depend on f.
        f_vector = np.array([0.1, 0.1])

        result = compute_portfolio_lsm_metrics(
            log_returns_matrix,
            f_vector,
            use_car=True,
            # Deliberately omit periods_per_year/horizon_bars: vince_drawdown_risk
            # reports rrr as NaN (no horizon to annualize against) rather than
            # guessing a rate.
        )

        assert not np.isnan(result.vince_rrr)
        assert result.vince_rrr == float(-np.inf)
