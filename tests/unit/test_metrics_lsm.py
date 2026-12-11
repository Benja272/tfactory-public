"""
Unit tests for LSM Performance Metrics (src.metrics module).

Statistical Focus:
- Mathematical correctness of LSM formulas (Ralph Vince specifications)
- HPR, GHPR, EGM, TWR calculations
- Maximum drawdown and RoMaD validation
- Profit Factor and Sharpe ratio accuracy
- Edge case handling and error validation

This module contains the most critical statistical tests extracted from
phase2_lsm_validation.py with enhanced error cases and boundary testing.
"""

import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.core.metrics import (
    compute_ghpr,
    compute_hpr,
    geometric_mean,
    log_drawdown_path,
    max_drawdown,
    profit_factor,
    sharpe_ratio,
    simulate_equity_curve,
    time_weighted_return,
)


class TestLSMMathematicalCorrectness:
    """Test mathematical correctness of LSM formulas against known values."""

    def setup_method(self):
        """Set up test data with mathematical precision."""
        np.random.seed(42)  # Reproducible results

        # Create realistic log returns that won't cause HPR calculation issues
        # Use smaller, more realistic log returns (typical daily returns are much smaller)
        self.pl_array = np.array([0.02, -0.01, 0.015, -0.008, 0.025, -0.012, 0.018])  # More realistic log returns
        self.equity_curve = np.array([1000, 1020, 1009.8, 1025.17, 1017.05, 1042.47, 1030.04, 1048.58])
        self.f = 0.25  # Use moderate position sizing

        # Calculate BL (largest log loss) from actual data
        self.BL = float(-np.min(self.pl_array)) if np.min(self.pl_array) < 0 else 0.01  # Use actual largest loss

        # Create test data for different edge cases
        self.zero_returns = np.array([0.0, 0.0, 0.0])
        self.single_return = np.array([0.01])
        self.all_positive = np.array([0.01, 0.02, 0.015])
        self.all_negative = np.array([-0.005, -0.008, -0.003])  # Small negative returns

    def test_hpr_calculation_vince_specification(self):
        """Test HPR calculation according to Ralph Vince specification with realistic data."""
        pl_array = self.pl_array
        f = self.f
        BL = self.BL

        # Ralph Vince formula on arithmetic inputs: HPR = 1 + f * (simple_return / biggest_simple_loss)
        computed_hpr = compute_hpr(pl_array, f, BL)

        # Manual calculation for verification: log trades and the log loss converted to simple returns
        expected_hpr = 1.0 + f * ((np.exp(pl_array) - 1.0) / (1.0 - np.exp(-BL)))

        # Test mathematical precision (1e-12 accuracy)
        np.testing.assert_array_almost_equal(
            computed_hpr, expected_hpr, decimal=12, err_msg="HPR calculation does not match Ralph Vince specification"
        )

        # Ensure all HPR values are positive (no ruin scenarios)
        assert np.all(computed_hpr > 0), "All HPR values must be positive"

    def test_hpr_boundary_conditions(self):
        """Test HPR calculation at boundary conditions with safe values."""
        pl_array = self.pl_array
        BL = self.BL

        # Test with very small f
        f_small = 0.01
        hpr = compute_hpr(pl_array, f_small, BL)
        assert np.all(hpr > 0), "HPR must be positive for small f"

        # Test with moderate f
        f_moderate = 0.5
        hpr_moderate = compute_hpr(pl_array, f_moderate, BL)
        assert np.all(hpr_moderate > 0), "HPR must be positive for moderate f"

        # Verify that smaller f results in HPR closer to 1 (less risk)
        assert np.all(np.abs(hpr - 1.0) < np.abs(hpr_moderate - 1.0)), "Smaller f should result in HPR closer to 1"

    def test_geometric_mean_edge_cases(self):
        """Test geometric mean calculation edge cases with proper error handling."""
        # Test with realistic positive returns (HPR values)
        positive_hprs = np.array([1.02, 1.01, 1.015])
        result = geometric_mean(positive_hprs)
        assert np.isfinite(result), "Geometric mean should be finite for positive values"

        # Test with empty array
        empty_result = geometric_mean(np.array([]))
        assert empty_result == 0.0, "Empty array should return 0"

        # Test with zero values - should return valid result or handle appropriately
        zero_result = geometric_mean(self.zero_returns)
        # Zero returns should be handled without raising an error
        assert np.isfinite(zero_result) or zero_result == 0.0, "Zero returns should be handled gracefully"

    def test_ghpr_mathematical_consistency(self):
        """Test GHPR calculation mathematical consistency with realistic data."""
        pl_array = self.pl_array
        f = self.f
        BL = self.BL

        # Direct GHPR calculation
        ghpr_direct = compute_ghpr(pl_array, f, BL)

        # Manual calculation using geometric mean of HPRs
        hpr_array = compute_hpr(pl_array, f, BL)
        ghpr_manual = geometric_mean(hpr_array)

        # Test mathematical precision
        assert abs(ghpr_direct - ghpr_manual) < 1e-12, "GHPR calculation inconsistency"

        # GHPR should be reasonable value
        assert np.isfinite(ghpr_direct), "GHPR must be finite"
        assert ghpr_direct > 0, "GHPR must be positive"

    def test_twr_calculation_accuracy(self):
        """Test TWR calculation accuracy with realistic data."""
        pl_array = self.pl_array
        f = self.f
        BL = self.BL

        computed_twr = time_weighted_return(pl_array, f, BL)

        # Manual calculation: TWR = ∏(HPR_i)
        hpr_array = compute_hpr(pl_array, f, BL)
        expected_twr = np.prod(hpr_array)

        # Test mathematical precision
        assert abs(computed_twr - expected_twr) < 1e-12, "TWR calculation error"

        # TWR should be positive for valid data
        assert computed_twr > 0, "TWR must be positive"
        assert np.isfinite(computed_twr), "TWR must be finite"

    def test_max_drawdown_edge_cases(self):
        """Test maximum drawdown calculation edge cases."""
        # Test with positive trending curve
        positive_curve = np.array([100, 105, 110, 115, 120])
        dd_positive = max_drawdown(positive_curve, use_permutations=False)
        assert dd_positive >= 0, "Drawdown should be non-negative"
        assert dd_positive < 0.1, "Positive trending curve should have small drawdown"

        # Test with flat curve (zeros can cause division issues)
        flat_curve = np.array([100, 100, 100, 100])
        dd_flat = max_drawdown(flat_curve, use_permutations=False)
        # Flat curve should have zero or very small drawdown
        assert dd_flat == 0.0 or dd_flat < 1e-10, "Flat curve should have zero drawdown"

        # Test with single value
        single_curve = np.array([100])
        dd_single = max_drawdown(single_curve, use_permutations=False)
        assert dd_single == 0.0, "Single value should have zero drawdown"

    def test_profit_factor_edge_cases(self):
        """Test profit factor calculation edge cases."""
        # Test with mixed wins and losses
        mixed_returns = np.array([0.02, -0.01, 0.015, -0.005])
        pf_mixed = profit_factor(mixed_returns)
        assert pf_mixed > 0, "Profit factor should be positive"
        assert np.isfinite(pf_mixed), "Profit factor should be finite"

        # Test with all winning trades
        all_wins = self.all_positive
        pf_wins = profit_factor(all_wins)
        assert pf_wins == np.inf or pf_wins > 100, "All wins should result in very high profit factor"

        # Test with all losing trades - should not raise error, return valid result
        all_losses = self.all_negative
        pf_losses = profit_factor(all_losses)
        assert pf_losses == 0.0 or np.isfinite(pf_losses), "All losses should return 0 or finite value"

    def test_sharpe_ratio_edge_cases(self):
        """Test Sharpe ratio calculation edge cases."""
        # Test with realistic returns
        realistic_returns = self.pl_array
        sharpe_realistic = sharpe_ratio(realistic_returns)
        assert np.isfinite(sharpe_realistic), "Sharpe ratio should be finite for realistic data"

        # Test with single return
        single_return = self.single_return
        sharpe_single = sharpe_ratio(single_return)
        assert sharpe_single == 0.0, "Single return should give zero Sharpe ratio"

        # Test with constant returns (zero std) - should return 0, not raise error
        constant_returns = np.array([0.01, 0.01, 0.01])
        sharpe_constant = sharpe_ratio(constant_returns)
        assert sharpe_constant == 0.0, "Constant returns should give zero Sharpe ratio"

    def test_equity_curve_simulation_accuracy(self):
        """Test equity curve simulation accuracy with realistic data."""
        pl_array = self.pl_array
        f = self.f
        BL = self.BL
        initial_capital = 10000

        computed_curve = simulate_equity_curve(pl_array, f, BL, initial_capital)

        # Manual calculation
        hpr_array = compute_hpr(pl_array, f, BL)
        manual_curve = np.zeros(len(hpr_array) + 1)
        manual_curve[0] = initial_capital
        for i, hpr in enumerate(hpr_array):
            manual_curve[i + 1] = manual_curve[i] * hpr

        # Test mathematical precision
        np.testing.assert_array_almost_equal(
            computed_curve, manual_curve, decimal=10, err_msg="Equity curve simulation error"
        )

        # Curve should start with initial capital
        assert computed_curve[0] == initial_capital, "Curve should start with initial capital"

        # All values should be positive
        assert np.all(computed_curve > 0), "All equity values should be positive"


class TestAdaptiveRankErrorDefaultEngages:
    """F7-c batch item a: metrics.py's ``error: float = 0.01`` defaults used to
    short-circuit vince_drawdown_risk's adaptive rank-error resolution (an
    explicit 0.01 always overrides the ``error is None`` check inside
    ``_resolve_rank_error``). Now ``error: Optional[float] = None`` throughout,
    so an omitted error reaches vince_drawdown_risk as None and the adaptive
    default (``min(0.01, (1 - quantile_level) / 2)``) engages.

    At confidence=0.99 the fixed 0.01 default is INADMISSIBLE (the rank band
    [0.98, 1.00] is pinned to the sample maximum) — the old code could not even
    request this confidence level without raising. This is the clean behavioural
    signal: it must now succeed.
    """

    def test_max_drawdown_at_a_tight_confidence_no_longer_raises(self):
        """Regression pin at the metrics.py boundary for the adaptive default
        already unit-tested directly on vince_drawdown_risk (see
        test_position_sizing_sampling.py::TestAdaptiveDefaultRankError).
        """
        rng = np.random.default_rng(20260901)
        trades = rng.normal(-0.001, 0.02, 500)

        # Must NOT raise: with the old error=0.01 default, this failed with
        # "reaches 1.0 (the sample maximum)" before a single trade was touched.
        dd = max_drawdown(trades, use_permutations=True, confidence=0.99)

        assert dd >= 0.0
        assert np.isfinite(dd)


class TestLogDrawdownPath:
    """Pin the shared log-space drawdown path the historical drawdowns build on."""

    def test_path_is_running_max_minus_cumulative_log_return(self):
        returns = np.array([0.1, -0.05, 0.02, -0.2, 0.3])
        expected = np.array([0.0, 0.05, 0.03, 0.23, 0.0])
        np.testing.assert_allclose(log_drawdown_path(returns), expected, atol=1e-15)

    def test_path_is_not_anchored_at_the_origin(self):
        """A loss on the first bar sets the running max, so it is not a drawdown
        unless the caller prepends a zero return (as max_drawdown does)."""
        returns = np.array([-0.1, 0.05, 0.02])
        np.testing.assert_array_equal(log_drawdown_path(returns), np.zeros(3))
        anchored = log_drawdown_path(np.concatenate([[0.0], returns]))
        assert anchored.max() == pytest.approx(0.1)

    def test_historical_max_drawdown_counts_the_first_bar_loss(self):
        returns = np.array([-0.1, 0.05, 0.02])
        assert max_drawdown(returns, use_permutations=False) == pytest.approx(1.0 - np.exp(-0.1))

    def test_empty_path(self):
        assert log_drawdown_path(np.array([])).shape == (0,)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
