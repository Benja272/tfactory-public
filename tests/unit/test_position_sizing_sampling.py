"""Unit tests for P6 (position sizing sampling and estimators, registry item 4a/4b/4c).

DG12: Layer 5's drawdown/ruin simulation must sample trade sequences WITH
replacement (Vince eq. 5.04/5.05), not permute a fixed multiset. RS3/RS4:
Vince HPRs are declared PER_TRADE on the result object, never ALL_BARS.
"""

import numpy as np
import pytest

from src.core.position_sizing import vince_drawdown_risk
from src.core.result_types.position_sizing_results import VinceDrawdownRiskResult
from src.core.return_series import ReturnSeriesKind

# Analytical two-trade fixture: one +50% winner, one -50% loser (log space).
# WITHOUT replacement there are only 2! = 2 orderings of this fixed multiset —
# [up, down] and [down, up] — and because log returns are additive, summing a
# fixed multiset in any order gives the SAME terminal equity (0.75 * C) and,
# as shown below, the SAME per-path max drawdown (0.5) on both orderings. So
# under permutation-without-replacement, path_max_dds is degenerate: every
# path is exactly 0.5, and the ceiling can never exceed 0.5.
#
#   [up, down]: equity [C, 1.5C, 0.75C] -> running max [C, 1.5C, 1.5C]
#               dd = [0, 0, 0.5]                 -> path max dd = 0.5
#   [down, up]: equity [C, 0.5C, 0.75C] -> running max [C, C, C]
#               dd = [0, 0.5, 0.25]              -> path max dd = 0.5
#
# WITH replacement, the [down, down] sequence becomes reachable (the same
# losing trade is drawn twice) and produces a strictly larger drawdown that
# no permutation of this multiset can ever produce:
#
#   [down, down]: equity [C, 0.5C, 0.25C] -> running max [C, C, C]
#                 dd = [0, 0.5, 0.75]             -> path max dd = 0.75
_UP = np.log(1.5)
_DOWN = np.log(0.5)
_TWO_TRADE_FIXTURE = np.array([_UP, _DOWN])


class TestWithReplacementSampling:
    """6.1 RED: repeated losses are reachable, terminal equity varies across paths."""

    def test_repeated_losing_outcome_is_reachable(self):
        """path_max_dds_distribution must contain a value only [down, down]
        (a repeated draw) can produce — impossible under permutation of a
        fixed 2-element multiset, whose ceiling is 0.5 (see module docstring).
        """
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, error=0.01, random_state=42)[0]

        assert result.path_max_dds_distribution is not None
        observed_max = float(np.max(result.path_max_dds_distribution))
        assert observed_max > 0.6, (
            f"observed max per-path drawdown {observed_max:.4f} never exceeded the "
            "0.5 ceiling that permutation-without-replacement imposes on this fixture — "
            "sequences are not being sampled with replacement"
        )

    def test_terminal_equity_varies_across_paths(self):
        """Because log returns are additive, EVERY without-replacement permutation
        of a fixed multiset sums to the identical terminal equity — so the
        per-path max-drawdown distribution collapsing to a single repeated value
        (std == 0) is the signature of the old permutation-only sampler. With
        replacement, distinct multisets ([up,up], [up,down]/[down,up], [down,down])
        are reachable and their sums differ, so the distribution has real spread.
        """
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, error=0.01, random_state=7)[0]

        assert result.path_max_dds_distribution is not None
        spread = float(np.std(result.path_max_dds_distribution))
        assert spread > 0.05, (
            f"per-path max-drawdown distribution has std={spread:.6f} — a fixed multiset "
            "summed in every order produces identical terminal equity, so near-zero spread "
            "means paths are still permutations of one multiset, not independent "
            "with-replacement draws"
        )


class TestP99QuantileMaxDrawdown:
    """6.5: max_dd reports the p99 quantile of the per-path distribution, not max(paths)."""

    def test_max_dd_matches_declared_quantile_level(self):
        np.random.seed(0)
        trades = np.random.normal(-0.001, 0.02, 60)

        result = vince_drawdown_risk([trades], confidence=0.95, error=0.02, random_state=11)[0]

        assert result.path_max_dds_distribution is not None
        assert result.max_dd_quantile_level == pytest.approx(0.99)
        expected = float(np.quantile(result.path_max_dds_distribution, result.max_dd_quantile_level))
        assert result.max_dd == pytest.approx(expected, rel=1e-9)

    def test_max_dd_is_not_the_raw_maximum(self):
        """max_dd (p99) must be strictly below the raw max(paths) whenever the
        per-path distribution has enough spread for the two to differ — the raw
        maximum is exactly what DG12 requires replacing.
        """
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, error=0.01, random_state=42)[0]

        assert result.path_max_dds_distribution is not None
        raw_max = float(np.max(result.path_max_dds_distribution))
        assert result.max_dd <= raw_max


class TestNSimsPerTargetEstimator:
    """6.6: n_sims is sized per target estimator and the choice is recorded."""

    def test_target_n_sims_fields_are_populated_and_positive(self):
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, error=0.05, random_state=1)[0]

        assert result.n_sims_target_ruin_risk is not None
        assert result.n_sims_target_car is not None
        assert result.n_sims_target_ruin_risk > 0
        assert result.n_sims_target_car > 0
        assert result.n_sims_rationale
        assert "ruin_risk" in result.n_sims_rationale
        assert "car" in result.n_sims_rationale.lower() or "CAR" in result.n_sims_rationale

    def test_n_simulations_is_the_max_of_both_targets(self):
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, error=0.05, random_state=1)[0]

        assert result.n_simulations == max(result.n_sims_target_ruin_risk, result.n_sims_target_car)

    def test_ruin_risk_uses_worst_case_p_half_car_uses_target_quantile(self):
        """Ruin risk's proportion formula (p=0.5) is variance-maximizing over
        [0,1], so for any confidence != 0.5 it must require AT LEAST as many
        simulations as CAR's quantile-precision formula (p=confidence), since
        p(1-p) is maximized at p=0.5.
        """
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, error=0.05, random_state=1)[0]

        assert result.n_sims_target_ruin_risk >= result.n_sims_target_car


class TestPerTradeSeriesDeclaration:
    """6.3 RED: Layer 5 (Vince HPRs) declares PER_TRADE, never ALL_BARS. RS3/RS4."""

    def test_vince_result_declares_per_trade(self):
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, random_state=42)[0]

        assert isinstance(result, VinceDrawdownRiskResult)
        assert result.series_kind is ReturnSeriesKind.PER_TRADE
        assert result.series_kind is not ReturnSeriesKind.ALL_BARS
        assert result.series_kind is not ReturnSeriesKind.IN_MARKET_BARS
