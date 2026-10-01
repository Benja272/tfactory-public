import pytest

from src.core.panel_effective_sample import N_EFF_FORMULA, approximate_effective_sample


def test_ratio_and_label():
    eff = approximate_effective_sample(pooled_oos_bars=240, politis_white_length=6)
    assert eff.n_eff_approx == 40.0
    assert (eff.pooled_oos_bars, eff.politis_white_length) == (240, 6)
    assert eff.formula == N_EFF_FORMULA == "n_eff ~ n_bars / block_length"


def test_block_length_below_one_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        approximate_effective_sample(100, 0)
