"""`WalkForwardLayer._concentration_stats` (RATIFIED C: 1/HHI effective-asset-
count headline plus top-3 absolute-share companion), Judgment Day round 1
(Slice 3b fix round): the all-zero-attribution branch is undefined, not 0.0.
"""

from src.core.validation.layers.walk_forward_layer import WalkForwardLayer


class TestConcentrationStatsUndefinedDomain:
    def test_all_zero_attribution_returns_none_not_zero(self):
        # Judgment Day round 1 (Slice 3b fix round): total attribution
        # magnitude is 0 here, outside the documented [1, len(symbols)] /
        # [0, 1] domains -- both statistics must come back undefined (`None`)
        # rather than a misleading `0.0` ("one asset carries everything, at
        # zero share", which is not what an undefined HHI means).
        effective_asset_count, top3_share = WalkForwardLayer._concentration_stats({"AAA": 0.0, "BBB": 0.0, "CCC": 0.0})
        assert effective_asset_count is None
        assert top3_share is None

    def test_empty_attribution_returns_none_not_zero(self):
        effective_asset_count, top3_share = WalkForwardLayer._concentration_stats({})
        assert effective_asset_count is None
        assert top3_share is None

    def test_nonzero_attribution_stays_defined_within_its_documented_domain(self):
        # Non-regression: a real, nonzero attribution must still return
        # defined floats within [1, len(symbols)] / [0, 1].
        effective_asset_count, top3_share = WalkForwardLayer._concentration_stats(
            {"AAA": 0.05, "BBB": -0.01, "CCC": 0.002}
        )
        assert effective_asset_count is not None
        assert top3_share is not None
        assert 1.0 <= effective_asset_count <= 3.0
        assert 0.0 <= top3_share <= 1.0
