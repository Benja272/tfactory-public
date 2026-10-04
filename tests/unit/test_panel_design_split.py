"""Design/validation symbol split: declared on the summary, refused when the sets overlap."""

import pytest
from fixtures.synthetic_scanner import ThresholdContinuationScanner, build_known_edge_universe

from src.scripts.panel_validation import DesignLeakageError, require_disjoint_design_symbols, run_panel_validation


class TestRequireDisjointDesignSymbols:
    def test_disjoint_sets_pass(self):
        require_disjoint_design_symbols(["XOM", "COP"], ["CVX", "OXY"])

    def test_overlap_raises_naming_the_leaked_symbols(self):
        with pytest.raises(DesignLeakageError, match="CVX"):
            require_disjoint_design_symbols(["XOM", "CVX"], ["CVX", "OXY"])

    def test_leakage_error_is_a_value_error(self):
        assert issubclass(DesignLeakageError, ValueError)


class TestRunnerRefusesLeakage:
    def test_runner_raises_before_running_any_layer(self, tmp_path):
        markets = [m.slice_by_index(0, 400) for m in build_known_edge_universe()[:3]]
        with pytest.raises(DesignLeakageError, match=markets[0].symbol):
            run_panel_validation(
                markets=markets,
                strategy_class=ThresholdContinuationScanner,
                strategy_name="X",
                param_grid={"zscore_lookback": [20], "zscore_threshold": [2.5], "holding_period": [3]},
                output_dir=tmp_path,
                random_state=1,
                design_symbols=[markets[0].symbol, "ZZZ"],
            )
        assert list(tmp_path.iterdir()) == []
