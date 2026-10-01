"""Panel validation entry point: run_panel_validation end to end on synthetic data (no network)."""

import json
import math

import pytest
from fixtures.synthetic_scanner import ThresholdContinuationScanner, build_known_edge_universe

from src.core.validation.base.config_classes import (
    PermutationLayerConfig,
    WalkForwardLayerConfig,
    WFPermutationLayerConfig,
)
from src.scripts.panel_validation import (
    PANEL_LAYER_NUMBERS,
    PanelLayerConfigs,
    PanelValidationSummary,
    run_panel_validation,
)

GRID = {"zscore_lookback": [20], "zscore_threshold": [2.5, 3.0], "holding_period": [3, 5]}
LAYER_CONFIGS = PanelLayerConfigs(
    permutation=PermutationLayerConfig(n_permutations=25, alpha=0.05),
    walk_forward=WalkForwardLayerConfig(train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200),
    wf_permutation=WFPermutationLayerConfig(n_permutations=25, alpha=0.05),
)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    markets = [m.slice_by_index(0, 400) for m in build_known_edge_universe()[:4]]
    output_dir = tmp_path_factory.mktemp("panel")
    result = run_panel_validation(
        markets=markets,
        strategy_class=ThresholdContinuationScanner,
        strategy_name="ThresholdContinuationScanner",
        param_grid=GRID,
        output_dir=output_dir,
        random_state=7,
        layer_configs=LAYER_CONFIGS,
    )
    return markets, output_dir, result


class TestRunPanelValidation:
    def test_writes_html_and_json(self, run):
        _, output_dir, result = run
        assert result.html_path.parent == output_dir
        assert result.html_path.is_file() and result.html_path.stat().st_size > 0
        assert result.json_path == output_dir / "panel_summary.json"
        assert result.json_path.is_file()

    def test_json_round_trips_to_the_summary_dataclass(self, run):
        _, _, result = run
        loaded = PanelValidationSummary.from_json(result.json_path)
        assert loaded == result.summary
        json.loads(result.json_path.read_text())  # strict JSON: no NaN literals

    def test_all_five_layers_present_in_order(self, run):
        _, _, result = run
        assert [layer.layer for layer in result.summary.layers] == list(PANEL_LAYER_NUMBERS) == [1, 2, 3, 4, 5]
        assert all(layer.status for layer in result.summary.layers)

    def test_universe_description(self, run):
        markets, _, result = run
        summary = result.summary
        assert summary.symbols == [m.symbol for m in markets]
        assert summary.n_bars == 400
        assert summary.start_date == markets[0].data.index[0].date().isoformat()
        assert summary.end_date == markets[0].data.index[-1].date().isoformat()

    def test_l1_pooled_trade_count_matches_layer_result_and_clears_the_gate(self, run):
        _, _, result = run
        l1 = result.summary.l1
        assert l1.best_trade_count == result.results.l1.best_trade_count
        assert l1.best_trade_count >= l1.min_trades_threshold == result.results.l1.min_trades_threshold
        assert l1.best_params == result.results.l1.best_params
        assert l1.best_objective == result.results.l1.best_objective
        total = result.results.l1.n_admissible + result.results.l1.n_gated_out
        assert l1.admissible_fraction == pytest.approx(result.results.l1.n_admissible / total)

    def test_l2_p_value_finite_or_degenerate_flagged(self, run):
        _, _, result = run
        l2 = result.summary.l2
        assert l2.n_attempted == 25
        assert 0 <= l2.n_valid <= l2.n_attempted
        if l2.degenerate_null:
            assert l2.p_value is None
        else:
            assert l2.p_value is not None and math.isfinite(l2.p_value)

    def test_l3_selections_one_per_planned_window(self, run):
        _, _, result = run
        l3 = result.summary.l3
        assert len(l3.selections) == result.results.l3.n_windows
        assert l3.windows_total <= len(l3.selections)
        for selection in l3.selections:
            assert selection.admitted == (selection.params is not None)

    def test_l4_and_l5_match_layer_results(self, run):
        _, _, result = run
        assert result.summary.l4.verdict == result.results.l4.verdict.verdict.name
        assert result.summary.l4.n_attempted == result.results.l4.verdict.n_attempted_replicates
        assert result.summary.l5.cohort_width == result.results.l5.cohort_width


class TestRunPanelValidationGuards:
    def test_misaligned_calendars_raise_with_diagnostics(self, tmp_path):
        markets = [m.slice_by_index(0, 400) for m in build_known_edge_universe()[:2]]
        markets[1] = build_known_edge_universe()[2].slice_by_index(1, 401)
        with pytest.raises(ValueError, match="not aligned"):
            run_panel_validation(
                markets=markets,
                strategy_class=ThresholdContinuationScanner,
                strategy_name="X",
                param_grid=GRID,
                output_dir=tmp_path,
                random_state=1,
                layer_configs=LAYER_CONFIGS,
            )

    def test_fewer_than_two_markets_raise(self, tmp_path):
        markets = [build_known_edge_universe()[0].slice_by_index(0, 400)]
        with pytest.raises(ValueError, match="at least 2"):
            run_panel_validation(
                markets=markets,
                strategy_class=ThresholdContinuationScanner,
                strategy_name="X",
                param_grid=GRID,
                output_dir=tmp_path,
                random_state=1,
                layer_configs=LAYER_CONFIGS,
            )
