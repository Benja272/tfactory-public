"""Panel validation entry point: run_panel_validation end to end on synthetic data (no network)."""

import html as html_lib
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

DESIGN_SYMBOLS = ["XOM", "COP"]
GRID = {"zscore_lookback": [20], "zscore_threshold": [2.5, 3.0], "holding_period": [3, 5]}
# A non-default level, so the run proves `with_alpha` reaches both gated layers and the JSON.
PANEL_ALPHA = 0.2
LAYER_CONFIGS = PanelLayerConfigs(
    permutation=PermutationLayerConfig(n_permutations=25),
    walk_forward=WalkForwardLayerConfig(train_size=150, step_size=80, min_oos_size=60, warmup_bars=30, n_bootstrap=200),
    wf_permutation=WFPermutationLayerConfig(n_permutations=25),
).with_alpha(PANEL_ALPHA)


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
        design_symbols=DESIGN_SYMBOLS,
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
        json.loads(result.json_path.read_text(encoding="utf-8"))  # strict JSON: no NaN literals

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


class TestStatisticalValidityFields:
    """The JSON carries what a reader needs to judge whether each verdict is trustworthy."""

    def test_design_split_is_declared(self, run):
        markets, _, result = run
        assert result.summary.design_symbols == DESIGN_SYMBOLS
        assert result.summary.symbols == [m.symbol for m in markets]
        raw = json.loads(result.json_path.read_text(encoding="utf-8"))
        assert raw["design_symbols"] == DESIGN_SYMBOLS

    def test_l1_per_asset_trade_counts_and_grid_size(self, run):
        markets, _, result = run
        l1 = result.summary.l1
        assert [a.symbol for a in l1.best_per_asset_trade_counts] == [m.symbol for m in markets]
        assert sum(a.trade_count for a in l1.best_per_asset_trade_counts) == l1.best_trade_count
        assert l1.grid_size == l1.n_admissible + l1.n_gated_out == 4

    def test_l2_null_attrition_and_scheme(self, run):
        _, _, result = run
        l2, layer = result.summary.l2, result.results.l2
        assert l2.scheme == layer.scheme.name == "TIME_ALIGNED_JOINT"
        assert l2.n_invalid == layer.n_invalid
        assert l2.invalid_fraction == layer.invalid_fraction
        assert l2.max_invalid_fraction == 0.5
        assert l2.n_planned == 25
        assert l2.sequential_stop_h == layer.sequential_stop_h
        assert l2.sequential_stop_reached == layer.sequential_stop_reached
        assert l2.p_min == layer.p_min

    def test_l3_window_attribution_and_bootstrap_status(self, run):
        _, _, result = run
        l3, layer = result.summary.l3, result.results.l3
        assert l3.bootstrap_status == layer.bootstrap_status.value
        assert l3.pooled_oos_bar_count == layer.pooled_oos_bar_count
        scored = [s for s in l3.selections if s.admitted]
        assert [s.oos_n_bars for s in scored] == [c.n_bars for c in layer.window_oos]
        assert [s.oos_total_return for s in scored] == [c.total_return for c in layer.window_oos]
        assert [s.oos_n_trades for s in scored] == [c.n_trades for c in layer.window_oos]
        assert all(s.oos_total_return is None for s in l3.selections if not s.admitted)

    def test_l4_scheme_degeneracy_and_attrition(self, run):
        _, _, result = run
        l4, verdict = result.summary.l4, result.results.l4.verdict
        assert l4.scheme == verdict.scheme_name == "TIME_ALIGNED_JOINT"
        assert l4.degenerate_null == (l4.refusal_reason == "DEGENERATE_NULL")
        assert l4.invalid_fraction == pytest.approx(1 - verdict.n_valid_replicates / verdict.n_attempted_replicates)
        assert l4.max_invalid_fraction == 0.5
        assert l4.p_min == verdict.p_min
        assert l4.n_pooled_windows == len(verdict.shared_index_digests)

    def test_effective_sample_size_is_labelled_as_an_approximation(self, run):
        _, _, result = run
        eff = result.summary.effective_sample
        assert eff.pooled_oos_bars == result.results.l3.pooled_oos_bar_count
        assert eff.politis_white_length == result.results.l5.politis_white_length
        assert eff.n_eff_approx == pytest.approx(eff.pooled_oos_bars / eff.politis_white_length)
        assert "n_bars / block_length" in eff.formula

    def test_json_round_trip_keeps_the_new_fields(self, run):
        _, _, result = run
        assert PanelValidationSummary.from_json(result.json_path) == result.summary


class TestSignificanceLevel:
    def test_alpha_is_recorded_for_both_gated_layers_in_the_json(self, run):
        _, _, result = run
        raw = json.loads(result.json_path.read_text(encoding="utf-8"))
        assert raw["l2"]["alpha"] == raw["l4"]["alpha"] == PANEL_ALPHA
        assert result.summary.l2.alpha == result.results.l2.alpha == PANEL_ALPHA
        assert result.summary.l4.alpha == result.results.l4.verdict.alpha == PANEL_ALPHA

    def test_verdicts_follow_the_requested_alpha(self, run):
        _, _, result = run
        l2, l4 = result.summary.l2, result.summary.l4
        if l2.p_value is not None and not l2.degenerate_null:
            assert (result.results.l2.recommendation == "PASS") == (l2.p_value < PANEL_ALPHA)
        if l4.verdict in ("PASS", "FAIL"):
            assert (l4.verdict == "PASS") == (l4.p_value <= PANEL_ALPHA)

    def test_html_verdict_lines_state_the_requested_alpha(self, run):
        _, _, result = run
        html = html_lib.unescape(result.html_path.read_text(encoding="utf-8"))
        assert f"(alpha = {PANEL_ALPHA})" in html
        assert "(alpha 0.05)" not in html and "(alpha = 0.05)" not in html


class TestPanelHtmlStatesValidity:
    def test_html_carries_the_validity_box_layer_2_section_and_design_split(self, run):
        _, _, result = run
        html = html_lib.unescape(result.html_path.read_text(encoding="utf-8"))
        l1 = result.summary.l1
        assert 'id="statistical-validity"' in html
        assert f"Pooled trades {l1.best_trade_count} vs gate {l1.min_trades_threshold}" in html
        assert "Layer 2: panel permutation test" in html
        assert "Design symbols: XOM, COP" in html
        assert "Per-window OOS attribution" in html
        assert "n_eff ~ n_bars / block_length" in html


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
