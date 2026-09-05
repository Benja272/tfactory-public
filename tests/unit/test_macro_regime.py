"""
Unit tests for walk-forward macro regime detection (src/analysis/macro_regime.py).

Covers: matrix loading/validation, feature selection and NaN policy, walk-forward
mechanics on synthetic data with planted regime shifts (including the no-lookahead
truncation property), state-label continuity across refits, convergence-failure
carry-forward, and export/report surfaces.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from hmmlearn import hmm

from src.analysis.macro_regime import (
    DEFAULT_FEATURES,
    EXPECTED_MATRIX_COLUMNS,
    GLOBAL_CHANGE_FEATURES,
    GLOBAL_EQUITY_FEATURES,
    GLOBAL_EQUITY_START,
    GLOBAL_FEATURES,
    GLOBAL_FEATURES_START,
    GLOBAL_START,
    MacroRegimeResult,
    MacroRegimeWalkForward,
    RefitRecord,
    RegimeStateProfile,
    WalkForwardConfig,
    WalkForwardEvent,
    global_config,
    load_macro_matrix,
    select_features,
)

# macro-pipeline matrix schema v1 (14 columns): what a pre-v2 matrix file looks like on disk.
V1_MATRIX_COLUMNS = (
    "ust_10y2y_level",
    "ust_10y3m_level",
    "dfii10_level",
    "dfii10_d21",
    "t10yie_level",
    "hy_oas_level",
    "hy_oas_d21",
    "vix_level",
    "dtwexbgs_logchg21",
    "riesgo_pais_level",
    "riesgo_pais_d21",
    "paridad_avg_level",
    "ar_curve_slope_level",
    "brecha_level",
)

# macro-pipeline matrix schema v2 (22 columns): what a pre-v3 matrix file looks like on disk.
V2_MATRIX_COLUMNS = (
    "ust_10y2y_level",
    "ust_10y3m_level",
    "dfii10_level",
    "dfii10_d21",
    "t10yie_level",
    "t10yie_d21",
    "hy_oas_level",
    "hy_oas_d21",
    "baa10y_level",
    "baa10y_d21",
    "vix_level",
    "nasdaq_logret21",
    "nasdaq_rvol21",
    "dtwexbgs_logchg21",
    "wti_logchg21",
    "brl_logchg21",
    "mxn_logchg21",
    "riesgo_pais_level",
    "riesgo_pais_d21",
    "paridad_avg_level",
    "ar_curve_slope_level",
    "brecha_level",
)

# macro-pipeline matrix schema v3 (27 columns): v2 with five global equity/commodity columns
# inserted between mxn_logchg21 and the AR block. What a pre-v4 matrix looks like on disk.
V3_MATRIX_COLUMNS = (
    "ust_10y2y_level",
    "ust_10y3m_level",
    "dfii10_level",
    "dfii10_d21",
    "t10yie_level",
    "t10yie_d21",
    "hy_oas_level",
    "hy_oas_d21",
    "baa10y_level",
    "baa10y_d21",
    "vix_level",
    "nasdaq_logret21",
    "nasdaq_rvol21",
    "dtwexbgs_logchg21",
    "wti_logchg21",
    "brl_logchg21",
    "mxn_logchg21",
    "spx_logret21",
    "spx_rvol21",
    "eem_logret21",
    "gold_logchg21",
    "copper_gold_logchg21",
    "riesgo_pais_level",
    "riesgo_pais_d21",
    "paridad_avg_level",
    "ar_curve_slope_level",
    "brecha_level",
)

# macro-pipeline matrix schema v4 (29 columns), exact order after the date index: v3 with
# riesgo_pais_logchg21 inserted after riesgo_pais_d21 and brecha_d21 appended last.
V4_MATRIX_COLUMNS = (
    "ust_10y2y_level",
    "ust_10y3m_level",
    "dfii10_level",
    "dfii10_d21",
    "t10yie_level",
    "t10yie_d21",
    "hy_oas_level",
    "hy_oas_d21",
    "baa10y_level",
    "baa10y_d21",
    "vix_level",
    "nasdaq_logret21",
    "nasdaq_rvol21",
    "dtwexbgs_logchg21",
    "wti_logchg21",
    "brl_logchg21",
    "mxn_logchg21",
    "spx_logret21",
    "spx_rvol21",
    "eem_logret21",
    "gold_logchg21",
    "copper_gold_logchg21",
    "riesgo_pais_level",
    "riesgo_pais_d21",
    "riesgo_pais_logchg21",
    "paridad_avg_level",
    "ar_curve_slope_level",
    "brecha_level",
    "brecha_d21",
)

# ---------------------------------------------------------------------------
# Synthetic data builders
# ---------------------------------------------------------------------------


def build_matrix_frame(n_days: int = 30, start: str = "2013-01-01") -> pd.DataFrame:
    """Full v2 macro matrix (all expected columns) with seeded random values."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(start, periods=n_days)
    data = {col: rng.normal(0.0, 1.0, n_days) for col in EXPECTED_MATRIX_COLUMNS}
    frame = pd.DataFrame(data, index=dates)
    frame.index.name = "date"
    return frame


# Segment layout for the planted-shift dataset: A(100) B(100) A(100) B(80).
# With min_train_days=250 the training window at the first refit contains both
# regimes, predictions start inside the second A stretch, and the planted shift
# to B happens at positional index 300.
SHIFT_IDX = 300
N_DAYS = 380


def build_regime_data() -> pd.DataFrame:
    """Two-feature series with well-separated planted regimes (deterministic seed)."""
    rng = np.random.default_rng(42)
    segments = [(100, 10.0, 0.0), (100, 30.0, 5.0), (100, 10.0, 0.0), (80, 30.0, 5.0)]
    risk_parts = [rng.normal(mu_risk, 1.0, n) for n, mu_risk, _ in segments]
    other_parts = [rng.normal(mu_other, 1.0, n) for n, _, mu_other in segments]
    dates = pd.bdate_range("2015-01-01", periods=N_DAYS)
    frame = pd.DataFrame(
        {"risk_feature": np.concatenate(risk_parts), "other_feature": np.concatenate(other_parts)},
        index=dates,
    )
    frame.index.name = "date"
    return frame


def fast_config(**overrides) -> WalkForwardConfig:
    base = dict(
        min_train_days=250,
        refit_every=25,
        n_states_range=(2, 2),
        n_iter=60,
        random_state=42,
        label_feature="risk_feature",
    )
    base.update(overrides)
    return WalkForwardConfig(**base)


@pytest.fixture(scope="module")
def regime_data() -> pd.DataFrame:
    return build_regime_data()


@pytest.fixture(scope="module")
def full_run(regime_data: pd.DataFrame) -> MacroRegimeResult:
    """One shared walk-forward run over the planted-shift dataset."""
    return MacroRegimeWalkForward(fast_config()).run(regime_data)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


class TestMatrixSchema:
    def test_expected_columns_match_v4_order(self):
        assert EXPECTED_MATRIX_COLUMNS == V4_MATRIX_COLUMNS
        assert len(EXPECTED_MATRIX_COLUMNS) == 29

    def test_v4_is_a_superset_of_earlier_schemas(self):
        assert set(V1_MATRIX_COLUMNS) <= set(EXPECTED_MATRIX_COLUMNS)
        assert set(V2_MATRIX_COLUMNS) <= set(EXPECTED_MATRIX_COLUMNS)
        assert set(V3_MATRIX_COLUMNS) <= set(EXPECTED_MATRIX_COLUMNS)


class TestLoadMacroMatrix:
    def setup_method(self):
        np.random.seed(42)
        self.frame = build_matrix_frame()

    def test_load_v4_matrix_does_not_warn(self, tmp_path):
        path = tmp_path / "macro_matrix.csv"
        self.frame.to_csv(path)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loaded = load_macro_matrix(path)

        assert list(loaded.columns) == list(V4_MATRIX_COLUMNS)

    def test_load_v3_matrix_raises_listing_missing_columns(self, tmp_path):
        path = tmp_path / "macro_matrix.csv"
        self.frame[list(V3_MATRIX_COLUMNS)].to_csv(path)
        missing_in_v3 = [col for col in V4_MATRIX_COLUMNS if col not in V3_MATRIX_COLUMNS]
        assert missing_in_v3 == ["riesgo_pais_logchg21", "brecha_d21"]

        with pytest.raises(ValueError) as excinfo:
            load_macro_matrix(path)

        for col in missing_in_v3:
            assert col in str(excinfo.value)

    def test_load_v2_matrix_raises_listing_missing_columns(self, tmp_path):
        path = tmp_path / "macro_matrix.csv"
        self.frame[list(V2_MATRIX_COLUMNS)].to_csv(path)
        missing_in_v2 = [col for col in V4_MATRIX_COLUMNS if col not in V2_MATRIX_COLUMNS]
        assert len(missing_in_v2) == 7

        with pytest.raises(ValueError) as excinfo:
            load_macro_matrix(path)

        for col in missing_in_v2:
            assert col in str(excinfo.value)

    def test_load_v1_matrix_raises_listing_missing_columns(self, tmp_path):
        path = tmp_path / "macro_matrix.csv"
        self.frame[list(V1_MATRIX_COLUMNS)].to_csv(path)
        missing_in_v1 = [col for col in V4_MATRIX_COLUMNS if col not in V1_MATRIX_COLUMNS]

        with pytest.raises(ValueError) as excinfo:
            load_macro_matrix(path)

        for col in missing_in_v1:
            assert col in str(excinfo.value)

    def test_load_returns_date_indexed_frame(self, tmp_path):
        path = tmp_path / "macro_matrix.csv"
        self.frame.to_csv(path)

        loaded = load_macro_matrix(path)

        assert isinstance(loaded.index, pd.DatetimeIndex)
        assert list(loaded.columns) == list(EXPECTED_MATRIX_COLUMNS)
        np.testing.assert_allclose(loaded.values, self.frame.values, atol=1e-12)

    def test_load_sorts_dates_ascending(self, tmp_path):
        path = tmp_path / "macro_matrix.csv"
        self.frame.iloc[::-1].to_csv(path)

        loaded = load_macro_matrix(path)

        assert loaded.index.is_monotonic_increasing

    def test_load_preserves_nan(self, tmp_path):
        frame = self.frame.copy()
        frame.iloc[3, frame.columns.get_loc("hy_oas_level")] = np.nan
        path = tmp_path / "macro_matrix.csv"
        frame.to_csv(path)

        loaded = load_macro_matrix(path)

        assert np.isnan(loaded["hy_oas_level"].iloc[3])

    def test_load_missing_expected_column_raises(self, tmp_path):
        path = tmp_path / "macro_matrix.csv"
        self.frame.drop(columns=["vix_level"]).to_csv(path)

        with pytest.raises(ValueError, match="vix_level"):
            load_macro_matrix(path)

    def test_load_extra_column_warns_and_keeps_it(self, tmp_path):
        frame = self.frame.copy()
        frame["mystery_col"] = 1.0
        path = tmp_path / "macro_matrix.csv"
        frame.to_csv(path)

        with pytest.warns(UserWarning, match="mystery_col"):
            loaded = load_macro_matrix(path)

        assert "mystery_col" in loaded.columns


# ---------------------------------------------------------------------------
# Feature selection / NaN policy
# ---------------------------------------------------------------------------


class TestSelectFeatures:
    def setup_method(self):
        np.random.seed(42)
        self.matrix = build_matrix_frame(n_days=40)

    def test_default_preset_columns(self):
        selected = select_features(self.matrix)

        assert list(selected.columns) == list(DEFAULT_FEATURES)

    def test_default_preset_excludes_hy_oas(self):
        # hy_oas only starts 2023-09; including it would collapse the 2013 window
        # under the any-NaN row-drop policy.
        assert "hy_oas_level" not in DEFAULT_FEATURES
        assert "hy_oas_d21" not in DEFAULT_FEATURES

    def test_effective_start_is_max_of_first_valid_dates(self):
        matrix = self.matrix.copy()
        matrix.iloc[:10, matrix.columns.get_loc("brecha_level")] = np.nan

        selected = select_features(matrix, features=["vix_level", "brecha_level"])

        assert selected.index[0] == matrix.index[10]
        assert not selected.isna().any().any()

    def test_interior_nan_rows_dropped(self):
        matrix = self.matrix.copy()
        matrix.iloc[20, matrix.columns.get_loc("vix_level")] = np.nan

        selected = select_features(matrix, features=["vix_level", "brecha_level"])

        assert matrix.index[20] not in selected.index
        assert len(selected) == len(matrix) - 1

    def test_start_date_filters_rows(self):
        start = str(self.matrix.index[5].date())

        selected = select_features(self.matrix, start=start)

        assert selected.index[0] == self.matrix.index[5]

    def test_unknown_feature_raises(self):
        with pytest.raises(ValueError, match="not_a_column"):
            select_features(self.matrix, features=["vix_level", "not_a_column"])

    def test_empty_selection_raises(self):
        matrix = self.matrix.copy()
        matrix["vix_level"] = np.nan

        with pytest.raises(ValueError, match="empty"):
            select_features(matrix, features=["vix_level", "brecha_level"])


# ---------------------------------------------------------------------------
# Config / input validation
# ---------------------------------------------------------------------------


class TestWalkForwardValidation:
    def test_config_rejects_non_positive_min_train_days(self):
        with pytest.raises(ValueError, match="min_train_days"):
            WalkForwardConfig(min_train_days=0)

    def test_config_rejects_non_positive_refit_every(self):
        with pytest.raises(ValueError, match="refit_every"):
            WalkForwardConfig(refit_every=0)

    def test_config_rejects_inverted_n_states_range(self):
        with pytest.raises(ValueError, match="n_states_range"):
            WalkForwardConfig(n_states_range=(4, 2))

    def test_run_rejects_nan_input(self):
        data = build_regime_data()
        data.iloc[5, 0] = np.nan

        with pytest.raises(ValueError, match="NaN"):
            MacroRegimeWalkForward(fast_config()).run(data)

    def test_run_requires_enough_history(self):
        data = build_regime_data().iloc[:200]

        with pytest.raises(ValueError, match="min_train_days"):
            MacroRegimeWalkForward(fast_config()).run(data)

    def test_run_requires_label_feature_column(self):
        data = build_regime_data()

        with pytest.raises(ValueError, match="label_feature"):
            MacroRegimeWalkForward(fast_config(label_feature="missing_col")).run(data)


# ---------------------------------------------------------------------------
# Global change/vol preset
# ---------------------------------------------------------------------------


class TestGlobalChangePreset:
    def test_global_features_are_expected_columns(self):
        assert set(GLOBAL_CHANGE_FEATURES) <= set(EXPECTED_MATRIX_COLUMNS)

    def test_global_features_are_global_only_changes_and_vol(self):
        assert GLOBAL_CHANGE_FEATURES == (
            "ust_10y2y_level",
            "dfii10_d21",
            "baa10y_d21",
            "nasdaq_logret21",
            "nasdaq_rvol21",
            "dtwexbgs_logchg21",
        )

    def test_global_start(self):
        assert GLOBAL_START == "2006-02-01"

    def test_global_config_label_feature_is_in_preset(self):
        config = global_config()

        assert isinstance(config, WalkForwardConfig)
        assert config.label_feature in GLOBAL_CHANGE_FEATURES
        assert config.label_feature == "nasdaq_rvol21"

    def test_select_features_with_global_preset(self):
        matrix = build_matrix_frame(n_days=40, start=GLOBAL_START)

        selected = select_features(matrix, GLOBAL_CHANGE_FEATURES, start=GLOBAL_START)

        assert list(selected.columns) == list(GLOBAL_CHANGE_FEATURES)
        assert len(selected) == 40


class TestGlobalEquityPreset:
    def test_equity_features_extend_change_preset(self):
        assert GLOBAL_EQUITY_FEATURES == GLOBAL_CHANGE_FEATURES + ("spx_logret21", "spx_rvol21", "eem_logret21")

    def test_equity_features_are_expected_columns(self):
        assert set(GLOBAL_EQUITY_FEATURES) <= set(EXPECTED_MATRIX_COLUMNS)

    def test_equity_start(self):
        assert GLOBAL_EQUITY_START == "2006-02-01"

    def test_select_features_with_equity_preset(self):
        matrix = build_matrix_frame(n_days=40, start=GLOBAL_EQUITY_START)

        selected = select_features(matrix, GLOBAL_EQUITY_FEATURES, start=GLOBAL_EQUITY_START)

        assert list(selected.columns) == list(GLOBAL_EQUITY_FEATURES)
        assert len(selected) == 40


class TestOfficialGlobalPreset:
    def test_official_global_preset_is_the_equity_preset(self):
        assert GLOBAL_FEATURES is GLOBAL_EQUITY_FEATURES
        assert GLOBAL_FEATURES_START == GLOBAL_EQUITY_START

    def test_official_preset_is_exported_from_the_package(self):
        import src.analysis as analysis

        assert analysis.GLOBAL_FEATURES is GLOBAL_EQUITY_FEATURES
        assert "GLOBAL_FEATURES" in analysis.__all__
        assert "GLOBAL_FEATURES_START" in analysis.__all__

    def test_global_config_label_feature_is_in_official_preset(self):
        assert global_config().label_feature in GLOBAL_FEATURES


# ---------------------------------------------------------------------------
# Walk-forward mechanics (synthetic, planted shift)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestWalkForwardMechanics:
    def test_output_alignment(self, regime_data, full_run):
        states = full_run.states

        assert list(states.columns) == ["state", "raw_state", "n_states", "refit_date"]
        assert states.index.equals(regime_data.index[250:])
        assert (states["n_states"] == 2).all()

    def test_refit_schedule(self, regime_data, full_run):
        expected_dates = list(regime_data.index[250::25])
        refit_dates = [record.refit_date for record in full_run.refits]

        assert refit_dates == expected_dates
        assert all(not record.carried_forward for record in full_run.refits)
        refit_events = [event for event in full_run.events if event.kind == "refit"]
        assert len(refit_events) == len(expected_dates)

    def test_planted_shift_detected_only_after_it_happens(self, regime_data, full_run):
        states = full_run.states["state"]
        shift_date = regime_data.index[SHIFT_IDX]

        # Before the shift the second A-stretch must be entirely in the calm state.
        assert (states.loc[: shift_date - pd.Timedelta(days=1)] == 0).all()
        # The stressed state must appear only at/after the shift, and quickly.
        first_stressed = states[states == 1].index[0]
        assert first_stressed >= shift_date
        assert first_stressed <= regime_data.index[SHIFT_IDX + 2]
        # Once established, the stressed state persists to the end.
        assert (states.loc[regime_data.index[SHIFT_IDX + 5] :] == 1).all()

    def test_no_lookahead_truncation(self, regime_data, full_run):
        """State at day T from the full run must equal the state computed when the
        input ends at T. This is the no-lookahead property of the walk-forward loop."""
        for t in (SHIFT_IDX + 3, SHIFT_IDX + 20, 340):
            truncated = MacroRegimeWalkForward(fast_config()).run(regime_data.iloc[: t + 1])

            expected = full_run.states.iloc[: t + 1 - 250]
            pd.testing.assert_series_equal(truncated.states["state"], expected["state"])
            pd.testing.assert_series_equal(truncated.states["raw_state"], expected["raw_state"])


# ---------------------------------------------------------------------------
# State-label continuity across refits
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestLabelContinuity:
    def test_states_sorted_by_label_feature_mean_at_every_refit(self, full_run):
        for record in full_run.refits:
            means = record.label_feature_means
            assert len(means) == record.n_states
            assert all(means[i] < means[i + 1] for i in range(len(means) - 1))

    def test_relabeled_meaning_consistent_across_refits(self, regime_data, full_run):
        states = full_run.states
        # Days 305+ span several refits (325, 350, 375) yet must keep the same
        # relabeled state: high risk_feature -> highest state index.
        post_shift = states.loc[regime_data.index[SHIFT_IDX + 5] :]
        assert (post_shift["state"] == 1).all()
        assert post_shift["refit_date"].nunique() >= 3

    def test_last_fit_profiles_in_original_units(self, full_run):
        profiles = {profile.state: profile for profile in full_run.state_profiles}

        assert set(profiles) == {0, 1}
        # Original units: calm state around risk 10, stressed around risk 30.
        assert abs(profiles[0].feature_means["risk_feature"] - 10.0) < 1.0
        assert abs(profiles[1].feature_means["risk_feature"] - 30.0) < 1.0
        assert 0.0 < profiles[0].occupancy < 1.0
        assert profiles[0].avg_duration > 1.0


# ---------------------------------------------------------------------------
# Convergence-failure carry-forward
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestConvergenceCarryForward:
    def test_carry_forward_on_fit_failure(self, monkeypatch):
        data = build_regime_data()
        original_fit = hmm.GaussianHMM.fit
        calls = {"n": 0}

        def flaky_fit(model_self, X, lengths=None):
            calls["n"] += 1
            if calls["n"] > 1:
                raise ValueError("synthetic fit failure")
            return original_fit(model_self, X, lengths)

        monkeypatch.setattr(hmm.GaussianHMM, "fit", flaky_fit)

        result = MacroRegimeWalkForward(fast_config()).run(data)

        carried = [record for record in result.refits if record.carried_forward]
        assert len(carried) == len(result.refits) - 1
        assert all(record.n_states == 2 for record in carried)
        # The model in force never advances past the first (only successful) refit.
        assert (result.states["refit_date"] == data.index[250]).all()
        assert len(result.states) == len(data) - 250
        failure_events = [event for event in result.events if event.kind == "refit_failure"]
        assert len(failure_events) == len(carried)

    def test_first_refit_failure_raises(self, monkeypatch):
        data = build_regime_data()

        def always_fail(model_self, X, lengths=None):
            raise ValueError("synthetic fit failure")

        monkeypatch.setattr(hmm.GaussianHMM, "fit", always_fail)

        with pytest.raises(ValueError, match="first refit"):
            MacroRegimeWalkForward(fast_config()).run(data)


# ---------------------------------------------------------------------------
# Export / report (no HMM required — result built by hand)
# ---------------------------------------------------------------------------


def build_result() -> MacroRegimeResult:
    dates = pd.bdate_range("2020-01-01", periods=6)
    states = pd.DataFrame(
        {
            "state": [0, 0, 1, 1, 1, 1],
            "raw_state": [1, 1, 0, 0, 0, 0],
            "n_states": [2] * 6,
            "refit_date": [dates[0]] * 6,
        },
        index=dates,
    )
    states.index.name = "date"
    profiles = [
        RegimeStateProfile(
            state=0, occupancy=0.5, avg_duration=2.0, feature_means={"vix_level": 14.2}, feature_stds={"vix_level": 1.1}
        ),
        RegimeStateProfile(
            state=1, occupancy=0.5, avg_duration=3.0, feature_means={"vix_level": 31.0}, feature_stds={"vix_level": 4.0}
        ),
    ]
    transition_matrix = pd.DataFrame([[0.9, 0.1], [0.2, 0.8]], index=[0, 1], columns=[0, 1])
    events = [WalkForwardEvent(date=dates[0], kind="refit", detail="n_states=2")]
    refits = [
        RefitRecord(
            refit_date=dates[0],
            n_states=2,
            converged=True,
            carried_forward=False,
            bic_by_n_states={2: 123.4},
            label_feature_means=[14.2, 31.0],
        )
    ]
    return MacroRegimeResult(
        states=states,
        refits=refits,
        events=events,
        state_profiles=profiles,
        transition_matrix=transition_matrix,
        feature_names=["vix_level"],
        label_feature="vix_level",
    )


class TestExportAndReport:
    def setup_method(self):
        self.result = build_result()

    def test_current_state_properties(self):
        assert self.result.current_state == 1
        assert self.result.days_in_current_state == 4

    def test_to_csv_round_trip(self, tmp_path):
        path = tmp_path / "states.csv"
        self.result.to_csv(path)

        loaded = pd.read_csv(path, index_col="date", parse_dates=["date", "refit_date"])

        assert list(loaded.columns) == ["state", "raw_state", "n_states", "refit_date"]
        assert loaded["state"].tolist() == [0, 0, 1, 1, 1, 1]
        assert loaded.index.equals(self.result.states.index)

    def test_to_json_contents(self, tmp_path):
        path = tmp_path / "result.json"
        self.result.to_json(path)

        with open(path) as handle:
            payload = json.load(handle)

        assert payload["current_state"] == 1
        assert payload["days_in_current_state"] == 4
        assert payload["label_feature"] == "vix_level"
        assert payload["state_profiles"][1]["feature_means"]["vix_level"] == 31.0
        assert payload["transition_matrix"] == [[0.9, 0.1], [0.2, 0.8]]
        assert payload["refits"][0]["n_states"] == 2
        assert payload["events"][0]["kind"] == "refit"

    def test_summary_mentions_key_facts(self):
        summary = self.result.summary()

        assert "Current regime: state 1" in summary
        assert "4 days" in summary
        assert "Transition matrix" in summary
        assert "vix_level" in summary
