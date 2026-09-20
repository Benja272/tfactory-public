"""Unit tests for the macro-regime cell helpers (src/analysis/regime_cell.py).

These functions used to live in ``examples/macro_regime_conditional_table.py``, which is
lint-excluded and untested. They now back two artifacts — the printed conditional table
and the exported regime observation — so the persistence filter, the cell derivation and
the trailing-window correlation are pinned here.
"""

import numpy as np
import pandas as pd
import pytest

from src.analysis.conditional_priors import CELL_LABELS
from src.analysis.regime_cell import (
    BRECHA_EDGES,
    BRECHA_LABELS,
    GLOBAL_NAMES,
    GLOBAL_STATE_KEYS,
    PERSIST,
    RIESGO_EDGES,
    RIESGO_LABELS,
    bucketize,
    current_cell,
    days_in_state,
    observed_correlations,
)

SPX = ("spx_logret21", "riesgo_pais_logchg21")
USD_EEM = ("dtwexbgs_logchg21", "eem_logret21")


def _index(n, end="2026-09-04"):
    return pd.bdate_range(end=end, periods=n)


def _matrix(n=400, seed=3):
    index = _index(n)
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "spx_logret21": rng.normal(size=n),
            "eem_logret21": rng.normal(size=n),
            "dtwexbgs_logchg21": rng.normal(size=n),
            "riesgo_pais_logchg21": rng.normal(size=n),
            "riesgo_pais_level": np.full(n, 600.0),
            "brecha_level": np.full(n, 0.05),
        },
        index=index,
    )


def _states(index, state=2):
    return pd.Series(np.full(len(index), state), index=index, name="state")


class TestGlobalNames:
    def test_state_keys_and_labels_come_from_the_priors_cell_labels(self):
        assert GLOBAL_STATE_KEYS == ("G0", "G1", "G2", "G3")
        assert GLOBAL_NAMES == {index: f"{key} {CELL_LABELS[key]}" for index, key in enumerate(GLOBAL_STATE_KEYS)}

    def test_display_names_are_unchanged_from_the_conditional_table(self):
        assert GLOBAL_NAMES == {0: "G0 calm", 1: "G1 moderate", 2: "G2 elevated", 3: "G3 stress"}


class TestBucketize:
    def test_levels_map_to_their_bucket(self):
        level = pd.Series([500.0] * 20, index=_index(20))
        assert bucketize(level, RIESGO_EDGES, RIESGO_LABELS).iloc[-1] == "RP<800"

    def test_a_change_shorter_than_persist_is_not_confirmed(self):
        values = [500.0] * 20 + [900.0] * (PERSIST - 1) + [500.0] * 5
        level = pd.Series(values, index=_index(len(values)))
        assert set(bucketize(level, RIESGO_EDGES, RIESGO_LABELS).dropna()) == {"RP<800"}

    def test_a_change_lasting_persist_days_is_confirmed(self):
        values = [500.0] * 20 + [900.0] * PERSIST
        level = pd.Series(values, index=_index(len(values)))
        bucket = bucketize(level, RIESGO_EDGES, RIESGO_LABELS)
        assert bucket.iloc[-1] == "RP800-1500"
        assert bucket.iloc[19] == "RP<800"

    def test_nan_levels_carry_the_confirmed_bucket_forward(self):
        values = [0.05] * 20 + [float("nan")] * 3
        level = pd.Series(values, index=_index(len(values)))
        assert bucketize(level, BRECHA_EDGES, BRECHA_LABELS).iloc[-1] == "BR<10%"


class TestDaysInState:
    def test_counts_the_trailing_run_of_the_current_state(self):
        index = _index(10)
        states = pd.Series([0, 0, 0, 0, 0, 0, 2, 2, 2, 2], index=index, name="state")
        assert days_in_state(states) == 4

    def test_a_single_uninterrupted_state_counts_every_row(self):
        index = _index(5)
        assert days_in_state(pd.Series([1] * 5, index=index, name="state")) == 5


class TestCurrentCell:
    def test_cell_is_the_last_scored_matrix_row(self):
        matrix = _matrix()
        states = _states(matrix.index[:-3], state=2)
        cell = current_cell(matrix, states)
        assert cell["as_of"] == str(matrix.index[-4].date())
        assert cell["global_state"] == 2
        assert cell["days_in_current_state"] == len(states)
        assert cell["riesgo_pais_bucket"] == "RP<800"
        assert cell["brecha_bucket"] == "BR<10%"

    def test_states_that_do_not_overlap_the_matrix_raise(self):
        matrix = _matrix()
        states = _states(pd.bdate_range(end="2001-01-05", periods=50))
        with pytest.raises(ValueError, match="global state"):
            current_cell(matrix, states)


class TestObservedCorrelations:
    def test_window_is_the_trailing_rows_up_to_as_of(self):
        matrix = _matrix()
        as_of = str(matrix.index[-1].date())
        result = observed_correlations(matrix, (SPX,), as_of=as_of, window=252)
        entry = result[SPX]
        assert entry["window_end"] == as_of
        assert entry["window_start"] == str(matrix.index[-252].date())
        assert entry["n_rows"] == 252
        expected = matrix[list(SPX)].iloc[-252:].corr().iloc[0, 1]
        assert entry["observed_value"] == pytest.approx(expected)

    def test_rows_after_as_of_are_excluded(self):
        matrix = _matrix()
        as_of = str(matrix.index[-5].date())
        entry = observed_correlations(matrix, (SPX,), as_of=as_of, window=252)[SPX]
        assert entry["window_end"] == as_of
        expected = matrix[list(SPX)].iloc[-256:-4].corr().iloc[0, 1]
        assert entry["observed_value"] == pytest.approx(expected)

    def test_nan_rows_are_reported_and_not_silently_replaced(self):
        matrix = _matrix()
        matrix.loc[matrix.index[-3], "dtwexbgs_logchg21"] = float("nan")
        entry = observed_correlations(matrix, (USD_EEM,), as_of=str(matrix.index[-1].date()), window=252)[USD_EEM]
        assert entry["n_rows"] == 251

    def test_a_window_longer_than_the_available_history_raises(self):
        matrix = _matrix(n=100)
        with pytest.raises(ValueError, match="252"):
            observed_correlations(matrix, (SPX,), as_of=str(matrix.index[-1].date()), window=252)
