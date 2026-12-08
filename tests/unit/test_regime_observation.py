"""Unit tests for the regime observation contract (src/analysis/regime_observation.py).

The exported JSON is the second half of a cross-repo contract: the downstream ``regime_context``
report section reads the priors document for the expected range and this document for the
cell it is in and the value actually observed. The pair list must therefore be derived
from ``PRIORS_ALLOWLIST`` and can never drift from it, and a window that cannot support
the requested correlation must fail loudly instead of shipping a soft number.
"""

import json
from dataclasses import replace

import pytest

from src.analysis.conditional_priors import CATALOG_VERSION, PRIORS_ALLOWLIST
from src.analysis.regime_cell import MacroRegimeCell, ObservedCorrelation
from src.analysis.regime_observation import (
    DEFAULT_WINDOW_BUSINESS_DAYS,
    MIN_COVERAGE_RATIO,
    OBSERVATION_STEP_DAYS,
    SCHEMA_VERSION,
    build_observation_document,
    observed_pairs,
    write_observation_document,
)

SPX = ("spx_logret21", "riesgo_pais_logchg21")
EEM = ("eem_logret21", "riesgo_pais_logchg21")
USD_EEM = ("dtwexbgs_logchg21", "eem_logret21")
BAA = ("baa10y_d21", "riesgo_pais_logchg21")

CELL = MacroRegimeCell(
    as_of="2026-09-04",
    global_state=2,
    days_in_current_state=37,
    riesgo_pais_bucket="RP<800",
    brecha_bucket="BR<10%",
)


def _observation(value, n_rows=DEFAULT_WINDOW_BUSINESS_DAYS):
    return ObservedCorrelation(
        observed_value=value,
        window_start="2025-09-18",
        window_end="2026-09-04",
        n_rows=n_rows,
    )


def _observations(overrides=None):
    base = {
        SPX: _observation(-0.4213),
        EEM: _observation(-0.5124),
        USD_EEM: _observation(-0.7318, n_rows=250),
        # Evidence for a dropped pair is allowed in, and must never be exported.
        BAA: _observation(0.3111),
    }
    base.update(overrides or {})
    return base


def _build(**kwargs):
    params = {
        "cell": CELL,
        "observations": _observations(),
        "macro_matrix_path": "data/matrix/2026-09-05/r2/macro_matrix.csv",
        "global_states_path": "data/regime/2026-09-05/global_states.csv",
        "generated_at": "2026-09-20",
    }
    params.update(kwargs)
    return build_observation_document(**params)


class TestPairsFollowTheAllowlist:
    """The two documents pair up per key; the pair list has exactly one source."""

    def test_observed_pairs_are_derived_from_the_priors_allowlist(self):
        assert observed_pairs() == tuple(tuple(entry["columns"]) for entry in PRIORS_ALLOWLIST)

    def test_observed_pairs_deduplicate_while_keeping_allowlist_order(self):
        allowlist = ({"columns": SPX}, {"columns": EEM}, {"columns": SPX})
        assert observed_pairs(allowlist) == (SPX, EEM)

    def test_document_keys_match_the_priors_document_keys(self):
        document = _build()
        keys = [entry["key"] for entry in document["observations"]]
        assert keys == [f"{x}~{y}" for x, y in observed_pairs()]

    def test_pairs_outside_the_allowlist_never_reach_the_document(self):
        # The provenance block legitimately names every HMM feature column, so the
        # allowlist claim is about the observations array.
        blob = json.dumps(_build()["observations"])
        assert "baa10y_d21" not in blob
        assert "gold_logchg21" not in blob

    def test_missing_observation_for_an_allowlisted_pair_raises(self):
        observations = _observations()
        del observations[EEM]
        with pytest.raises(ValueError, match="eem_logret21~riesgo_pais_logchg21"):
            _build(observations=observations)


class TestSchemaEnvelope:
    def test_envelope_carries_versions_and_provenance(self):
        document = _build()
        assert document["schema_version"] == SCHEMA_VERSION == 1
        assert document["catalog_version"] == CATALOG_VERSION
        assert document["generated_at"] == "2026-09-20"
        assert "macro_regime_conditional_table.py" in document["producer"]
        source = document["source"]
        assert source["macro_matrix_path"] == "data/matrix/2026-09-05/r2/macro_matrix.csv"
        assert source["global_states_path"] == "data/regime/2026-09-05/global_states.csv"
        assert source["global_states_preset"] == "GLOBAL_FEATURES"
        assert source["global_states_start"] == "2006-02-01"
        assert "spx_logret21" in source["global_states_features"]

    def test_method_block_states_the_window_and_the_bucket_rules(self):
        method = _build()["method"]
        assert method["window_business_days"] == DEFAULT_WINDOW_BUSINESS_DAYS == 252
        assert method["observation_step_days"] == OBSERVATION_STEP_DAYS == 21
        assert method["decimals"] == 4
        assert method["persist_business_days"] == 10
        assert method["min_coverage_ratio"] == MIN_COVERAGE_RATIO
        for key in ("correlation_rule", "n_eff_rule", "coverage_rule", "local_bucket_rule"):
            assert method[key]


class TestComparabilityNote:
    """The note is the point of the artifact: it ships inside the JSON, not in a docstring."""

    def test_note_is_prose_inside_the_method_block(self):
        note = _build()["method"]["comparability_note"]
        assert isinstance(note, str)
        assert len(note) > 200

    def test_note_names_the_overlap_and_the_weakness_of_one_reading(self):
        note = _build()["method"]["comparability_note"].lower()
        assert "non-overlapping" in note
        assert "overlap" in note
        assert "12" in note
        assert "weak evidence" in note

    def test_note_tracks_the_requested_window(self):
        note = _build(window_business_days=126)["method"]["comparability_note"]
        assert "126" in note
        assert "6 independent observations" in note


class TestObservationEntries:
    def test_entry_shape(self):
        entry = next(e for e in _build()["observations"] if e["key"] == "spx_logret21~riesgo_pais_logchg21")
        assert entry["columns"] == {"x": "spx_logret21", "y": "riesgo_pais_logchg21"}
        assert entry["observed_value"] == -0.4213
        assert entry["window_business_days"] == 252
        assert entry["window_start"] == "2025-09-18"
        assert entry["window_end"] == "2026-09-04"
        assert entry["n_eff"] == 12
        assert entry["n_rows"] == 252

    def test_n_eff_is_the_window_floor_divided_by_the_step(self):
        observations = {pair: _observation(-0.4, n_rows=126) for pair in (SPX, EEM, USD_EEM)}
        document = _build(observations=observations, window_business_days=126)
        assert all(entry["n_eff"] == 6 for entry in document["observations"])

    def test_observed_values_are_rounded_to_four_decimals(self):
        observations = _observations({SPX: _observation(-0.123456789)})
        entry = next(
            e for e in _build(observations=observations)["observations"] if e["columns"]["x"] == "spx_logret21"
        )
        assert entry["observed_value"] == -0.1235

    def test_short_coverage_is_carried_explicitly_rather_than_hidden(self):
        entry = next(e for e in _build()["observations"] if e["columns"]["x"] == "dtwexbgs_logchg21")
        assert entry["n_rows"] == 250
        assert entry["window_business_days"] == 252


class TestFailLoudly:
    def test_insufficient_rows_raise_instead_of_emitting_a_soft_correlation(self):
        observations = _observations({SPX: _observation(-0.4213, n_rows=100)})
        with pytest.raises(ValueError, match="100 of 252"):
            _build(observations=observations)

    def test_undefined_observed_value_raises(self):
        observations = _observations({SPX: _observation(float("nan"))})
        with pytest.raises(ValueError, match="undefined"):
            _build(observations=observations)

    def test_missing_observation_field_raises(self):
        # A record with a missing field cannot be constructed at all.
        with pytest.raises(TypeError, match="window_start"):
            ObservedCorrelation(observed_value=-0.4213, window_end="2026-09-04", n_rows=252)

    def test_unscored_global_state_raises(self):
        cell = replace(CELL, global_state=None)
        with pytest.raises(ValueError, match="global state"):
            _build(cell=cell)

    def test_a_non_integer_global_state_raises(self):
        for value in ("G2", 2.0, True):
            with pytest.raises(ValueError, match="global state"):
                _build(cell=replace(CELL, global_state=value))

    def test_unknown_global_state_index_raises(self):
        cell = replace(CELL, global_state=7)
        with pytest.raises(ValueError, match="global state"):
            _build(cell=cell)

    def test_missing_local_bucket_raises(self):
        cell = replace(CELL, brecha_bucket=None)
        with pytest.raises(ValueError, match="brecha"):
            _build(cell=cell)


class TestCellBlock:
    def test_cell_carries_the_global_state_key_and_label(self):
        cell = _build()["cell"]
        assert cell["as_of"] == "2026-09-04"
        assert cell["global_state"] == {"key": "G2", "label": "elevated"}
        assert cell["days_in_current_state"] == 37

    def test_cell_carries_both_local_buckets(self):
        local = _build()["cell"]["local"]
        assert local["riesgo_pais"] == "RP<800"
        assert local["brecha"] == "BR<10%"

    def test_global_state_labels_match_the_priors_cell_labels(self):
        document = _build(cell=replace(CELL, global_state=0))
        assert document["cell"]["global_state"] == {"key": "G0", "label": "calm"}


class TestSerialization:
    def test_document_is_json_serializable_and_written_to_disk(self, tmp_path):
        target = tmp_path / "nested" / "regime_observation.json"
        written = write_observation_document(_build(), target)
        assert written == target
        reloaded = json.loads(target.read_text(encoding="utf-8"))
        assert reloaded["schema_version"] == 1
        assert [e["key"] for e in reloaded["observations"]] == [e["key"] for e in _build()["observations"]]
