"""Unit tests for the conditional priors export contract (src/analysis/conditional_priors.py).

The exported JSON is a cross-repo contract consumed by macro-pipeline's report layer
(``regime_context`` section), so these tests pin the schema keys, the allowlist
enforcement and the range arithmetic, not just the happy path.
"""

import json

import pytest

from src.analysis.conditional_priors import (
    CATALOG_DATE,
    CATALOG_VERSION,
    PRIORS_ALLOWLIST,
    SCHEMA_VERSION,
    build_priors_document,
    write_priors_document,
)

SPX = ("spx_logret21", "riesgo_pais_logchg21")
EEM = ("eem_logret21", "riesgo_pais_logchg21")
USD_EEM = ("dtwexbgs_logchg21", "eem_logret21")
BAA = ("baa10y_d21", "riesgo_pais_logchg21")


def _cell(point, low, high, n_eff, n_basis=None):
    return {
        "point_estimate": point,
        "ci_90": (low, high),
        "n_eff": n_eff,
        "n_bootstrap_basis": n_eff if n_basis is None else n_basis,
    }


def _full_evidence():
    """Evidence for every pair/state the OOS script computes, including dropped ones."""
    evidence = {}
    for pair in (SPX, EEM, BAA, USD_EEM):
        evidence[pair] = {}
        for half in ("calibration", "test"):
            evidence[pair][half] = {state: _cell(-0.30, -0.60, -0.10, 40) for state in ("G0", "G1", "G2", "G3")}
    # Unconditional evidence only exists for the constant pair.
    evidence[USD_EEM]["calibration"]["ALL"] = _cell(-0.70, -0.79, -0.52, 112)
    evidence[USD_EEM]["test"]["ALL"] = _cell(-0.70, -0.81, -0.61, 108)
    # Distinguishable numbers for the SPX G0 cell so union arithmetic is observable.
    evidence[SPX]["calibration"]["G0"] = _cell(-0.2612, -0.6149, 0.1338, 30, 30)
    evidence[SPX]["test"]["G0"] = _cell(-0.0518, -0.3871, 0.1449, 41, 41)
    return evidence


def _build(**kwargs):
    params = {
        "evidence": _full_evidence(),
        "macro_matrix_path": "data/matrix/2026-09-05/r2/macro_matrix.csv",
        "global_states_path": "data/regime/2026-09-05/global_states.csv",
        "generated_at": CATALOG_DATE,
    }
    params.update(kwargs)
    return build_priors_document(**params)


class TestPriorsAllowlist:
    """The allowlist is the artifact's reason to exist: it enforces the v0.1 verdicts."""

    def test_allowlist_is_exactly_the_oos_validated_subset(self):
        keys = {(entry["columns"], entry["conditioned_on"], entry["cells"]) for entry in PRIORS_ALLOWLIST}
        assert keys == {
            (SPX, "global_state", ("G0", "G2")),
            (EEM, "global_state", ("G0", "G2")),
            (USD_EEM, "constant", ("ALL",)),
        }

    def test_dropped_and_unverifiable_pairs_never_reach_the_document(self):
        document = _build()
        emitted = {entry["key"] for entry in document["priors"]}
        assert "baa10y_d21~riesgo_pais_logchg21" not in emitted
        assert "gold_logchg21~dfii10_d21" not in emitted
        assert "riesgo_pais_logchg21~brecha_d21" not in emitted

    def test_g1_and_g3_cells_never_reach_the_document(self):
        document = _build()
        blob = json.dumps(document)
        for entry in document["priors"]:
            assert "G1" not in entry["cells"]
            assert "G3" not in entry["cells"]
        assert '"G1"' not in blob
        assert '"G3"' not in blob

    def test_missing_evidence_for_an_allowlisted_cell_raises(self):
        evidence = _full_evidence()
        del evidence[SPX]["test"]["G2"]
        with pytest.raises(ValueError, match="G2"):
            _build(evidence=evidence)


class TestSchemaEnvelope:
    def test_envelope_carries_versions_and_provenance(self):
        document = _build()
        assert document["schema_version"] == SCHEMA_VERSION == 1
        assert document["catalog_version"] == CATALOG_VERSION == "0.1"
        assert document["generated_at"] == "2026-09-05"
        source = document["source"]
        assert source["macro_matrix_path"] == "data/matrix/2026-09-05/r2/macro_matrix.csv"
        assert source["global_states_path"] == "data/regime/2026-09-05/global_states.csv"
        assert source["global_states_preset"] == "GLOBAL_FEATURES"
        assert source["global_states_start"] == "2006-02-01"
        assert "spx_logret21" in source["global_states_features"]

    def test_method_block_states_the_rules_a_reader_needs_to_audit_the_numbers(self):
        method = _build()["method"]
        assert method["observation_step_days"] == 21
        assert method["split_date"] == "2018-01-01"
        assert method["bootstrap_resamples"] == 2000
        assert method["bootstrap_ci_level"] == 0.9
        assert method["decimals"] == 4
        assert set(method["halves"]) == {"calibration", "test"}
        for key in ("point_estimate_rule", "bootstrap_basis_rule", "expected_range_rule"):
            assert method[key]

    def test_cell_labels_cover_only_emitted_cells(self):
        document = _build()
        emitted = {cell for entry in document["priors"] for cell in entry["cells"]}
        assert set(document["cell_labels"]) == emitted
        assert document["cell_labels"]["G0"] == "calm"
        assert document["cell_labels"]["ALL"] == "unconditional"


class TestEntryContract:
    def test_conditional_entry_shape(self):
        entry = next(e for e in _build()["priors"] if e["key"] == "spx_logret21~riesgo_pais_logchg21")
        assert entry["columns"] == {"x": "spx_logret21", "y": "riesgo_pais_logchg21"}
        assert entry["conditioned_on"] == "global_state"
        assert entry["verdict"]
        assert set(entry["cells"]) == {"G0", "G2"}

    def test_constant_entry_is_unconditional(self):
        entry = next(e for e in _build()["priors"] if e["key"] == "dtwexbgs_logchg21~eem_logret21")
        assert entry["conditioned_on"] == "constant"
        assert set(entry["cells"]) == {"ALL"}

    def test_expected_range_is_the_union_of_both_halves_intervals(self):
        cell = next(e for e in _build()["priors"] if e["key"] == "spx_logret21~riesgo_pais_logchg21")["cells"]["G0"]
        assert cell["expected_range"] == {"low": -0.6149, "high": 0.1449}

    def test_cell_point_estimate_and_n_eff_aggregate_both_halves(self):
        cell = next(e for e in _build()["priors"] if e["key"] == "spx_logret21~riesgo_pais_logchg21")["cells"]["G0"]
        assert cell["point_estimate"] == pytest.approx(-0.1565, abs=1e-12)
        assert cell["n_eff"] == 71

    def test_both_halves_raw_intervals_are_carried_for_audit(self):
        cell = next(e for e in _build()["priors"] if e["key"] == "spx_logret21~riesgo_pais_logchg21")["cells"]["G0"]
        assert set(cell["halves"]) == {"calibration", "test"}
        calib = cell["halves"]["calibration"]
        assert calib["ci_90"] == {"low": -0.6149, "high": 0.1338}
        assert calib["point_estimate"] == -0.2612
        assert calib["n_eff"] == 30
        assert calib["n_bootstrap_basis"] == 30

    def test_every_float_is_rounded_to_four_decimals(self):
        evidence = _full_evidence()
        evidence[SPX]["calibration"]["G0"] = _cell(-0.123456789, -0.987654321, 0.111115, 30)
        cell = next(e for e in _build(evidence=evidence)["priors"] if e["key"] == "spx_logret21~riesgo_pais_logchg21")[
            "cells"
        ]["G0"]
        assert cell["halves"]["calibration"]["point_estimate"] == -0.1235
        assert cell["halves"]["calibration"]["ci_90"]["low"] == -0.9877
        assert cell["expected_range"]["low"] == -0.9877


class TestSerialization:
    def test_document_is_json_serializable_and_written_to_disk(self, tmp_path):
        target = tmp_path / "nested" / "conditional_priors.json"
        written = write_priors_document(_build(), target)
        assert written == target
        reloaded = json.loads(target.read_text(encoding="utf-8"))
        assert reloaded["schema_version"] == 1
        assert [e["key"] for e in reloaded["priors"]] == [e["key"] for e in _build()["priors"]]
