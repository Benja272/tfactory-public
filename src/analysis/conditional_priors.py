"""Machine-readable export of the conditional priors catalog.

The per-cell expected correlation ranges used to exist only as stdout prints in
``examples/macro_regime_catalog_oos_check.py`` and as prose in macro-pipeline's
``the conditional priors catalog``. macro-pipeline's report layer needs them as a
parseable contract for its ``regime_context`` section, which flags an observed 21-day
intermarket correlation that sits outside what its macro-regime cell supports.

Two responsibilities live here and nothing else:

* :data:`PRIORS_ALLOWLIST` — the curated, human-authored list of pair/cell combinations
  that actually ship as priors.
* :func:`build_priors_document` — a pure assembly step (evidence in, contract dict out)
  with no HMM run, no pandas and no disk access, so the contract is unit-testable.

The OOS script owns the statistics; this module owns the shape and the allowlist.
"""

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple, Union

from src.analysis.macro_regime import GLOBAL_FEATURES, GLOBAL_FEATURES_START

__all__ = [
    "CATALOG_DATE",
    "CATALOG_VERSION",
    "CELL_LABELS",
    "DECIMALS",
    "GLOBAL_STATES_PRESET",
    "HALF_KEYS",
    "PRIORS_ALLOWLIST",
    "SCHEMA_VERSION",
    "build_priors_document",
    "write_priors_document",
]

SCHEMA_VERSION = 1
CATALOG_VERSION = "0.1"
CATALOG_DATE = "2026-09-05"
DECIMALS = 4

GLOBAL_STATES_PRESET = "GLOBAL_FEATURES"
HALF_KEYS: Tuple[str, str] = ("calibration", "test")
UNCONDITIONAL_CELL = "ALL"

CELL_LABELS = {
    "G0": "calm",
    "G1": "moderate",
    "G2": "elevated",
    "G3": "stress",
    UNCONDITIONAL_CELL: "unconditional",
}

# ---------------------------------------------------------------------------
# Curated allowlist — macro-pipeline the conditional priors catalog, catalog v0.1,
# out-of-sample check dated 2026-09-05.
#
# These verdicts are HUMAN JUDGMENT transcribed from that document. They are deliberately
# NOT derived from a rule evaluated here: the OOS script reports evidence for six pairs
# across four global states, and only the combinations listed below survived review.
# Everything absent from this list is absent on purpose:
#
#   * baa10y_d21~riesgo_pais_logchg21 — the in-sample 0.24 -> 0.90 gradient is flat in the
#     2018-2026 half. Dropped out of sample; do not condition on it.
#   * gold_logchg21~dfii10_d21 — the calm-state value is unstable across halves
#     (-0.58 vs -0.13). Downgraded; no cell ships.
#   * riesgo_pais_logchg21~brecha_d21 — weak everywhere (0.17 to 0.28) in both halves.
#     No regime information; absent.
#   * G1 moderate — not part of the surviving G0/G2 decoupling claim.
#   * every G3 stress figure — 0 and 4 independent observations in the two halves, so the
#     stress state cannot be validated with this sample. In-sample only, never exported.
#
# Adding an entry here is a catalog decision, not a refactor: bump CATALOG_VERSION and
# record the evidence in the macro-pipeline catalog first.
# ---------------------------------------------------------------------------
PRIORS_ALLOWLIST: Tuple[Dict[str, Any], ...] = (
    {
        "columns": ("spx_logret21", "riesgo_pais_logchg21"),
        "conditioned_on": "global_state",
        "cells": ("G0", "G2"),
        "verdict": (
            "Kept (catalog v0.1, 2026-09-05): Argentina decouples from global equity in calm "
            "regimes and couples when global volatility is elevated. The G0 < G2 ordering holds "
            "in both halves, the G0 interval includes zero in both halves and the G2 interval "
            "excludes zero in both halves. G1 and G3 are not exported."
        ),
    },
    {
        "columns": ("eem_logret21", "riesgo_pais_logchg21"),
        "conditioned_on": "global_state",
        "cells": ("G0", "G2"),
        "verdict": (
            "Kept (catalog v0.1, 2026-09-05): same shape as SPX~riesgo with slightly stronger "
            "magnitude, and the same out-of-sample status. G1 and G3 are not exported."
        ),
    },
    {
        "columns": ("dtwexbgs_logchg21", "eem_logret21"),
        "conditioned_on": "constant",
        "cells": (UNCONDITIONAL_CELL,),
        "verdict": (
            "Constant (catalog v0.1, 2026-09-05): the USD~EM link is strong in every state and "
            "in both halves, so it carries no regime information. Exported unconditionally "
            "rather than per cell."
        ),
    },
)

_REQUIRED_STAT_KEYS = ("point_estimate", "ci_90", "n_eff")

Evidence = Mapping[Tuple[str, str], Mapping[str, Mapping[str, Mapping[str, Any]]]]


def _round(value: float) -> float:
    return round(float(value), DECIMALS)


def _pair_key(columns: Sequence[str]) -> str:
    return f"{columns[0]}~{columns[1]}"


def _read_half_stats(evidence: Evidence, columns: Tuple[str, str], half: str, cell: str) -> Dict[str, Any]:
    """Pull one (pair, half, cell) statistic block, failing loudly on anything missing."""
    key = _pair_key(columns)
    pair_evidence = evidence.get(tuple(columns))
    if pair_evidence is None:
        raise ValueError(f"no evidence for allowlisted pair {key}")
    half_evidence = pair_evidence.get(half)
    if half_evidence is None:
        raise ValueError(f"no evidence for allowlisted pair {key} in half '{half}'")
    stats = half_evidence.get(cell)
    if stats is None:
        raise ValueError(f"no evidence for allowlisted pair {key}, half '{half}', cell '{cell}'")
    for field in _REQUIRED_STAT_KEYS:
        if field not in stats:
            raise ValueError(f"evidence for {key} / '{half}' / cell '{cell}' is missing '{field}'")
    low, high = stats["ci_90"]
    if low is None or high is None or low != low or high != high:  # NaN-safe
        raise ValueError(f"evidence for {key} / '{half}' / cell '{cell}' has an undefined 90% interval")
    return {
        "point_estimate": _round(stats["point_estimate"]),
        "ci_90": {"low": _round(low), "high": _round(high)},
        "n_eff": int(stats["n_eff"]),
        "n_bootstrap_basis": int(stats.get("n_bootstrap_basis", stats["n_eff"])),
    }


def _build_cell(evidence: Evidence, columns: Tuple[str, str], cell: str) -> Dict[str, Any]:
    halves = {half: _read_half_stats(evidence, columns, half, cell) for half in HALF_KEYS}
    lows = [halves[half]["ci_90"]["low"] for half in HALF_KEYS]
    highs = [halves[half]["ci_90"]["high"] for half in HALF_KEYS]
    points = [halves[half]["point_estimate"] for half in HALF_KEYS]
    return {
        "label": CELL_LABELS[cell],
        "expected_range": {"low": _round(min(lows)), "high": _round(max(highs))},
        "point_estimate": _round(sum(points) / len(points)),
        "n_eff": sum(halves[half]["n_eff"] for half in HALF_KEYS),
        "halves": halves,
    }


def build_priors_document(
    evidence: Evidence,
    *,
    macro_matrix_path: Union[str, Path],
    global_states_path: Union[str, Path],
    generated_at: str = CATALOG_DATE,
    split_date: str = "2018-01-01",
    observation_step_days: int = 21,
    bootstrap_resamples: int = 2000,
    bootstrap_ci_level: float = 0.9,
    allowlist: Sequence[Mapping[str, Any]] = PRIORS_ALLOWLIST,
) -> Dict[str, Any]:
    """Assemble the conditional priors contract from already-computed OOS evidence.

    Pure: no disk, no pandas, no HMM. ``evidence`` is indexed as
    ``evidence[(column_x, column_y)][half_key][cell_key]`` and each leaf carries
    ``point_estimate``, ``ci_90`` as a ``(low, high)`` pair, ``n_eff`` and optionally
    ``n_bootstrap_basis``.

    Only combinations named in ``allowlist`` are emitted; evidence for anything else is
    read but never exported. A missing statistic for an allowlisted combination raises
    ``ValueError`` rather than silently shipping a partial contract.
    """
    priors = []
    for entry in allowlist:
        columns = tuple(entry["columns"])
        cells = {cell: _build_cell(evidence, columns, cell) for cell in entry["cells"]}
        priors.append(
            {
                "key": _pair_key(columns),
                "columns": {"x": columns[0], "y": columns[1]},
                "conditioned_on": entry["conditioned_on"],
                "verdict": entry["verdict"],
                "cells": cells,
            }
        )

    emitted_cells = {cell for entry in priors for cell in entry["cells"]}
    return {
        "schema_version": SCHEMA_VERSION,
        "catalog_version": CATALOG_VERSION,
        "generated_at": generated_at,
        "producer": "tfactory examples/macro_regime_catalog_oos_check.py",
        "source": {
            "macro_matrix_path": str(macro_matrix_path),
            "global_states_path": str(global_states_path),
            "global_states_preset": GLOBAL_STATES_PRESET,
            "global_states_features": list(GLOBAL_FEATURES),
            "global_states_start": GLOBAL_FEATURES_START,
        },
        "method": {
            "observation_step_days": observation_step_days,
            "split_date": split_date,
            "halves": {
                "calibration": {"start": None, "end": split_date, "end_inclusive": False},
                "test": {"start": split_date, "end": None, "end_inclusive": False},
            },
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_ci_level": bootstrap_ci_level,
            "decimals": DECIMALS,
            "point_estimate_rule": (
                "mean Pearson correlation over the 21 non-overlapping offsets of every 21st business day"
            ),
            "bootstrap_basis_rule": (
                "percentile bootstrap over offset 0 only; n_bootstrap_basis is that offset's "
                "observation count, n_eff is the maximum count across the 21 offsets"
            ),
            "expected_range_rule": (
                "union of the two halves' 90% bootstrap intervals: min of the lower bounds, max of the upper bounds"
            ),
            "cell_point_estimate_rule": (
                "unweighted mean of the two halves' point estimates, so each regime era "
                "counts once regardless of sample size"
            ),
            "cell_n_eff_rule": "sum of the two halves' non-overlapping observation counts",
        },
        "cell_labels": {cell: CELL_LABELS[cell] for cell in sorted(emitted_cells)},
        "priors": priors,
    }


def write_priors_document(document: Mapping[str, Any], path: Union[str, Path]) -> Path:
    """Write ``document`` as UTF-8 JSON, creating parent directories. Thin shell."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return target
