"""Machine-readable export of the current macro-regime observation.

:mod:`src.analysis.conditional_priors` ships what a cell is *expected* to look like.
This module ships what is *actually* observed right now: the current macro-regime cell
plus the trailing 21-day correlations for exactly the pairs the priors allowlist covers.
macro-pipeline's ``regime_context`` report section reads both and flags an observed correlation
that sits outside its cell's expected range; until now it received the cell and the
observed values from its caller, which meant the numbers had no producer.

Two things matter here and nothing else:

* the pair list is DERIVED from :data:`~src.analysis.conditional_priors.PRIORS_ALLOWLIST`
  (see :func:`observed_pairs`), so the two documents can never drift apart;
* :data:`COMPARABILITY_TEMPLATE` — the honesty this export exists to carry. The priors
  ranges come from non-overlapping observations; this value is a trailing window of
  overlapping daily ones, and the document says so in prose rather than leaving a reader
  to compare two numbers that were not built the same way.

:func:`build_observation_document` is pure (already-computed values in, dict out — no
pandas, no disk, no HMM); the pandas side lives in :mod:`src.analysis.regime_cell`.
"""

import json
import math
import operator
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple, Union

from src.analysis.conditional_priors import (
    CATALOG_VERSION,
    CELL_LABELS,
    DECIMALS,
    GLOBAL_STATES_PRESET,
    PRIORS_ALLOWLIST,
)
from src.analysis.macro_regime import GLOBAL_FEATURES, GLOBAL_FEATURES_START
from src.analysis.regime_cell import (
    BRECHA_EDGES,
    GLOBAL_STATE_KEYS,
    PERSIST,
    RIESGO_EDGES,
)

__all__ = [
    "COMPARABILITY_TEMPLATE",
    "DEFAULT_WINDOW_BUSINESS_DAYS",
    "MIN_COVERAGE_RATIO",
    "OBSERVATION_STEP_DAYS",
    "SCHEMA_VERSION",
    "build_observation_document",
    "observed_pairs",
    "write_observation_document",
]

SCHEMA_VERSION = 1
DEFAULT_WINDOW_BUSINESS_DAYS = 252
OBSERVATION_STEP_DAYS = 21
# A pair whose window is emptier than this is not exported at all: an observed correlation
# that quietly rests on half the requested window is exactly the kind of number this
# contract exists to prevent. The surviving shortfall is still carried as ``n_rows``.
MIN_COVERAGE_RATIO = 0.9

PRODUCER = "tfactory examples/macro_regime_conditional_table.py"

COMPARABILITY_TEMPLATE = (
    "This observed value is NOT measured the same way as the expected range it is compared against. "
    "The conditional priors ranges come from non-overlapping 21-business-day observations: every "
    "21st business day, so no two observations share a day. This value is a Pearson correlation over "
    "the trailing {window} business days of the daily 21-business-day series, where consecutive rows "
    "overlap in 20 of their 21 days. About {n_eff} independent observations sit behind it "
    "({window} business days / {step}), not {window}. Read it accordingly: a single reading outside "
    "its cell's expected range is weak evidence, not a signal, and the overlap means the observed "
    "correlation is far less precise than a count of daily rows suggests. Repeated readings outside "
    "the range across successive months carry the weight one reading does not."
)

_REQUIRED_OBSERVATION_KEYS = ("observed_value", "window_start", "window_end", "n_rows")
_REQUIRED_CELL_KEYS = ("as_of", "global_state", "days_in_current_state", "riesgo_pais_bucket", "brecha_bucket")


def _round(value: float) -> float:
    return round(float(value), DECIMALS)


def _pair_key(columns: Sequence[str]) -> str:
    return f"{columns[0]}~{columns[1]}"


def observed_pairs(allowlist: Sequence[Mapping[str, Any]] = PRIORS_ALLOWLIST) -> Tuple[Tuple[str, str], ...]:
    """The column pairs to observe, in allowlist order, deduplicated.

    Derived, never re-typed: an entry added to or removed from the priors allowlist changes
    what this document reports, in the same commit, without touching this module.
    """
    pairs: list = []
    for entry in allowlist:
        columns = tuple(entry["columns"])
        if columns not in pairs:
            pairs.append(columns)
    return tuple(pairs)


def _effective_observations(window_business_days: int) -> int:
    return window_business_days // OBSERVATION_STEP_DAYS


def _read_cell(cell: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and shape the cell block, failing loudly on anything unscored."""
    for field in _REQUIRED_CELL_KEYS:
        if field not in cell:
            raise ValueError(f"cell is missing '{field}'")

    state = cell["global_state"]
    # operator.index accepts numpy integers, which is what a states CSV yields, and rejects
    # bools, floats and strings — a float state would mean the caller interpolated one.
    if isinstance(state, bool):
        raise ValueError(f"global state is not scored for as_of {cell['as_of']!r}: got {state!r}")
    try:
        state = operator.index(state)
    except TypeError:
        raise ValueError(f"global state is not scored for as_of {cell['as_of']!r}: got {state!r}") from None
    if not 0 <= state < len(GLOBAL_STATE_KEYS):
        raise ValueError(f"global state {state} is outside the {len(GLOBAL_STATE_KEYS)} walk-forward states")

    for field, name in (("riesgo_pais_bucket", "riesgo país"), ("brecha_bucket", "brecha")):
        if not cell[field]:
            raise ValueError(f"local {name} bucket is not confirmed for as_of {cell['as_of']!r}")

    key = GLOBAL_STATE_KEYS[state]
    return {
        "as_of": str(cell["as_of"]),
        "global_state": {"key": key, "label": CELL_LABELS[key]},
        "days_in_current_state": int(cell["days_in_current_state"]),
        "local": {
            "riesgo_pais": str(cell["riesgo_pais_bucket"]),
            "brecha": str(cell["brecha_bucket"]),
        },
    }


def _read_observation(
    observations: Mapping[Tuple[str, str], Mapping[str, Any]],
    columns: Tuple[str, str],
    window_business_days: int,
) -> Dict[str, Any]:
    """Validate and shape one pair's observation."""
    key = _pair_key(columns)
    observation = observations.get(tuple(columns))
    if observation is None:
        raise ValueError(f"no observation for allowlisted pair {key}")
    for field in _REQUIRED_OBSERVATION_KEYS:
        if field not in observation:
            raise ValueError(f"observation for {key} is missing '{field}'")

    value = observation["observed_value"]
    if value is None or value != value:  # NaN-safe
        raise ValueError(f"observation for {key} has an undefined correlation over the requested window")

    n_rows = int(observation["n_rows"])
    minimum = math.ceil(window_business_days * MIN_COVERAGE_RATIO)
    if n_rows < minimum:
        raise ValueError(
            f"observation for {key} covers only {n_rows} of {window_business_days} business days "
            f"(minimum {minimum}); refusing to export a correlation over a window this incomplete"
        )

    return {
        "key": key,
        "columns": {"x": columns[0], "y": columns[1]},
        "observed_value": _round(value),
        "window_business_days": window_business_days,
        "window_start": str(observation["window_start"]),
        "window_end": str(observation["window_end"]),
        "n_eff": _effective_observations(window_business_days),
        "n_rows": n_rows,
    }


def build_observation_document(
    cell: Mapping[str, Any],
    observations: Mapping[Tuple[str, str], Mapping[str, Any]],
    *,
    macro_matrix_path: Union[str, Path],
    global_states_path: Union[str, Path],
    generated_at: str,
    window_business_days: int = DEFAULT_WINDOW_BUSINESS_DAYS,
    persist_business_days: int = PERSIST,
    allowlist: Sequence[Mapping[str, Any]] = PRIORS_ALLOWLIST,
) -> Dict[str, Any]:
    """Assemble the regime observation contract from already-computed values.

    Pure: no disk, no pandas, no HMM. ``cell`` carries ``as_of``, ``global_state`` (the
    integer walk-forward state), ``days_in_current_state`` and the two confirmed bucket
    labels. ``observations`` is indexed as ``observations[(column_x, column_y)]`` and each
    leaf carries ``observed_value``, ``window_start``, ``window_end`` and ``n_rows`` (the
    non-NaN row count actually used).

    Exactly the pairs in ``allowlist`` are emitted, so this document's keys are the priors
    document's keys. A missing pair, an undefined correlation, an unscored global state, an
    unconfirmed bucket or a window emptier than :data:`MIN_COVERAGE_RATIO` raises
    ``ValueError`` rather than shipping a partial or interpolated document.
    """
    if window_business_days < OBSERVATION_STEP_DAYS:
        raise ValueError(
            f"window of {window_business_days} business days is shorter than one "
            f"{OBSERVATION_STEP_DAYS}-day observation"
        )

    entries = [_read_observation(observations, columns, window_business_days) for columns in observed_pairs(allowlist)]

    return {
        "schema_version": SCHEMA_VERSION,
        "catalog_version": CATALOG_VERSION,
        "generated_at": generated_at,
        "producer": PRODUCER,
        "source": {
            "macro_matrix_path": str(macro_matrix_path),
            "global_states_path": str(global_states_path),
            "global_states_preset": GLOBAL_STATES_PRESET,
            "global_states_features": list(GLOBAL_FEATURES),
            "global_states_start": GLOBAL_FEATURES_START,
        },
        "method": {
            "window_business_days": window_business_days,
            "observation_step_days": OBSERVATION_STEP_DAYS,
            "persist_business_days": persist_business_days,
            "min_coverage_ratio": MIN_COVERAGE_RATIO,
            "decimals": DECIMALS,
            "correlation_rule": (
                f"Pearson correlation over the trailing {window_business_days} business days of the matrix, "
                "ending at cell.as_of, on the daily 21-business-day series; rows where either column is NaN "
                "are dropped pairwise"
            ),
            "n_eff_rule": (
                f"window_business_days // {OBSERVATION_STEP_DAYS}: the number of non-overlapping "
                "21-day observations the window could hold"
            ),
            "coverage_rule": (
                f"n_rows is the non-NaN row count actually used; a pair covering less than "
                f"{MIN_COVERAGE_RATIO:.0%} of the requested window is not exported at all"
            ),
            "local_bucket_rule": (
                f"riesgo país level bucketed at {RIESGO_EDGES} and brecha level at {BRECHA_EDGES}; a bucket "
                f"change is confirmed only after {persist_business_days} consecutive business days in the new "
                "bucket, and a NaN level carries the last confirmed bucket forward"
            ),
            "global_state_rule": (
                "walk-forward HMM state from the GLOBAL_FEATURES preset, relabeled ascending by stress; "
                "as_of is the last matrix row that carries a state"
            ),
            "comparability_note": COMPARABILITY_TEMPLATE.format(
                window=window_business_days,
                n_eff=_effective_observations(window_business_days),
                step=OBSERVATION_STEP_DAYS,
            ),
        },
        "cell": _read_cell(cell),
        "observations": entries,
    }


def write_observation_document(document: Mapping[str, Any], path: Union[str, Path]) -> Path:
    """Write ``document`` as UTF-8 JSON, creating parent directories. Thin shell."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return target
