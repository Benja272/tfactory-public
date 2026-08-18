"""Baseline artifacts: persisted before/after evidence for the change.

B0 is measured in P0 against the as-shipped (pre-contract) engine. B1 is measured
in P1 against the causal engine, at an otherwise identical config. Every later
phase compares against B1, never B0 (SC10).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from src.simulation.calibration.report_types import GranularityResult

VALID_ENGINE_CONTRACT_IDS = frozenset({"pre_contract", "contract_a_v1"})


@dataclass(frozen=True)
class GateMeasurement:
    """One gate's measured empirical level, persisted inside a BaselineArtifact.

    ``b`` is the resample count (permutation/bootstrap replicates) the gate
    itself was configured with for each study replicate — distinct from
    ``n_sim``, which is the number of *study replicates* (each running the
    gate once, at ``b`` resamples). ``b`` is ``None`` for a gate with no
    resample count at all — e.g. a parametric test such as ``scipy.stats``'s
    ``ttest_1samp`` has no B to report; recording another gate's B there would
    misattribute a resample count the gate never used. ``n_attempted`` and
    ``n_not_validatable`` make the NOT_VALIDATABLE exclusion visible: ``n_sim``
    is the valid subset used for ``measured_level``, out of ``n_attempted``
    total replicates run, with ``n_not_validatable`` dropped. A caveat:
    dropping NOT_VALIDATABLE replicates from the denominator assumes their
    occurrence is uncorrelated with the null being tested — if
    NOT_VALIDATABLE were itself more likely under specific null draws, the
    remaining subset would no longer be a faithful sample of the gate's
    behavior.
    """

    gate_name: str
    verdict: str
    p_value: Optional[float]
    measured_level: float
    n_reject: int
    n_sim: int
    seed: int
    tier: str
    ci_lower: float
    ci_upper: float
    alpha: float
    n_attempted: int
    n_not_validatable: int
    b: Optional[int] = None


@dataclass(frozen=True)
class UnmeasuredGateNote:
    """An explicit, typed record that a gate was NOT measured in this baseline —
    never a silent omission. ``reason`` must state why (no formal gate exists,
    no natural alpha to compare against, tractability, etc.)."""

    gate_name: str
    reason: str


@dataclass(frozen=True)
class BaselineArtifact:
    """Persisted per-gate calibration baseline for one engine contract."""

    engine_contract_id: str
    git_sha: str
    created_at: str
    gates: Tuple[GateMeasurement, ...]
    granularity: Tuple[GranularityResult, ...] = ()
    unmeasured_gates: Tuple[UnmeasuredGateNote, ...] = ()

    def __post_init__(self) -> None:
        if self.engine_contract_id not in VALID_ENGINE_CONTRACT_IDS:
            raise ValueError(
                f"engine_contract_id must be one of {sorted(VALID_ENGINE_CONTRACT_IDS)}, "
                f"got {self.engine_contract_id!r}"
            )


@dataclass(frozen=True)
class GateDelta:
    """The measured level change for one gate between two baselines."""

    gate_name: str
    level_before: float
    level_after: float
    delta: float


@dataclass(frozen=True)
class BaselineDelta:
    """The isolated, attributable cost between two baseline artifacts.

    ``only_in_before`` / ``only_in_after`` name gates present in only one of
    the two baselines — dropped from ``gate_deltas`` because no delta can be
    computed for them, but recorded explicitly rather than silently omitted.
    """

    before_contract: str
    after_contract: str
    gate_deltas: Tuple[GateDelta, ...]
    only_in_before: Tuple[str, ...] = ()
    only_in_after: Tuple[str, ...] = ()


def _gate_measurement_to_dict(gate: GateMeasurement) -> dict:
    return {
        "gate_name": gate.gate_name,
        "verdict": gate.verdict,
        "p_value": gate.p_value,
        "measured_level": gate.measured_level,
        "n_reject": gate.n_reject,
        "n_sim": gate.n_sim,
        "seed": gate.seed,
        "tier": gate.tier,
        "ci_lower": gate.ci_lower,
        "ci_upper": gate.ci_upper,
        "alpha": gate.alpha,
        "b": gate.b,
        "n_attempted": gate.n_attempted,
        "n_not_validatable": gate.n_not_validatable,
    }


def _gate_measurement_from_dict(d: dict) -> GateMeasurement:
    return GateMeasurement(
        gate_name=d["gate_name"],
        verdict=d["verdict"],
        p_value=d["p_value"],
        measured_level=d["measured_level"],
        n_reject=d["n_reject"],
        n_sim=d["n_sim"],
        seed=d["seed"],
        tier=d["tier"],
        ci_lower=d["ci_lower"],
        ci_upper=d["ci_upper"],
        alpha=d["alpha"],
        b=d["b"],
        n_attempted=d["n_attempted"],
        n_not_validatable=d["n_not_validatable"],
    )


def _granularity_to_dict(g: GranularityResult) -> dict:
    return {
        "window_bars": g.window_bars,
        "b": g.b,
        "distinct_count": g.distinct_count,
        "alpha": g.alpha,
        "resolves_alpha": g.resolves_alpha,
        "generator_id": g.generator_id,
        "seed": g.seed,
    }


def _granularity_from_dict(d: dict) -> GranularityResult:
    return GranularityResult(
        window_bars=d["window_bars"],
        b=d["b"],
        distinct_count=d["distinct_count"],
        alpha=d["alpha"],
        resolves_alpha=d["resolves_alpha"],
        generator_id=d["generator_id"],
        seed=d["seed"],
    )


def _unmeasured_gate_to_dict(u: UnmeasuredGateNote) -> dict:
    return {"gate_name": u.gate_name, "reason": u.reason}


def _unmeasured_gate_from_dict(d: dict) -> UnmeasuredGateNote:
    return UnmeasuredGateNote(gate_name=d["gate_name"], reason=d["reason"])


def save_baseline(artifact: BaselineArtifact, path: Path) -> None:
    """Persist a BaselineArtifact as JSON."""
    payload = {
        "engine_contract_id": artifact.engine_contract_id,
        "git_sha": artifact.git_sha,
        "created_at": artifact.created_at,
        "gates": [_gate_measurement_to_dict(g) for g in artifact.gates],
        "granularity": [_granularity_to_dict(g) for g in artifact.granularity],
        "unmeasured_gates": [_unmeasured_gate_to_dict(u) for u in artifact.unmeasured_gates],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def load_baseline(path: Path) -> BaselineArtifact:
    """Load a BaselineArtifact previously persisted with save_baseline."""
    payload = json.loads(path.read_text())
    return BaselineArtifact(
        engine_contract_id=payload["engine_contract_id"],
        git_sha=payload["git_sha"],
        created_at=payload["created_at"],
        gates=tuple(_gate_measurement_from_dict(g) for g in payload["gates"]),
        granularity=tuple(_granularity_from_dict(g) for g in payload.get("granularity", [])),
        unmeasured_gates=tuple(_unmeasured_gate_from_dict(u) for u in payload.get("unmeasured_gates", [])),
    )


def compare_baselines(before: BaselineArtifact, after: BaselineArtifact) -> BaselineDelta:
    """Compute the per-gate measured-level delta between two baseline artifacts."""
    before_by_name = {g.gate_name: g for g in before.gates}
    after_by_name = {g.gate_name: g for g in after.gates}
    shared_names = sorted(set(before_by_name) & set(after_by_name))
    only_in_before = tuple(sorted(set(before_by_name) - set(after_by_name)))
    only_in_after = tuple(sorted(set(after_by_name) - set(before_by_name)))

    gate_deltas = tuple(
        GateDelta(
            gate_name=name,
            level_before=before_by_name[name].measured_level,
            level_after=after_by_name[name].measured_level,
            delta=after_by_name[name].measured_level - before_by_name[name].measured_level,
        )
        for name in shared_names
    )
    return BaselineDelta(
        before_contract=before.engine_contract_id,
        after_contract=after.engine_contract_id,
        gate_deltas=gate_deltas,
        only_in_before=only_in_before,
        only_in_after=only_in_after,
    )
