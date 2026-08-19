"""Algorithm token registry for persistent-cache invalidation (D3).

Each phase that changes a cached statistic's algorithm registers its own
token by CALLING ``register_algo_token(...)`` from a module it already
owns — never by editing this file or ``fingerprint.py`` directly. This is
what keeps two phases in the same wave, both invalidating cached
statistics, collision-free under the exclusive-ownership manifest.

``fingerprint.py`` folds the full registered token set into ``config_hash``.
A missing or stale registration can therefore only cause an extra cache
MISS (safe), never a stale HIT (unsafe) — the failure mode is asymmetric
by construction.

This module is intentionally free of imports from any other tfactory
package (stdlib only) so importing it can never participate in an import
cycle, regardless of which module registers a token.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

_REGISTRY: Dict[str, "AlgoToken"] = {}


@dataclass(frozen=True)
class AlgoToken:
    """One registered algorithm token: a name and its current version."""

    name: str
    version: str


def register_algo_token(name: str, version: str) -> None:
    """Register (or re-register) an algorithm token.

    Idempotent and re-import-safe: calling this twice with the same
    ``name`` simply overwrites the recorded ``version``, so a module can
    call it unconditionally at import time.

    Args:
        name: Stable identifier for the algorithm/statistic (e.g.
            ``"execution_contract"``).
        version: The current version string (e.g. ``"contract_a_v1"``).
            Bump this whenever the algorithm's cached OUTPUT would change
            for the same inputs.
    """
    _REGISTRY[name] = AlgoToken(name=name, version=version)


def registered_tokens() -> Tuple[AlgoToken, ...]:
    """Frozen, deterministically ordered snapshot of every registered token.

    Ordering is by ``name`` so the snapshot — and therefore any hash
    derived from it — is stable across import order and process runs.
    """
    return tuple(sorted(_REGISTRY.values(), key=lambda token: token.name))
