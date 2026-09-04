"""Portfolio permutation group semantics (PP1).

NEW leaf module — deliberately NOT `config_classes.py`: `simulation` importing
`validation` would extend the cache<->validation circular-import danger zone
(see `src/core/cache/fingerprint.py`'s `TYPE_CHECKING` guard for the existing
danger zone this avoids joining).
"""

from enum import Enum


class PermutationScheme(Enum):
    """How permutation indices are drawn across a multi-asset panel.

    `TIME_ALIGNED_JOINT` is the default for every aggregate statistic: one
    shared draw applied to every asset, preserving cross-asset covariance
    exactly. `INDEPENDENT_PER_ASSET` is opt-in only — valid only under the
    (usually false) assumption of cross-asset independence.
    `CROSS_SECTIONAL_LABELS` is reserved and not implemented in v1.
    """

    TIME_ALIGNED_JOINT = "time_aligned_joint"
    INDEPENDENT_PER_ASSET = "independent_per_asset"
    CROSS_SECTIONAL_LABELS = "cross_sectional_labels"
