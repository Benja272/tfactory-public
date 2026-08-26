"""Typed result objects owned by individual validation layers.

`src/core/result_types/` carries the result types shared with `TesterCore`'s
legacy entry points. This package carries the result types a validation LAYER
owns outright, so a layer redesign can extend its own result object without
touching a shared module every other phase also depends on.
"""

from .monkey_test_results import (
    ExposureSegment,
    LayoutInvariants,
    MonkeyPlacementResults,
    PlacementAlgorithm,
    ScoredColumns,
    ScoringProvenance,
    SegmentDecomposition,
)
from .wf_permutation_results import (
    OOSWindowArtifact,
    PooledOOSPermutationResult,
    WindowNullResult,
    WindowRefusalReason,
)

__all__ = [
    "ExposureSegment",
    "LayoutInvariants",
    "MonkeyPlacementResults",
    "OOSWindowArtifact",
    "PlacementAlgorithm",
    "PooledOOSPermutationResult",
    "ScoredColumns",
    "ScoringProvenance",
    "SegmentDecomposition",
    "WindowNullResult",
    "WindowRefusalReason",
]
