"""Typed result objects owned by individual validation layers.

`src/core/result_types/` carries the result types shared with `TesterCore`'s
legacy entry points. This package carries the result types a validation LAYER
owns outright, so a layer redesign can extend its own result object without
touching a shared module every other phase also depends on.
"""

from src.core.validation.results.monkey_test_results import (
    ExposureSegment,
    LayoutInvariants,
    MonkeyPlacementResults,
    PlacementAlgorithm,
    ScoredColumns,
    ScoringProvenance,
    SegmentDecomposition,
)
from src.core.validation.results.permutation_results import PermutationFidelityResults
from src.core.validation.results.walk_forward_results import L3_PANEL_STATUS, ConsistencyPanel
from src.core.validation.results.wf_permutation_results import (
    COMPOSITE_NULL_DECLARATION,
    NARROW_NULL_SCOPE,
    POOLED_STATISTIC,
    OOSWindowArtifact,
    PooledOOSPermutationResult,
    PooledOOSVerdict,
    PooledRefusalReason,
    PooledVerdict,
    WindowNullResult,
    WindowRefusalReason,
)

__all__ = [
    "COMPOSITE_NULL_DECLARATION",
    "ConsistencyPanel",
    "ExposureSegment",
    "L3_PANEL_STATUS",
    "LayoutInvariants",
    "MonkeyPlacementResults",
    "NARROW_NULL_SCOPE",
    "OOSWindowArtifact",
    "POOLED_STATISTIC",
    "PlacementAlgorithm",
    "PermutationFidelityResults",
    "PooledOOSPermutationResult",
    "PooledOOSVerdict",
    "PooledRefusalReason",
    "PooledVerdict",
    "ScoredColumns",
    "ScoringProvenance",
    "SegmentDecomposition",
    "WindowNullResult",
    "WindowRefusalReason",
]
