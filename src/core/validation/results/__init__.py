"""Typed result objects owned by individual validation layers.

`src/core/result_types/` carries the result types shared with `TesterCore`'s
legacy entry points. This package carries the result types a validation LAYER
owns outright, so a layer redesign can extend its own result object without
touching a shared module every other phase also depends on.
"""

from .monkey_test_results import (
    BlockDecomposition,
    MonkeyPlacementResults,
    PlacementAlgorithm,
    PositionBlock,
    ScoredColumns,
    ScoringProvenance,
)

__all__ = [
    "BlockDecomposition",
    "MonkeyPlacementResults",
    "PlacementAlgorithm",
    "PositionBlock",
    "ScoredColumns",
    "ScoringProvenance",
]
