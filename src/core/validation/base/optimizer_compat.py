"""Optimizer call-shape compatibility shared by Layers 1 and 2 (9.11/DG17).

`StrategyOptimizer.optimize()` accepts `min_trades_for_metric`; an optimizer
shaped like `HybridBayesianOptimizer` (`optimize(self, data)`, no extra
kwargs) does not. Passing the kwarg unconditionally raises a `TypeError`
inside every call that reaches such an optimizer. Originally fixed only in
Layer 2 (`permutation_layer.py::_resolve_optimizer_kwargs`, P9); Layer 1
carried the identical defect (9.11) until this module was promoted to a
shared home both layers import.
"""

import inspect
from typing import Dict


def resolve_optimizer_kwargs(optimizer: object, min_trades_threshold: int) -> Dict[str, int]:
    """Only pass ``min_trades_for_metric`` when the optimizer's own
    ``optimize`` accepts it.

    Before this guard, callers passed it unconditionally.
    ``StrategyOptimizer.optimize()`` accepts it, but an optimizer shaped like
    ``HybridBayesianOptimizer`` (``optimize(self, data)``, no extra kwargs)
    does not — every call then raised a ``TypeError`` (or, inside
    ``BaseOptimizer.optimize_multiple``'s per-dataset ``except Exception``,
    silently came back as a FAILED result). The search never actually ran.
    """
    try:
        parameters = inspect.signature(optimizer.optimize).parameters
    except (TypeError, ValueError):
        # No introspectable signature: fall back to the historical behavior
        # rather than silently dropping a threshold an optimizer might need.
        return {"min_trades_for_metric": min_trades_threshold}
    accepts_kwarg = "min_trades_for_metric" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    return {"min_trades_for_metric": min_trades_threshold} if accepts_kwarg else {}
