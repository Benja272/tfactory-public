"""Typed Layer 3 artifacts (P4b).

Layer 3 answers a DESCRIPTIVE question — how is the out-of-sample edge spread
across the walk-forward windows — and it answers no inferential one. The
one-sample t-test and the Levene variance test it used to run as gates are
deleted (`DG7`):

* the per-window performances are not IID draws. Incremental windows share
  training data and the OOS windows are adjacent in calendar time, so the
  t-test's nominal level is not its attained one — B1 measured 0.03 against a
  nominal 0.05 with a Clopper-Pearson interval from 0.0015 to 0.13, i.e. an
  interval so wide it certifies nothing;
* Levene asks whether the variance changed between the early and late halves.
  Whatever the answer, it is not a claim about edge, and rendering it beside
  the real verdicts invited it to be read as one;
* Layer 4 then tests the SAME out-of-sample bars. Two gates over one body of
  evidence is a multiplicity cost with no matching gain.

`ConsistencyPanel` is therefore threshold-free by construction. It carries four
numbers and no boolean: a threshold with a consequence attached would be a gate
wearing a different hat, and `DG7` would be back with an extra step.
"""

import typing
from dataclasses import dataclass, fields
from typing import ClassVar, List, Sequence, Tuple

import numpy as np
from scipy import stats

from src.core.cache.algo_registry import register_algo_token
from src.core.result_types.tester_results import DESCRIPTIVE_LAYER_STATUS

# EC4/D3: Layer 3's cached OUTPUT changes for unchanged inputs — the gates are
# gone, `recommendation` is no longer a verdict, and the panel is new — so any
# persistently cached Layer 3 result computed under the old shape must
# invalidate rather than be replayed.
register_algo_token("l3_panel", "v1")

L3_PANEL_STATUS = DESCRIPTIVE_LAYER_STATUS
"""What `WalkForwardResults.recommendation` carries now.

Layer 3 is not one of the pipeline's formal gates, so it has no PASS and no
FAIL to report. The field survives because every layer result publishes a
status string that the orchestrator and the reports read; the VALUE says the
layer describes rather than decides.

The literal lives in `result_types/tester_results.py` beside the reporting
chain that has to branch on it, so the producer and the consumers cannot drift
into two spellings of the same state.
"""


def _mentions_bool(annotation: object) -> bool:
    """Whether a resolved annotation contains `bool` anywhere inside it.

    A boolean nested in a container or a union is still a badge: reading
    `flags[0]` is reading a verdict.

    `typing.get_args` of a `Literal` yields its VALUES, not types, so
    `Literal[True]` decomposes to the object `True` and a leaf-by-leaf identity
    search against `bool` walked straight past the most literal badge there is.
    Boolean-valued leaves are checked by type as well as by identity.
    """
    if annotation is bool or isinstance(annotation, bool):
        return True
    return any(_mentions_bool(argument) for argument in typing.get_args(annotation))


@dataclass(frozen=True)
class ConsistencyPanel:
    """The four descriptive indicators Layer 3 reports (4b.9).

    Every field is a measurement. None of them is compared against anything,
    none of them feeds the overall outcome, and `sign_test_p_value` in
    particular is DESCRIPTIVE: it is printed as a summary of how lopsided the
    win/loss split is, and it is deliberately not tested against a level. The
    windows it counts overlap in training data and abut in time, so its
    independence assumption does not hold well enough for it to license a
    rejection — which is exactly why it is here as a description and not as the
    replacement gate.
    """

    INDICATORS: ClassVar[Tuple[str, ...]] = (
        "fraction_positive_windows",
        "worst_window",
        "dispersion",
        "sign_test",
    )
    """The panel's contents, named. Exactly four, fixed by design."""

    n_windows: int
    """Windows carrying a finite performance. A window Layer 3 could not score
    is missing evidence, not a losing window, so it is excluded here rather
    than counted against the strategy."""
    metric_name: str
    fraction_positive_windows: float
    worst_window_performance: float
    worst_window_period: int
    """1-based period number of the weakest window, so a reader can go look at
    it instead of only knowing how bad it was."""
    dispersion: float
    """Sample standard deviation (ddof=1) of the window performances."""
    sign_test_n_positive: int
    sign_test_p_value: float
    """Upper-tail binomial probability of seeing at least this many positive
    windows out of `n_windows` under a fair coin. DESCRIPTIVE — see the class
    docstring; it is not compared against alpha anywhere."""

    @classmethod
    def from_window_performances(cls, performances: Sequence[float], metric_name: str) -> "ConsistencyPanel":
        """Build the panel from Layer 3's per-window OOS performances.

        Args:
            performances: one value per walk-forward window, in period order.
                Non-finite entries are dropped (a window Layer 3 marked not
                validatable has no performance, rather than a zero one).
            metric_name: the metric those performances are on, so the report
                never prints a scale-sensitive number without its scale.
        """
        values = np.asarray(list(performances), dtype=np.float64)
        finite_mask = np.isfinite(values)
        # Period numbers are 1-based and must survive the drop: the worst
        # window has to point back at the period a reader can open.
        periods = np.arange(1, len(values) + 1)[finite_mask]
        valid = values[finite_mask]
        n_windows = int(valid.size)

        if n_windows == 0:
            return cls(
                n_windows=0,
                metric_name=metric_name,
                fraction_positive_windows=float("nan"),
                worst_window_performance=float("nan"),
                worst_window_period=0,
                dispersion=float("nan"),
                sign_test_n_positive=0,
                sign_test_p_value=float("nan"),
            )

        n_positive = int(np.sum(valid > 0.0))
        worst_idx = int(np.argmin(valid))
        return cls(
            n_windows=n_windows,
            metric_name=metric_name,
            fraction_positive_windows=float(n_positive / n_windows),
            worst_window_performance=float(valid[worst_idx]),
            worst_window_period=int(periods[worst_idx]),
            # ddof=1: these are a sample of windows, not the population of
            # them. Undefined on a single window, which numpy reports as nan.
            dispersion=float(np.std(valid, ddof=1)) if n_windows > 1 else float("nan"),
            sign_test_n_positive=n_positive,
            sign_test_p_value=float(stats.binomtest(n_positive, n_windows, 0.5, alternative="greater").pvalue),
        )

    def describe(self) -> List[str]:
        """One human-readable line per indicator, in `INDICATORS` order.

        NaN indicators (zero or one valid window) render as "undefined" so the
        console block never prints the literal "nan", matching the template's
        `x == x` guards.
        """
        fraction = (
            f"{self.fraction_positive_windows:.1%}" if np.isfinite(self.fraction_positive_windows) else "undefined"
        )
        worst = f"{self.worst_window_performance:.4f}" if np.isfinite(self.worst_window_performance) else "undefined"
        dispersion = f"{self.dispersion:.4f}" if np.isfinite(self.dispersion) else "undefined (needs 2+ windows)"
        sign_p = f"{self.sign_test_p_value:.4f}" if np.isfinite(self.sign_test_p_value) else "undefined"
        return [
            f"positive windows: {fraction} ({self.sign_test_n_positive}/{self.n_windows})",
            f"worst window: {worst} ({self.metric_name}, period {self.worst_window_period})",
            f"dispersion across windows: {dispersion} (sd, ddof=1)",
            f"sign test (DESCRIPTIVE, not a gate): p={sign_p}",
        ]

    def __post_init__(self) -> None:
        # The panel's whole claim is that it holds no verdict. A boolean field
        # is a badge, so the invariant is enforced rather than only documented.
        #
        # `field.type` is the annotation AS WRITTEN — a string under
        # `from __future__ import annotations`, and a typing object for any
        # wrapper — so `field.type is bool` recognised exactly one spelling and
        # let `Optional[bool]`, `List[bool]` and a string "bool" straight
        # through. The annotations are resolved once and searched to the leaves.
        resolved = typing.get_type_hints(type(self))
        for field in fields(self):
            if _mentions_bool(resolved.get(field.name, field.type)):
                raise TypeError(f"ConsistencyPanel.{field.name} is a boolean — the panel carries no verdicts")
