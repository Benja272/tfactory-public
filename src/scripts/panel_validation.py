"""Panel (multi-asset) validation run: orchestrator layers 1-5, HTML report and JSON summary.

Pure and network-free: callers hand over already-fetched, aligned `OHLCData` markets.
Persistent caching is never used (the orchestrator refuses it with a universe).
"""

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.panel_effective_sample import PanelEffectiveSample, approximate_effective_sample
from src.core.result_types.optimization_results import PanelOptimizationLayerResult
from src.core.validation.base.config_classes import (
    PermutationLayerConfig,
    PortfolioValidationConfig,
    WalkForwardLayerConfig,
    WFPermutationLayerConfig,
)
from src.core.validation.layers.permutation_layer import MAX_INVALID_PERMUTATION_FRACTION
from src.core.validation.layers.position_sizing_layer import PortfolioPositionSizingResult
from src.core.validation.layers.walk_forward_layer import PortfolioConsistencyPanelResult
from src.core.validation.layers.wf_permutation_layer import (
    PANEL_MAX_INVALID_REPLICATE_FRACTION,
    PortfolioPooledResult,
)
from src.core.validation.orchestrator import ValidationOrchestrator
from src.core.validation.results.permutation_results import PortfolioPermutationLayerResult
from src.core.validation.results.wf_permutation_results import PooledRefusalReason
from src.preprocessing import MultiMarketOHLC, OHLCData
from src.visualization.generators.portfolio_validation_generator import PortfolioValidationReportGenerator

PANEL_LAYER_NUMBERS = (1, 2, 3, 4, 5)
PANEL_HTML_NAME = "panel_validation_report.html"
PANEL_JSON_NAME = "panel_summary.json"
MIN_PANEL_ASSETS = 2
INSAMPLE_RATIO = 0.60
DEFAULT_PANEL_ALPHA = 0.05
"""Significance level of the gated panel layers (2 and 4) unless the caller sets one."""

STATUS_DESCRIPTIVE = "DESCRIPTIVE"
STATUS_DIAGNOSTIC = "DIAGNOSTIC"
STATUS_DIAGNOSTIC_REFUSED = "DIAGNOSTIC_REFUSED"


class DesignLeakageError(ValueError):
    """A symbol used to design the strategy is also in the validated universe."""


def require_disjoint_design_symbols(design_symbols: List[str], validated_symbols: List[str]) -> None:
    """Refuse a validated universe that contains any design symbol.

    Raises:
        DesignLeakageError: naming every symbol present in both sets.
    """
    leaked = sorted(set(design_symbols) & set(validated_symbols))
    if leaked:
        raise DesignLeakageError(
            f"Design symbols {leaked} are also in the validated universe {validated_symbols}: a strategy "
            "tuned on a symbol cannot be validated on it."
        )


def _finite_or_none(value: Optional[float]) -> Optional[float]:
    """JSON has no NaN: a non-finite statistic is stored as null (the degenerate flag explains why)."""
    if value is None or not math.isfinite(value):
        return None
    return float(value)


@dataclass
class PanelLayerConfigs:
    """Per-layer configs for a panel run. Layer 1 and Layer 5 take no config."""

    permutation: PermutationLayerConfig = field(default_factory=PermutationLayerConfig)
    walk_forward: WalkForwardLayerConfig = field(default_factory=WalkForwardLayerConfig)
    wf_permutation: WFPermutationLayerConfig = field(default_factory=WFPermutationLayerConfig)

    def with_alpha(self, alpha: float) -> "PanelLayerConfigs":
        """A copy whose gated layers (2 and 4) decide at `alpha`; every other field is kept.

        Layer 3 is descriptive and keeps its own config untouched.

        Raises:
            ValueError: `alpha` is not a finite level in (0, 1).
        """
        if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        return replace(
            self,
            permutation=replace(self.permutation, alpha=alpha),
            wf_permutation=replace(self.wf_permutation, alpha=alpha),
        )


@dataclass(frozen=True)
class PanelLayerStatus:
    layer: int
    name: str
    status: str
    verdict: Optional[str]
    """PASS / FAIL / NOT_VALIDATABLE for the gated layers (2 and 4); None for descriptive layers."""


@dataclass(frozen=True)
class PanelAssetTradeCount:
    symbol: str
    trade_count: int


@dataclass(frozen=True)
class PanelL1Summary:
    best_params: Dict[str, Any]
    best_objective: float
    best_trade_count: int
    min_trades_threshold: int
    n_admissible: int
    n_gated_out: int
    admissible_fraction: float
    grid_size: int
    best_per_asset_trade_counts: List[PanelAssetTradeCount]
    """In-sample trades of the selected combo per asset, in universe order; sums to `best_trade_count`."""


@dataclass(frozen=True)
class PanelL2Summary:
    p_value: Optional[float]
    n_valid: int
    n_attempted: int
    degenerate_null: bool
    alpha: float
    observed_statistic: float
    scheme: str
    n_invalid: int
    invalid_fraction: float
    max_invalid_fraction: float
    n_planned: int
    sequential_stop_h: Optional[int]
    sequential_stop_reached: bool
    p_min: float


@dataclass(frozen=True)
class PanelWindowSelectionSummary:
    period_idx: int
    admitted: bool
    params: Optional[Dict[str, Any]]
    train_objective: Optional[float]
    oos_total_return: Optional[float]
    """Window OOS portfolio total LOG return; None when the window was not admitted."""
    oos_n_bars: Optional[int]
    oos_n_trades: Optional[int]


@dataclass(frozen=True)
class PanelL3Summary:
    n_windows: int
    windows_total: int
    windows_positive: int
    pooled_oos_total_return: float
    pooled_oos_bar_count: int
    bootstrap_status: str
    selections: List[PanelWindowSelectionSummary]


@dataclass(frozen=True)
class PanelL4Summary:
    verdict: str
    p_value: Optional[float]
    n_valid: int
    n_attempted: int
    alpha: float
    observed_statistic: Optional[float]
    refusal_reason: Optional[str]
    scheme: str
    degenerate_null: bool
    invalid_fraction: float
    max_invalid_fraction: float
    p_min: float
    n_pooled_windows: int


@dataclass(frozen=True)
class PanelL5Summary:
    cohort_width: int
    politis_white_length: int
    p90_holding_period_days: float
    diagnostic_computed: bool
    diagnostic_refusal_reason: Optional[str]


@dataclass(frozen=True)
class PanelValidationSummary:
    """The JSON-facing record of one panel run."""

    strategy_name: str
    symbols: List[str]
    """The VALIDATED universe."""
    design_symbols: Optional[List[str]]
    """Symbols the strategy was designed on, disjoint from `symbols`; None when the split was not declared."""
    n_bars: int
    start_date: str
    end_date: str
    random_state: int
    layers: List[PanelLayerStatus]
    l1: PanelL1Summary
    l2: PanelL2Summary
    l3: PanelL3Summary
    l4: PanelL4Summary
    l5: PanelL5Summary
    effective_sample: PanelEffectiveSample

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2, allow_nan=False))

    @classmethod
    def from_json(cls, path: Path) -> "PanelValidationSummary":
        raw = json.loads(path.read_text())
        l3 = raw["l3"]
        return cls(
            strategy_name=raw["strategy_name"],
            symbols=raw["symbols"],
            design_symbols=raw["design_symbols"],
            n_bars=raw["n_bars"],
            start_date=raw["start_date"],
            end_date=raw["end_date"],
            random_state=raw["random_state"],
            layers=[PanelLayerStatus(**layer) for layer in raw["layers"]],
            l1=PanelL1Summary(
                **{
                    **raw["l1"],
                    "best_per_asset_trade_counts": [
                        PanelAssetTradeCount(**c) for c in raw["l1"]["best_per_asset_trade_counts"]
                    ],
                }
            ),
            l2=PanelL2Summary(**raw["l2"]),
            l3=PanelL3Summary(**{**l3, "selections": [PanelWindowSelectionSummary(**s) for s in l3["selections"]]}),
            l4=PanelL4Summary(**raw["l4"]),
            l5=PanelL5Summary(**raw["l5"]),
            effective_sample=PanelEffectiveSample(**raw["effective_sample"]),
        )


@dataclass(frozen=True)
class PanelLayerResults:
    """The five typed layer results, untouched, for in-process consumers."""

    l1: PanelOptimizationLayerResult
    l2: PortfolioPermutationLayerResult
    l3: PortfolioConsistencyPanelResult
    l4: PortfolioPooledResult
    l5: PortfolioPositionSizingResult


@dataclass(frozen=True)
class PanelValidationRunResult:
    summary: PanelValidationSummary
    results: PanelLayerResults
    html_path: Path
    json_path: Path


def _summarize_l1(l1: PanelOptimizationLayerResult, symbols: List[str]) -> PanelL1Summary:
    return PanelL1Summary(
        best_params=l1.best_params,
        best_objective=l1.best_objective,
        best_trade_count=l1.best_trade_count,
        min_trades_threshold=l1.min_trades_threshold,
        n_admissible=l1.n_admissible,
        n_gated_out=l1.n_gated_out,
        admissible_fraction=l1.n_admissible / (l1.n_admissible + l1.n_gated_out),
        grid_size=l1.n_admissible + l1.n_gated_out,
        best_per_asset_trade_counts=[
            PanelAssetTradeCount(symbol=symbol, trade_count=int(count))
            for symbol, count in zip(symbols, l1.best_per_asset_trade_counts)
        ],
    )


def _summarize_l2(l2: PortfolioPermutationLayerResult) -> PanelL2Summary:
    return PanelL2Summary(
        p_value=_finite_or_none(l2.p_value),
        n_valid=l2.n_valid,
        n_attempted=l2.n_permutations_attempted,
        degenerate_null=l2.degenerate_null,
        alpha=l2.alpha,
        observed_statistic=l2.observed_statistic,
        scheme=l2.scheme.name,
        n_invalid=l2.n_invalid,
        invalid_fraction=l2.invalid_fraction,
        max_invalid_fraction=MAX_INVALID_PERMUTATION_FRACTION,
        n_planned=l2.n_permutations_planned,
        sequential_stop_h=l2.sequential_stop_h,
        sequential_stop_reached=l2.sequential_stop_reached,
        p_min=l2.p_min,
    )


def _summarize_l3(l3: PortfolioConsistencyPanelResult) -> PanelL3Summary:
    oos_by_window = {contribution.period_idx: contribution for contribution in l3.window_oos}
    return PanelL3Summary(
        n_windows=l3.n_windows,
        windows_total=l3.windows_total,
        windows_positive=l3.windows_positive,
        pooled_oos_total_return=l3.pooled_oos_total_return,
        pooled_oos_bar_count=l3.pooled_oos_bar_count,
        bootstrap_status=l3.bootstrap_status.value,
        selections=[
            PanelWindowSelectionSummary(
                period_idx=sel.period_idx,
                admitted=sel.admitted,
                params=sel.params,
                train_objective=_finite_or_none(sel.train_objective),
                oos_total_return=_finite_or_none(oos.total_return)
                if (oos := oos_by_window.get(sel.period_idx))
                else None,
                oos_n_bars=oos.n_bars if oos else None,
                oos_n_trades=oos.n_trades if oos else None,
            )
            for sel in l3.window_selections
        ],
    )


def _summarize_l4(l4: PortfolioPooledResult) -> PanelL4Summary:
    verdict = l4.verdict
    return PanelL4Summary(
        verdict=verdict.verdict.name,
        p_value=_finite_or_none(verdict.p_value),
        n_valid=verdict.n_valid_replicates,
        n_attempted=verdict.n_attempted_replicates,
        alpha=verdict.alpha,
        observed_statistic=_finite_or_none(verdict.observed_statistic),
        refusal_reason=None if verdict.refusal_reason is None else verdict.refusal_reason.name,
        scheme=verdict.scheme_name,
        degenerate_null=verdict.refusal_reason is PooledRefusalReason.DEGENERATE_NULL,
        invalid_fraction=1.0 - verdict.n_valid_replicates / verdict.n_attempted_replicates,
        max_invalid_fraction=PANEL_MAX_INVALID_REPLICATE_FRACTION,
        p_min=verdict.p_min,
        n_pooled_windows=len(verdict.shared_index_digests),
    )


def _summarize_l5(l5: PortfolioPositionSizingResult) -> PanelL5Summary:
    return PanelL5Summary(
        cohort_width=l5.cohort_width,
        politis_white_length=l5.politis_white_length,
        p90_holding_period_days=l5.p90_holding_period_days,
        diagnostic_computed=l5.diagnostic is not None,
        diagnostic_refusal_reason=l5.diagnostic_refusal_reason,
    )


def _layer_statuses(results: PanelLayerResults, l4: PanelL4Summary, l5: PanelL5Summary) -> List[PanelLayerStatus]:
    return [
        PanelLayerStatus(1, "Panel optimization", STATUS_DESCRIPTIVE, None),
        PanelLayerStatus(2, "Panel permutation", results.l2.recommendation, results.l2.recommendation),
        PanelLayerStatus(3, "Panel walk-forward", results.l3.recommendation, None),
        PanelLayerStatus(4, "Panel pooled WF permutation", l4.verdict, l4.verdict),
        PanelLayerStatus(
            5, "Panel cohort risk", STATUS_DIAGNOSTIC if l5.diagnostic_computed else STATUS_DIAGNOSTIC_REFUSED, None
        ),
    ]


def run_panel_validation(
    markets: List[OHLCData],
    strategy_class: type,
    strategy_name: str,
    param_grid: Dict[str, List[Any]],
    output_dir: Path,
    random_state: int,
    layer_configs: Optional[PanelLayerConfigs] = None,
    design_symbols: Optional[List[str]] = None,
) -> PanelValidationRunResult:
    """Run panel layers 1-5 over aligned `markets` and write the HTML report plus JSON summary.

    Raises:
        ValueError: fewer than two markets, or calendars that are not aligned
            (the diagnostic names the offending symbols and first divergent timestamp).
        DesignLeakageError: `design_symbols` overlaps the validated universe.
    """
    if len(markets) < MIN_PANEL_ASSETS:
        raise ValueError(f"A panel run needs at least {MIN_PANEL_ASSETS} markets, got {len(markets)}")
    if design_symbols is not None:
        require_disjoint_design_symbols(design_symbols, [market.symbol for market in markets])
    MultiMarketOHLC.require_aligned_universe(markets)
    layer_configs = layer_configs or PanelLayerConfigs()

    universe = MultiMarketOHLC(markets)
    orchestrator = ValidationOrchestrator(
        data=markets[0],
        strategy_class=strategy_class,
        optimizer=None,
        enable_persistent_cache=False,
        random_state=random_state,
        universe=universe,
        portfolio_config=PortfolioValidationConfig(param_grid=param_grid),
    )
    orchestrator.configure_data_boundaries(insample_ratio=INSAMPLE_RATIO)

    l1 = orchestrator.run_layer(1)
    l2 = orchestrator.run_layer(2, config=layer_configs.permutation)
    l3 = orchestrator.run_layer(3, config=layer_configs.walk_forward)
    l4 = orchestrator.run_layer(4, config=layer_configs.wf_permutation)
    l5 = orchestrator.run_layer(5)
    results = PanelLayerResults(l1=l1, l2=l2, l3=l3, l4=l4, l5=l5)

    l4_summary = _summarize_l4(l4)
    l5_summary = _summarize_l5(l5)
    index = universe.index
    summary = PanelValidationSummary(
        strategy_name=strategy_name,
        symbols=list(universe.symbols),
        design_symbols=None if design_symbols is None else list(design_symbols),
        n_bars=len(index),
        start_date=index[0].date().isoformat(),
        end_date=index[-1].date().isoformat(),
        random_state=random_state,
        layers=_layer_statuses(results, l4_summary, l5_summary),
        l1=_summarize_l1(l1, list(universe.symbols)),
        l2=_summarize_l2(l2),
        l3=_summarize_l3(l3),
        l4=l4_summary,
        l5=l5_summary,
        effective_sample=approximate_effective_sample(l3.pooled_oos_bar_count, l5.politis_white_length),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    html_path = PortfolioValidationReportGenerator().generate_portfolio_report(
        l3,
        l4,
        l5,
        output_dir / PANEL_HTML_NAME,
        title=f"{strategy_name} panel validation",
        l1=l1,
        l2=l2,
        design_symbols=design_symbols,
    )
    json_path = output_dir / PANEL_JSON_NAME
    summary.to_json(json_path)
    return PanelValidationRunResult(summary=summary, results=results, html_path=html_path, json_path=json_path)
