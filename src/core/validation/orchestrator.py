"""
ValidationOrchestrator - Modular Validation Framework

This module provides the new orchestrator that replaces the monolithic TesterCore.
Enables dependency-aware execution of individual validation layers with custom parameters.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.backtest import Backtester
from src.core.cache import StrategyCache, generate_strategy_fingerprint
from src.core.optimization import StrategyOptimizer
from src.core.result_types.optimization_results import PanelOptimizationLayerResult
from src.core.result_types.tester_results import DESCRIPTIVE_LAYER_STATUS, ComprehensiveResults
from src.core.validation.base.config_classes import (
    MonkeyTestLayerConfig,
    OptimizationLayerConfig,
    PermutationLayerConfig,
    PortfolioValidationConfig,
    PositionSizingLayerConfig,
    WalkForwardLayerConfig,
    WFPermutationLayerConfig,
)
from src.core.validation.base.execution_context import REPORT_RENDER_ERRORS, LayerExecutionContext
from src.core.validation.layers import (
    MonkeyTestLayer,
    OptimizationLayer,
    PermutationLayer,
    PositionSizingLayer,
    WalkForwardLayer,
    WFPermutationLayer,
)
from src.core.validation.layers.position_sizing_layer import PortfolioPositionSizingResult
from src.core.validation.layers.wf_permutation_layer import PortfolioPooledResult
from src.logger_instance import validation_logger
from src.preprocessing import MultiMarketOHLC, OHLCData

GATE_COMPOSITION_SUMMARY = "4 formal gates + 1 descriptive consistency panel"
"""What the pipeline actually decides with (4b.4/`VT7`).

The four gates are Layer 1 (optimization/deflation), Layer 2 (in-sample
permutation), Layer 4 (pooled OOS permutation) and Layer 5 (position sizing).
Layer 3 describes how the edge is spread across the walk-forward windows and
decides nothing. The monkey test stays an optional diagnostic outside the
count.
"""


@dataclass(frozen=True)
class OrchestratorCacheStats:
    """Utilization of the orchestrator's memory and persistent caches."""

    memory_cache_entries: int
    cached_layers: List[int]
    persistent_cache_enabled: bool
    strategy_fingerprint: Optional[str]


class ValidationOrchestrator:
    """
    Modular validation framework orchestrator.

    Replaces the monolithic TesterCore with a clean, dependency-aware
    validation system that enables individual layer execution with custom parameters.
    """

    FORMAL_GATE_LAYERS = (1, 2, 4, 5)
    """Layers whose result is a verdict the overall outcome depends on."""

    DESCRIPTIVE_PANEL_LAYERS = (3,)
    """Layers that describe and never decide (`DG7`). Their status is reported
    and deliberately excluded from every pass/fail tally: folding a panel into
    the gate accounting would reintroduce the Layer 3 gate through the
    summary instead of through the layer."""

    # Layer dependency mapping (single-asset path)
    LAYER_DEPENDENCIES = {
        1: [],  # Optimization - no dependencies
        2: [1],  # Permutation - requires Layer 1 (optimization)
        3: [1],  # Walk-forward - requires Layer 1 (optimization)
        4: [1, 3],  # WF Permutation - requires Layer 1 and 3
        5: [1, 3],  # Position sizing - requires Layer 1 and 3
        6: [1],  # Monkey test - requires Layer 1 (optional)
    }

    # Panel dependency mapping (design §3): panel Layer 1 now exists
    # (PanelGridEvaluator-backed descriptive grid search), but its output is
    # read ONLY by Layer 2 and reporting -- NEVER by Layer 3, 4 or 5. Layer 3
    # re-selects its parameters per walk-forward window from
    # `portfolio_config.param_grid` on each TRAIN span and has no dependency
    # on any layer. Layer 6 (monkey test) has no panel branch;
    # kept dependency-free here exactly as the pre-B2 panel dispatch already
    # stripped its Layer 1 dependency (no panel Layer 1 existed to depend on
    # before this change).
    PANEL_LAYER_DEPENDENCIES = {
        1: [],
        2: [1],
        3: [],
        4: [3],
        5: [3],
        6: [],
    }

    def __init__(
        self,
        data: OHLCData,
        strategy_class: type,
        optimizer: StrategyOptimizer,
        enable_persistent_cache: bool = True,
        random_state: Optional[int] = None,
        universe: Optional[MultiMarketOHLC] = None,
        portfolio_config: Optional[PortfolioValidationConfig] = None,
    ):
        """
        Initialize the validation orchestrator.

        Args:
            data: OHLCV data for validation. For a portfolio panel run, this is
                still a REQUIRED, representative single-asset `OHLCData` (e.g.
                one universe member) -- purely to satisfy `LayerExecutionContext`'s
                existing non-optional field, unused by the panel dispatch path
                (design §1 dispatch lock: avoids reordering that dataclass and
                risking every existing single-asset call site).
            strategy_class: Strategy class to validate
            optimizer: Strategy optimizer instance. Unused on the panel path
                (no portfolio grid-search optimizer exists yet), still required
                for the same reason as `data`.
            enable_persistent_cache: Enable persistent caching (single-asset
                path only in this slice -- panel runs skip fingerprinting).
            random_state: Random seed for reproducibility
            universe: Declared portfolio panel (design §1). `None` (default)
                is the single-asset dispatch lock; every existing call site is
                byte-unchanged.
            portfolio_config: Panel-wide scheme/params/weights, threaded onto
                the execution context when `universe` is set.
        """
        self.data = data
        self.strategy_class = strategy_class
        self.optimizer = optimizer
        self.random_state = random_state

        # Initialize persistent cache if enabled
        self.persistent_cache = None
        self.strategy_fingerprint = None
        if enable_persistent_cache and universe is None:
            self.persistent_cache = StrategyCache()
            optimizer_id = optimizer.optimizer_id if hasattr(optimizer, "optimizer_id") else type(optimizer).__name__
            self.strategy_fingerprint = generate_strategy_fingerprint(
                strategy_class=strategy_class.__name__,
                optimizer_id=optimizer_id,
                ohlc_data=data,
                wf_config=WalkForwardLayerConfig(),
                sizing_config=PositionSizingLayerConfig(),
            )
            validation_logger.log_operation(
                "Persistent cache enabled", f"Fingerprint: {self.strategy_fingerprint.fingerprint}"
            )

        # Initialize execution context
        self.context = LayerExecutionContext(
            data=data,
            strategy_class=strategy_class,
            optimizer=optimizer,
            persistent_cache=self.persistent_cache,
            strategy_fingerprint=self.strategy_fingerprint,
            memory_cache={},
            random_state=random_state,
            universe=universe,
            portfolio_config=portfolio_config,
        )

        # Initialize backtester instances
        self.context.backtester_insample = Backtester(commission_type="percentage")
        self.context.backtester_oos = Backtester(commission_type="percentage")

        # Initialize validation layers
        self.layers = self._initialize_layers()

        validation_logger.log_progress(f"ValidationOrchestrator initialized for {strategy_class.__name__}")
        validation_logger.log_progress(
            f"Data: {data.symbol} ({len(data.data)} rows), Cache: {'enabled' if self.persistent_cache else 'disabled'}"
        )
        validation_logger.log_progress(
            " Data boundaries not set. Use configure_data_boundaries() to set in-sample/OOS splits."
        )

    def configure_phase_reports(
        self, enable: bool = True, output_dir: Optional[Path] = None, strategy_name: Optional[str] = None
    ) -> None:
        """
        Configure phase-specific report generation.

        Args:
            enable: Whether to generate phase reports
            output_dir: Directory for report output
            strategy_name: Name of the strategy being validated
        """
        self.context.enable_phase_reports = enable
        self.context.output_dir = output_dir
        self.context.strategy_name = strategy_name or self.strategy_class.__name__

    def configure_data_boundaries(self, insample_ratio: float = 0.60, oos_start_ratio: Optional[float] = None) -> None:
        """
        Configure data boundaries for in-sample and out-of-sample testing.

        Args:
            insample_ratio: Ratio of data to use for in-sample testing (0.0-1.0)
            oos_start_ratio: Ratio where OOS testing starts (defaults to insample_ratio)
        """
        if not (0.0 < insample_ratio < 1.0):
            raise ValueError(f"insample_ratio must be between 0.0 and 1.0, got {insample_ratio}")

        if oos_start_ratio is None:
            oos_start_ratio = insample_ratio

        if not (0.0 <= oos_start_ratio < 1.0):
            raise ValueError(f"oos_start_ratio must be between 0.0 and 1.0, got {oos_start_ratio}")

        # Calculate data boundaries
        total_rows = len(self.data.data)
        insample_end = max(1, int(total_rows * insample_ratio))
        oos_start = max(1, int(total_rows * oos_start_ratio))

        self.context.data_boundaries = {
            "total_rows": total_rows,
            "insample_start": 0,
            "insample_end": insample_end,
            "oos_start": oos_start,
            "oos_end": total_rows,
        }

        validation_logger.log_progress("Data boundaries configured:")
        validation_logger.log_progress(f"In-sample: {insample_end} rows ({insample_ratio * 100:.1f}% of data)")
        validation_logger.log_progress(
            f"OOS: {total_rows - oos_start} rows ({(1 - oos_start_ratio) * 100:.1f}% of data)"
        )

    def _initialize_layers(self) -> Dict[int, Any]:
        """Initialize all validation layers."""
        return {
            1: OptimizationLayer(),
            2: PermutationLayer(),
            3: WalkForwardLayer(),
            4: WFPermutationLayer(),
            5: PositionSizingLayer(),
            6: MonkeyTestLayer(),
        }

    def get_layer_dependencies(self, layer_number: int) -> List[int]:
        """
        Get required prerequisite layers for a given layer.

        Args:
            layer_number: Layer number (1-6)

        Returns:
            List of prerequisite layer numbers
        """
        if layer_number not in self.LAYER_DEPENDENCIES:
            raise ValueError(f"Invalid layer number: {layer_number}. Must be 1-6.")

        # Panel dispatch (design §3): the panel graph is its OWN mapping, not
        # the single-asset one with Layer 1 stripped out -- Layer 2 now
        # depends on the real panel Layer 1, while Layer 3/4/5 never read it
        # (L1 output is read only by L2 and reporting). Single-asset path
        # (universe is None) is untouched.
        if self.context.universe is not None:
            return self.PANEL_LAYER_DEPENDENCIES[layer_number].copy()
        return self.LAYER_DEPENDENCIES[layer_number].copy()

    def _ensure_dependencies(self, layer_number: int, **configs) -> None:
        """
        Ensure all dependencies for a layer are satisfied.

        Args:
            layer_number: Layer number to check dependencies for
            **configs: Configuration overrides for dependency layers
        """
        dependencies = self.get_layer_dependencies(layer_number)

        for dep_layer in dependencies:
            cache_key = self._get_cache_key(dep_layer)

            # Check if dependency is already cached
            if self.context.memory_cache is None or cache_key not in self.context.memory_cache:
                validation_logger.log_progress(f"Dependency Layer {dep_layer} not found, executing...")

                # Get config for dependency layer if provided
                dep_config_key = f"layer_{dep_layer}"
                dep_config = configs.get(dep_config_key, {})

                # Execute dependency
                self._execute_single_layer(dep_layer, **dep_config)

    def _get_cache_key(self, layer_number: int) -> str:
        """Get the cache key for a layer."""
        cache_keys = {
            1: "layer_1_optimization",
            2: "layer_2_permutation",
            3: "layer_3_walk_forward",
            4: "layer_4_wf_permutation",
            5: "layer_5_position_sizing",
            6: "layer_6_monkey_test",
        }
        return cache_keys[layer_number]

    def _get_layer_config_class(self, layer_number: int):
        """Get the configuration class for a layer."""
        config_classes = {
            1: OptimizationLayerConfig,
            2: PermutationLayerConfig,
            3: WalkForwardLayerConfig,
            4: WFPermutationLayerConfig,
            5: PositionSizingLayerConfig,
            6: MonkeyTestLayerConfig,
        }
        return config_classes[layer_number]

    def _execute_single_layer(self, layer_number: int, config: Optional[Any] = None, **layer_params) -> Any:
        """
        Execute a single validation layer.

        Args:
            layer_number: Layer number (1-6)
            config: Layer-specific configuration object
            **layer_params: Additional layer parameters

        Returns:
            Layer execution result
        """
        if layer_number not in self.layers:
            raise ValueError(f"Invalid layer number: {layer_number}. Must be 1-6.")

        layer = self.layers[layer_number]
        cache_key = self._get_cache_key(layer_number)

        # Check if result is already cached
        if self.context.memory_cache is not None and cache_key in self.context.memory_cache:
            validation_logger.log_progress(f"Layer {layer_number}: Using cached result")
            return self.context.memory_cache[cache_key]

        # Check persistent cache
        if self.persistent_cache and self.strategy_fingerprint:
            cached_result = self.persistent_cache.load_phase_result(self.strategy_fingerprint, cache_key)
            if cached_result is not None:
                validation_logger.log_progress(f"Layer {layer_number}: Loaded from persistent cache")
                if self.context.memory_cache is not None:
                    self.context.memory_cache[cache_key] = cached_result
                return cached_result

        # Create config if not provided
        if config is None:
            config_class = self._get_layer_config_class(layer_number)
            config = config_class()

        # Publish the walk-forward configuration Layer 3 is about to run with.
        # Layer 4 rebuilds each window's null from Layer 3's caches, and those
        # caches carry neither the indicator warm-up nor the direction
        # overrides — without the instance itself, Layer 4 would have to guess
        # a default and its observed-vs-null symmetry check would abort.
        if layer_number == 3 and isinstance(config, WalkForwardLayerConfig):
            self.context.walk_forward_config = config

        # Execute the layer
        validation_logger.log_progress(f"Executing Layer {layer_number}: {layer.layer_name}")
        result = layer.execute(self.context, config=config, **layer_params)

        # Cache the result
        if self.context.memory_cache is not None:
            self.context.memory_cache[cache_key] = result

        # Save to persistent cache
        if self.persistent_cache and self.strategy_fingerprint:
            computation_time = layer._estimate_computation_time()
            self.persistent_cache.save_phase_result(self.strategy_fingerprint, cache_key, result, computation_time)

        return result

    def run_layer(self, layer_number: int, config: Optional[Any] = None, **layer_params) -> Any:
        """
        Execute a single validation layer with automatic dependency resolution.

        Args:
            layer_number: Layer number (1-6)
            config: Layer-specific configuration object
            **layer_params: Additional layer parameters

        Returns:
            Layer execution result

        Example:
            # Run Layer 2 with custom parameters
            perm_config = PermutationLayerConfig(n_permutations=2000)
            result = orchestrator.run_layer(2, config=perm_config)
        """
        if layer_number not in range(1, 7):
            raise ValueError(f"Invalid layer number: {layer_number}. Must be 1-6.")

        validation_logger.log_progress(f"Running Layer {layer_number} with dependency resolution...")

        # Ensure dependencies are satisfied
        self._ensure_dependencies(layer_number, **layer_params)

        # Execute the requested layer
        result = self._execute_single_layer(layer_number, config=config, **layer_params)

        validation_logger.log_progress(f"Layer {layer_number} completed successfully")
        return result

    def run_layers(self, layer_numbers: List[int], **layer_configs) -> Dict[int, Any]:
        """
        Execute multiple validation layers with layer-specific configurations.

        Args:
            layer_numbers: List of layer numbers to execute
            **layer_configs: Configuration dictionaries keyed by 'layer_N'

        Returns:
            Mapping of layer number to its result (a mapping keyed by data value, kept as a dict)

        Example:
            # Run layers 3, 4, 5 with custom configs
            results = orchestrator.run_layers(
                [3, 4, 5],
                layer_3={'train_size': 200, 'step_size': 50},
                layer_4={'n_permutations': 1500},
                layer_5={'n_clusters': 15}
            )
        """
        results = {}

        validation_logger.log_progress(f"Running layers {layer_numbers} with dependency resolution...")

        # Sort layers to ensure dependencies are executed in order
        sorted_layers = sorted(layer_numbers)

        for layer_number in sorted_layers:
            if layer_number not in range(1, 7):
                raise ValueError(f"Invalid layer number: {layer_number}. Must be 1-6.")

            # Get configuration for this layer
            layer_config_key = f"layer_{layer_number}"
            layer_config_params = layer_configs.get(layer_config_key, {})

            # Execute layer
            result = self.run_layer(layer_number, **layer_config_params)
            results[layer_number] = result

        validation_logger.log_progress(f"All requested layers completed: {list(results.keys())}")
        return results

    def run_comprehensive(
        self,
        include_monkey_test: bool = False,
        interactive: bool = True,
        progressive_reporting: bool = False,
        progressive_report_path: Optional[str] = None,
        start_from_layer: int = 1,
        **layer_configs,
    ) -> ComprehensiveResults:
        """
        Execute comprehensive validation with all layers.

        Args:
            include_monkey_test: Whether to include optional monkey test
            interactive: Whether to ask for confirmation between layers (default: True)
            progressive_reporting: Whether to generate progressive HTML reports
            progressive_report_path: Path for progressive report (auto-generated if None)
            **layer_configs: Layer-specific configuration overrides

        Returns:
            ComprehensiveResults with all validation results

        Example:
            # Run all layers with custom configurations
            results = orchestrator.run_comprehensive(
                include_monkey_test=True,
                layer_1={'metric': 'romad'},
                layer_2={'n_permutations': 5000},
                layer_3={'train_size': 300, 'dynamic_stepping': True},
                layer_4={'n_permutations': 2000, 'alpha': 0.01},
                layer_5={'n_clusters': 15, 'use_car': False},
                layer_6={'n_monkey_strategies': 2000}
            )
        """
        validation_logger.log_progress("Running comprehensive validation with all layers...")

        # Define layers to run
        layer_numbers = [n for n in [1, 2, 3, 4, 5] if n >= start_from_layer]
        if include_monkey_test and 6 >= start_from_layer:
            layer_numbers.append(6)

        # Execute layers with optional interactive confirmation
        if interactive:
            all_results = self._run_layers_interactive(
                layer_numbers,
                progressive_reporting=progressive_reporting,
                progressive_report_path=progressive_report_path,
                **layer_configs,
            )
        else:
            all_results = self._run_layers_non_interactive(
                layer_numbers,
                progressive_reporting=progressive_reporting,
                progressive_report_path=progressive_report_path,
                **layer_configs,
            )

        # ONE tally, resolved the same way the per-layer status fields below are
        # (`_resolve_layer_status`). The old `hasattr(r, "recommendation")` scan
        # could not see Layer 1, which reports `optimization_success`, or Layer
        # 4, whose recommendation sits on its `interpretation` — so two of the
        # four gates could never count and the real ceiling was 2 while
        # `LAYERS_PASSED_NOTE` promised 4.
        gate_statuses = self._resolved_gate_statuses(all_results)
        overall_recommendation = self._determine_overall_recommendation(all_results)

        # Build comprehensive results object using the correct structure
        comprehensive_result = ComprehensiveResults(
            in_sample_optimization=all_results.get(1),
            in_sample_permutation_test=all_results.get(2),
            walk_forward_test=all_results.get(3),
            walk_forward_permutation_test=all_results.get(4),
            position_sizing_results=all_results.get(5),
            monkey_test=all_results.get(6) if include_monkey_test else None,
            # The NUMERATOR is the formal gates that passed; the DENOMINATOR
            # stays every EXECUTED layer, because external consumers
            # (`strategy_validation_analysis.py`, the comparison reports) read
            # it as a layer count. A five-layer run whose four gates all passed
            # therefore reads 4/5, which is what `LAYERS_PASSED_NOTE` explains.
            layers_passed=sum(1 for status in gate_statuses.values() if status == "PASS"),
            total_layers=len(all_results),
            robustness_rating=overall_recommendation,
            deployment_ready=overall_recommendation == "PASS",
        )

        # Propagate each layer's actual outcome (PASS/FAIL/NOT_VALIDATABLE/SKIPPED)
        # onto the individual layer status fields. These were previously left at
        # their dataclass default ("FAIL") regardless of the real result, which
        # broke get_validation_layer_details()/failure analysis for every layer,
        # including a degenerate Layer 2 permutation null (NOT_VALIDATABLE) that
        # must never be silently downgraded to a plain "FAIL".
        comprehensive_result.layer_1_in_sample_optimization = self._resolve_layer_status(all_results.get(1))
        comprehensive_result.layer_2_in_sample_permutation = self._resolve_layer_status(all_results.get(2))
        comprehensive_result.layer_3_walk_forward = self._resolve_layer_status(all_results.get(3))
        comprehensive_result.layer_4_walk_forward_permutation = self._resolve_layer_status(all_results.get(4))
        comprehensive_result.layer_5_walk_forward_position_sizing = self._resolve_layer_status(all_results.get(5))
        if include_monkey_test:
            comprehensive_result.optional_monkey_test = self._resolve_layer_status(all_results.get(6))

        summary = self._create_validation_summary(all_results)
        validation_logger.log_progress(f"Comprehensive validation completed: {comprehensive_result.robustness_rating}")
        validation_logger.log_progress(
            f"{summary['gate_composition']} — "
            f"{summary['gates_passed']} passed, {summary['gates_failed']} failed, "
            f"{summary['gates_not_validatable']} not validatable "
            f"of {summary['formal_gates_executed']} gates executed"
        )
        return comprehensive_result

    @classmethod
    def _resolved_gate_statuses(cls, results: Dict[int, Any]) -> Dict[int, str]:
        """The resolved status of every FORMAL GATE that ran, keyed by layer.

        The single place the pipeline decides what "this gate passed" means.
        `layers_passed`, the overall recommendation and the validation summary
        all read it, so a gate that is invisible to one of them is invisible to
        all three rather than to only the tally nobody checked.

        Layer 5 is a formal gate ONLY for single-asset runs, where it always
        resolves to PASS/FAIL/NOT_VALIDATABLE. On a PANEL run with a computed
        diagnostic it resolves to `DESCRIPTIVE_LAYER_STATUS` (RATIFIED
        B3+B2-floor: no sizing-benefit gate on the panel path) -- gate
        membership is resolved dynamically here, folding that result out of
        the trinary the same way Layer 3's descriptive panel is already
        excluded by never being in `FORMAL_GATE_LAYERS`. Without this, a
        descriptive Layer 5 result on an otherwise all-PASS panel run
        coerced the overall recommendation to MIXED for a layer that decides
        nothing.
        """
        statuses = {n: cls._resolve_layer_status(results[n]) for n in cls.FORMAL_GATE_LAYERS if n in results}
        return {n: status for n, status in statuses.items() if status != DESCRIPTIVE_LAYER_STATUS}

    @staticmethod
    def _resolve_layer_status(result: object) -> str:
        """Resolve a layer result object into a PASS/FAIL/NOT_VALIDATABLE/SKIPPED status.

        Checks, in order: the panel-specific result types (`PortfolioPooledResult`,
        `PortfolioPositionSizingResult`, `PanelOptimizationLayerResult` -- Judgment
        Day round 1, Block 3.6: the first two carry no `recommendation` attribute,
        so before that fix they fell through to the "FAIL" default regardless of
        their actual verdict/refusal), an explicit `recommendation` attribute
        (PermutationResults, WalkForwardResults, PositionSizingResults,
        MonkeyTestResults, and the panel L3 result -- `PortfolioConsistencyPanelResult`
        -- which already carries one), a nested `interpretation.recommendation`
        (WalkForwardPermutationResults), then an `optimization_success` boolean
        (single-asset OptimizationLayerResult, which has no recommendation field).
        Returns "SKIPPED" when the layer was never run.
        """
        if result is None:
            return "SKIPPED"

        # Panel Layer 1 (design §3, B2.17): DESCRIPTIVE, no verdict field at
        # all -- unlike single-asset Layer 1 (below), which resolves via
        # `optimization_success` to PASS/NOT_VALIDATABLE.
        if isinstance(result, PanelOptimizationLayerResult):
            return DESCRIPTIVE_LAYER_STATUS

        # Panel Layer 4: one pooled verdict, not a `recommendation` attribute.
        # A refusal (NOT_VALIDATABLE) is a distinct outcome from FAIL and must
        # read as one.
        if isinstance(result, PortfolioPooledResult):
            return result.verdict.verdict.value

        # Panel Layer 5: diagnostic-only, no PASS/FAIL criterion (RATIFIED
        # B3+B2-floor design decision -- there is no sizing-benefit gate on
        # the panel path). A refused diagnostic (degenerate cohort width, an
        # empty pooled stream, or `compute_path_risk_diagnostic=False`) is
        # NOT_VALIDATABLE, never downgraded to FAIL; a computed diagnostic has
        # no verdict of its own, so it reads the same DESCRIPTIVE status
        # Layer 3's own panel does.
        if isinstance(result, PortfolioPositionSizingResult):
            return "NOT_VALIDATABLE" if result.diagnostic is None else DESCRIPTIVE_LAYER_STATUS

        recommendation = getattr(result, "recommendation", None)
        if recommendation is not None:
            return recommendation

        interpretation = getattr(result, "interpretation", None)
        interpretation_recommendation = getattr(interpretation, "recommendation", None)
        if interpretation_recommendation is not None:
            return interpretation_recommendation

        optimization_success = getattr(result, "optimization_success", None)
        if optimization_success is not None:
            return "PASS" if optimization_success else "FAIL"

        return "FAIL"

    def _layer_1_cuts_run(
        self,
        layer_number: int,
        result: Any,
        layer_numbers: List[int],
        progressive_generator: Optional[Any],
    ) -> bool:
        """
        Stop the run when Layer 1 produced no measurable parameter set.

        Every later layer optimizes or tests the Layer 1 winner. Run on a
        non-finite best metric they yield 0 valid walk-forward windows, a
        NOT_VALIDATABLE pooled OOS test and f=1.0 fallback sizing — noise
        dressed as results. The dependents are marked SKIPPED instead.
        """
        if layer_number != 1 or self._resolve_layer_status(result) != "NOT_VALIDATABLE":
            return False

        skipped_layers = [n for n in sorted(layer_numbers) if n > 1]
        validation_logger.log_progress(
            "Layer 1 Result: NOT VALIDATABLE — no parameter set produced a measurable metric; "
            f"skipping layers {skipped_layers}"
        )
        if progressive_generator:
            # Deferred import: breaks the core -> visualization -> core import cycle
            from src.visualization.generators.progressive_generator import LayerState

            for skipped_layer in skipped_layers:
                progressive_generator.update_layer_state(
                    skipped_layer, LayerState.SKIPPED, "Layer 1 not validatable: nothing to test"
                )
        return True

    def _initialize_progressive_report(self, layer_numbers: List[int], progressive_report_path: Optional[str]) -> Any:
        """Create the progressive report generator and initialize its report file."""
        # Deferred import: breaks the core -> visualization -> core import
        # cycle at module-import time (same pattern as the layers).
        from src.visualization.generators.progressive_generator import ProgressiveValidationGenerator

        progressive_generator = ProgressiveValidationGenerator()

        # Create strategy info for the progressive report
        strategy_info = {
            "name": self.strategy_class.__name__ if self.strategy_class else "Strategy",
            "description": f"Validation for {self.data.symbol}",
            "symbol": self.data.symbol,
            "data_rows": len(self.data.data),
            "parameters": getattr(self, "best_params", {}),
        }

        # Generate report path if not provided
        if not progressive_report_path:
            report_filename = f"{strategy_info['symbol']}_progressive_validation.html"
            report_path = Path("reports") / report_filename
        else:
            report_path = Path(progressive_report_path)

        # Initialize the progressive report
        progressive_generator.initialize_progressive_report(
            output_path=report_path,
            strategy_info=strategy_info,
            layer_numbers=layer_numbers,
            title=f"{strategy_info['name']} Progressive Validation",
        )
        validation_logger.log_progress(f"Progressive report initialized: {report_path}")
        return progressive_generator

    @staticmethod
    def _confirm_layer_start(layer_number: int) -> bool:
        """Ask whether to run a layer after the previous one; False means stop the run."""
        # Ask for confirmation for subsequent layers
        while True:
            response = (
                input(f"🤔 Layer {layer_number - 1} completed. Continue with Layer {layer_number}? [y/n/q]: ")
                .lower()
                .strip()
            )

            if response in ["y", "yes"]:
                validation_logger.log_progress(f"Proceeding with Layer {layer_number}...")
                return True
            elif response in ["n", "no"]:
                validation_logger.log_progress(f"⏹ Stopping validation at user request before Layer {layer_number}")
                return False
            elif response in ["q", "quit"]:
                validation_logger.log_progress("Validation cancelled by user")
                return False
            else:
                validation_logger.log_progress("Please enter 'y' (yes), 'n' (no), or 'q' (quit)")

    @staticmethod
    def _record_layer_result(progressive_generator: Any, layer_number: int, result: Any) -> None:
        """Update the progressive report with a layer's result and link its detailed phase report."""
        progressive_generator.update_layer_result(layer_number, result)

        # Link to detailed phase report if available
        detailed_path = getattr(result, "detailed_report_path", None)
        if detailed_path:
            layer_info = progressive_generator.layers[layer_number]
            layer_info.set_detailed_report(detailed_path)

    @staticmethod
    def _log_layer_summary(layer_number: int, result: Any) -> None:
        """Show the brief PASSED / FAILED / NOT VALIDATABLE summary of a layer result."""
        recommendation = getattr(result, "recommendation", None)
        if recommendation:
            if recommendation == "PASS":
                status = "PASSED"
            elif recommendation == "NOT_VALIDATABLE":
                status = "NOT VALIDATABLE"
            else:
                status = "FAILED"
            validation_logger.log_progress(f"Layer {layer_number} Result: {status}")
        else:
            validation_logger.log_progress(f"Layer {layer_number} completed successfully")

    @staticmethod
    def _confirm_continue_after_error() -> bool:
        """Ask whether to continue with the remaining layers after a layer error."""
        while True:
            response = input("⚠️  Continue with remaining layers despite error? [y/n]: ").lower().strip()
            if response in ["y", "yes"]:
                return True
            elif response in ["n", "no"]:
                validation_logger.log_progress("⏹ Validation stopped due to layer error")
                return False
            else:
                validation_logger.log_progress("Please enter 'y' (yes) or 'n' (no)")

    @staticmethod
    def _finalize_progressive_report(progressive_generator: Any) -> None:
        """Finalize the progressive report, logging instead of raising when it fails."""
        try:
            final_report_path = progressive_generator.finalize_progressive_report()
            validation_logger.log_progress(f"Progressive report finalized: {final_report_path}")
        except REPORT_RENDER_ERRORS as e:
            # Intended: the progressive HTML is a by-product; layer results are already final.
            validation_logger.log_progress(f" Failed to finalize progressive report: {e}")

    def _run_layers_interactive(
        self,
        layer_numbers: List[int],
        progressive_reporting: bool = False,
        progressive_report_path: Optional[str] = None,
        **layer_configs,
    ) -> Dict[int, Any]:
        """
        Execute layers with interactive confirmation between each layer.

        Args:
            layer_numbers: List of layer numbers to execute
            progressive_reporting: Enable progressive HTML report generation
            progressive_report_path: Path for progressive report (auto-generated if None)
            **layer_configs: Layer-specific configuration overrides

        Returns:
            Mapping of layer number to its result (a mapping keyed by data value, kept as a dict)
        """
        results = {}
        layer_names = {
            1: "In-Sample Optimization",
            2: "In-Sample Permutation Test",
            3: "Walk-Forward Testing",
            4: "Walk-Forward Permutation Test",
            5: "Position Sizing Validation",
            6: "Monkey Test (Optional)",
        }

        validation_logger.log_progress("Interactive validation mode: Will ask for confirmation between layers")

        # Initialize progressive reporting if enabled
        progressive_generator = None
        if progressive_reporting:
            # Deferred import: breaks the core -> visualization -> core import
            # cycle at module-import time (same pattern as the layers).
            from src.visualization.generators.progressive_generator import LayerState

            progressive_generator = self._initialize_progressive_report(layer_numbers, progressive_report_path)

        for i, layer_number in enumerate(sorted(layer_numbers)):
            layer_name = layer_names.get(layer_number, f"Layer {layer_number}")

            validation_logger.log_progress(f"\n{'=' * 60}")
            validation_logger.log_progress(f"LAYER {layer_number}: {layer_name}")
            validation_logger.log_progress(f"{'=' * 60}")

            if i == 0:
                # Always run the first layer
                validation_logger.log_progress(f"Starting with Layer {layer_number}...")
            elif not self._confirm_layer_start(layer_number):
                return results

            # Get configuration for this layer
            layer_config_key = f"layer_{layer_number}"
            layer_config_params = layer_configs.get(layer_config_key, {})

            # Update progressive report - mark layer as running
            if progressive_generator:
                progressive_generator.update_layer_state(layer_number, LayerState.RUNNING)

            # Execute the layer
            try:
                result = self.run_layer(layer_number, **layer_config_params)
                results[layer_number] = result

                if progressive_generator:
                    self._record_layer_result(progressive_generator, layer_number, result)

                if self._layer_1_cuts_run(layer_number, result, layer_numbers, progressive_generator):
                    break

                self._log_layer_summary(layer_number, result)

            except Exception as e:
                validation_logger.log_progress(f"Layer {layer_number} failed with error: {e}")

                # Update progressive report with error
                if progressive_generator:
                    progressive_generator.update_layer_state(layer_number, LayerState.FAILED, str(e))

                # Ask if user wants to continue despite the error
                if not self._confirm_continue_after_error():
                    return results
                # Store error result and continue
                results[layer_number] = {"error": str(e)}

        validation_logger.log_progress(f"\nInteractive validation completed! Executed {len(results)} layers")

        # Finalize progressive report if enabled
        if progressive_generator:
            self._finalize_progressive_report(progressive_generator)

        return results

    def _run_layers_non_interactive(
        self,
        layer_numbers: List[int],
        progressive_reporting: bool = False,
        progressive_report_path: Optional[str] = None,
        **layer_configs,
    ) -> Dict[int, Any]:
        """
        Execute layers back-to-back without confirmation prompts, while still
        driving progressive HTML reporting when enabled.

        Mirrors the progressive lifecycle of _run_layers_interactive (RUNNING
        state, result update, detailed-report linking, finalize) but never blocks
        on input(). Layer errors are marked FAILED and re-raised so they surface
        loudly instead of being swallowed.

        Args:
            layer_numbers: List of layer numbers to execute
            progressive_reporting: Enable progressive HTML report generation
            progressive_report_path: Path for progressive report (auto-generated if None)
            **layer_configs: Layer-specific configuration overrides

        Returns:
            Mapping of layer number to its result (a mapping keyed by data value, kept as a dict)
        """
        results: Dict[int, Any] = {}

        validation_logger.log_progress(" Non-interactive validation mode: running all layers back-to-back")

        # Initialize progressive reporting if enabled
        progressive_generator = None
        if progressive_reporting:
            # Deferred import: breaks the core -> visualization -> core import
            # cycle at module-import time (same pattern as the layers).
            from src.visualization.generators.progressive_generator import LayerState, ProgressiveValidationGenerator

            progressive_generator = ProgressiveValidationGenerator()

            strategy_info = {
                "name": self.strategy_class.__name__ if self.strategy_class else "Strategy",
                "description": f"Validation for {self.data.symbol}",
                "symbol": self.data.symbol,
                "data_rows": len(self.data.data),
                "parameters": getattr(self, "best_params", {}),
            }

            if not progressive_report_path:
                report_filename = f"{strategy_info['symbol']}_progressive_validation.html"
                report_path = Path("reports") / report_filename
            else:
                report_path = Path(progressive_report_path)

            progressive_generator.initialize_progressive_report(
                output_path=report_path,
                strategy_info=strategy_info,
                layer_numbers=layer_numbers,
                title=f"{strategy_info['name']} Progressive Validation",
            )
            validation_logger.log_progress(f"Progressive report initialized: {report_path}")

        for layer_number in sorted(layer_numbers):
            if layer_number not in range(1, 7):
                raise ValueError(f"Invalid layer number: {layer_number}. Must be 1-6.")

            layer_config_key = f"layer_{layer_number}"
            layer_config_params = layer_configs.get(layer_config_key, {})

            # Mark layer as running
            if progressive_generator:
                progressive_generator.update_layer_state(layer_number, LayerState.RUNNING)

            try:
                result = self.run_layer(layer_number, **layer_config_params)
                results[layer_number] = result

                if progressive_generator:
                    progressive_generator.update_layer_result(layer_number, result)

                    # Link to detailed phase report if available
                    detailed_path = getattr(result, "detailed_report_path", None)
                    if detailed_path:
                        layer_info = progressive_generator.layers[layer_number]
                        layer_info.set_detailed_report(detailed_path)

                if self._layer_1_cuts_run(layer_number, result, layer_numbers, progressive_generator):
                    break

            except Exception as e:
                validation_logger.log_progress(f"Layer {layer_number} failed with error: {e}")
                if progressive_generator:
                    progressive_generator.update_layer_state(layer_number, LayerState.FAILED, str(e))
                    try:
                        progressive_generator.finalize_progressive_report()
                    except REPORT_RENDER_ERRORS as finalize_error:
                        # Intended: the original layer error is re-raised right below.
                        validation_logger.log_progress(f" Failed to finalize progressive report: {finalize_error}")
                # Do not swallow — surface the error loudly
                raise

        validation_logger.log_progress(f"Layers executed: {list(results.keys())}")

        # Finalize progressive report if enabled
        if progressive_generator:
            try:
                final_report_path = progressive_generator.finalize_progressive_report()
                validation_logger.log_progress(f"Progressive report finalized: {final_report_path}")
            except REPORT_RENDER_ERRORS as e:
                # Intended: the progressive HTML is a by-product; layer results are already final.
                validation_logger.log_progress(f" Failed to finalize progressive report: {e}")

        return results

    def _determine_overall_recommendation(self, results: Dict[int, Any]) -> str:
        """
        Determine overall recommendation from the FORMAL GATES.

        Layer 3 is a descriptive panel (`DG7`) whose status is neither PASS nor
        FAIL, so it is excluded: including it would drag every run to "MIXED"
        and would make a layer that decides nothing decide something. The
        optional monkey test is a diagnostic and is outside the gate set for the
        same reason.

        The gates are read through `_resolved_gate_statuses`. The `hasattr`
        scan this replaces collected only the results carrying a bare
        `recommendation` attribute — Layer 2 and Layer 5 — so `deployment_ready`
        was decided WITHOUT the pooled out-of-sample test: a Layer 4 FAIL, or a
        Layer 4 that could not be run at all, left a strategy deployment-ready.

        Args:
            results: Dictionary of layer results

        Returns:
            Overall recommendation ('PASS', 'FAIL', 'MIXED', 'UNKNOWN')
        """
        statuses = list(self._resolved_gate_statuses(results).values())
        if not statuses:
            return "UNKNOWN"

        if all(status == "PASS" for status in statuses):
            return "PASS"
        if all(status == "FAIL" for status in statuses):
            return "FAIL"
        # NOT_VALIDATABLE lands here rather than in either extreme: a gate that
        # could not be run has not passed, and saying so is not the same as
        # saying it failed.
        return "MIXED"

    def _create_validation_summary(self, results: Dict[int, Any]) -> Dict[str, Any]:
        """
        Create validation summary from all layer results.

        Args:
            results: Dictionary of layer results

        Returns:
            Validation summary dictionary
        """
        # The SAME resolver `layers_passed` and the overall recommendation read,
        # so the run cannot report two different answers to "which gates
        # passed". Only the FORMAL GATES are tallied: a descriptive panel has no
        # verdict to count, and counting its status as a pass or a fail is
        # exactly the DG7 gate the panel replaced.
        gate_statuses = ValidationOrchestrator._resolved_gate_statuses(results)
        # `DESCRIPTIVE_PANEL_LAYERS` (Layer 3, always) misses a FORMAL_GATE_LAYERS
        # member that resolved DESCRIPTIVE on a PANEL run (Layer 1 here, design §3;
        # Layer 5 already had this same shape) -- `_resolved_gate_statuses` already
        # excludes exactly those from `gate_statuses`, so anything present in
        # `results` under a formal-gate number but absent from `gate_statuses` IS
        # one, without re-resolving any status a second time.
        descriptive_via_formal_gate = [n for n in results if n in self.FORMAL_GATE_LAYERS and n not in gate_statuses]
        executed_panels = [n for n in results if n in self.DESCRIPTIVE_PANEL_LAYERS] + descriptive_via_formal_gate
        summary = {
            "layers_executed": list(results.keys()),
            "total_layers": len(results),
            "gate_composition": GATE_COMPOSITION_SUMMARY,
            "formal_gates_executed": len(gate_statuses),
            "descriptive_panels_executed": len(executed_panels),
            # NOT_VALIDATABLE (e.g. a degenerate permutation null, see
            # PermutationLayer) is counted explicitly instead of being silently
            # dropped — it must never count as a pass or a fail, but it must
            # also never disappear from the accounting.
            "gates_passed": sum(1 for status in gate_statuses.values() if status == "PASS"),
            "gates_failed": sum(1 for status in gate_statuses.values() if status == "FAIL"),
            "gates_not_validatable": sum(1 for status in gate_statuses.values() if status == "NOT_VALIDATABLE"),
            "execution_time_estimate": 0.0,
        }

        for layer_num in results:
            # Estimate execution time
            layer = self.layers.get(layer_num)
            if layer:
                summary["execution_time_estimate"] += layer._estimate_computation_time()

        # Over the gates that RAN, not over every executed layer: a descriptive
        # panel in the denominator would cap the rate below 1.0 for a run whose
        # every gate passed.
        summary["success_rate"] = (
            summary["gates_passed"] / summary["formal_gates_executed"] if summary["formal_gates_executed"] > 0 else 0.0
        )

        return summary

    def clear_cache(self) -> None:
        """Clear all cached results (memory cache only)."""
        if self.context.memory_cache is not None:
            self.context.memory_cache.clear()
        validation_logger.log_progress("Memory cache cleared")

    def get_cache_stats(self) -> OrchestratorCacheStats:
        """
        Get cache utilization statistics.

        Returns:
            Cache statistics
        """
        memory_cache_size = len(self.context.memory_cache) if self.context.memory_cache is not None else 0
        cached_layers = []

        if self.context.memory_cache is not None:
            for layer_num in range(1, 7):
                cache_key = self._get_cache_key(layer_num)
                if cache_key in self.context.memory_cache:
                    cached_layers.append(layer_num)

        return OrchestratorCacheStats(
            memory_cache_entries=memory_cache_size,
            cached_layers=cached_layers,
            persistent_cache_enabled=self.persistent_cache is not None,
            strategy_fingerprint=str(self.strategy_fingerprint) if self.strategy_fingerprint else None,
        )

    def __repr__(self) -> str:
        """String representation of the orchestrator."""
        cache_info = "enabled" if self.persistent_cache else "disabled"
        return (
            f"ValidationOrchestrator(strategy={self.strategy_class.__name__}, "
            f"data={self.data.symbol}, cache={cache_info})"
        )
