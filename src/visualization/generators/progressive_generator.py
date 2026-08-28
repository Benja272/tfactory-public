"""
Progressive Validation Report Generator

Generates HTML reports that update incrementally as each validation layer completes.
Provides real-time feedback during long-running validation processes without JavaScript complexity.
"""

import os
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.core.result_types.tester_results import LAYERS_PASSED_NOTE, ComprehensiveResults
from src.visualization.generators.base_generator import BaseGenerator


class LayerState(Enum):
    """Enumeration of possible validation layer states."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class LayerInfo:
    """Information about a validation layer's current state."""

    def __init__(self, layer_number: int, layer_name: str):
        self.layer_number = layer_number
        self.layer_name = layer_name
        self.state = LayerState.PENDING
        self.result = None
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None
        self.error_message: Optional[str] = None
        self.detailed_report_path: Optional[str] = None

    def start(self):
        """Mark layer as running."""
        self.state = LayerState.RUNNING
        self.start_time = datetime.now()

    def complete(self, result: Any):
        """Mark layer as completed with result."""
        self.state = LayerState.COMPLETED
        self.result = result
        self.end_time = datetime.now()

    def fail(self, error_message: str):
        """Mark layer as failed with error."""
        self.state = LayerState.FAILED
        self.error_message = error_message
        self.end_time = datetime.now()

    def skip(self, reason: str = ""):
        """Mark layer as skipped."""
        self.state = LayerState.SKIPPED
        self.error_message = reason

    @property
    def duration(self) -> Optional[float]:
        """Get layer execution duration in seconds."""
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None

    @property
    def is_complete(self) -> bool:
        """Check if layer is in a terminal state."""
        return self.state in [LayerState.COMPLETED, LayerState.FAILED, LayerState.SKIPPED]

    def set_detailed_report(self, report_path: str):
        """Set path to detailed phase report."""
        self.detailed_report_path = report_path


class ProgressiveValidationGenerator(BaseGenerator):
    """
    Generate validation reports that update progressively as layers complete.

    This generator creates HTML reports that can be updated incrementally as each
    validation layer completes, providing real-time feedback during long validation
    processes without requiring JavaScript or complex client-side interactions.
    """

    # Layer definitions
    LAYER_DEFINITIONS = {
        1: "In-Sample Optimization",
        2: "In-Sample Permutation Test",
        3: "Walk-Forward Testing",
        4: "Walk-Forward Permutation Test",
        5: "Position Sizing Validation",
        6: "Monkey Test (Optional)",
    }

    def __init__(self, template_dir: Optional[str] = None):
        """Initialize progressive validation report generator."""
        super().__init__(template_dir)
        self.layers: Dict[int, LayerInfo] = {}
        self.report_path: Optional[Path] = None
        self.strategy_info: Dict[str, Any] = {}
        self.validation_started: Optional[datetime] = None

    def initialize_progressive_report(
        self,
        output_path: Union[str, Path],
        strategy_info: Dict[str, Any],
        layer_numbers: List[int],
        title: Optional[str] = None,
    ) -> Path:
        """
        Initialize a progressive validation report with all layers in pending state.

        Args:
            output_path: Path where the HTML report will be saved
            strategy_info: Information about the strategy being validated
            layer_numbers: List of layer numbers that will be executed
            title: Optional custom title for the report

        Returns:
            Path to the generated HTML report
        """
        # Store configuration
        self.report_path = Path(output_path)
        self.strategy_info = strategy_info
        self.validation_started = datetime.now()

        # Initialize all layers as pending
        self.layers = {}
        for layer_num in layer_numbers:
            layer_name = self.LAYER_DEFINITIONS.get(layer_num, f"Layer {layer_num}")
            self.layers[layer_num] = LayerInfo(layer_num, layer_name)

        # Generate initial report
        return self._render_progressive_report(title or f"{strategy_info.get('name', 'Strategy')} Validation")

    def update_layer_state(self, layer_number: int, state: LayerState, error_message: str = ""):
        """
        Update a layer's state without results (for RUNNING, FAILED, SKIPPED states).

        Args:
            layer_number: Layer number to update
            state: New state for the layer
            error_message: Optional error message for failed/skipped layers
        """
        if layer_number not in self.layers:
            raise ValueError(f"Layer {layer_number} not initialized")

        layer = self.layers[layer_number]

        if state == LayerState.RUNNING:
            layer.start()
        elif state == LayerState.FAILED:
            layer.fail(error_message)
        elif state == LayerState.SKIPPED:
            layer.skip(error_message)
        else:
            raise ValueError(f"Use update_layer_result() for {state} state")

        # Re-render report with updated state
        self._render_progressive_report()

    def update_layer_result(self, layer_number: int, result: Any):
        """
        Update a layer with completion results.

        Args:
            layer_number: Layer number that completed
            result: Result object from the completed layer
        """
        if layer_number not in self.layers:
            raise ValueError(f"Layer {layer_number} not initialized")

        # Update layer with results
        self.layers[layer_number].complete(result)

        # Re-render report with updated results
        self._render_progressive_report()

    def finalize_progressive_report(self, comprehensive_results: Optional[ComprehensiveResults] = None) -> Path:
        """
        Finalize the progressive report, optionally with comprehensive results.

        Args:
            comprehensive_results: Optional comprehensive results for final summary

        Returns:
            Path to the finalized HTML report
        """
        # If comprehensive results provided, we can add final summary sections
        if comprehensive_results:
            self.comprehensive_results = comprehensive_results

        # Final render
        return self._render_progressive_report(final=True)

    def _render_progressive_report(self, title: Optional[str] = None, final: bool = False) -> Path:
        """
        Render the progressive validation report template.

        Args:
            title: Optional report title
            final: Whether this is the final render

        Returns:
            Path to the rendered HTML file
        """
        if not self.report_path:
            raise ValueError("Report not initialized. Call initialize_progressive_report() first.")

        # Prepare template context - start with base context
        report_title = title or f"{self.strategy_info.get('name', 'Strategy')} Validation Progress"
        context = self.get_default_context(report_title)

        # Compute relative hrefs for per-layer detailed reports at render time.
        # We derive the relative path from the stored absolute value without mutating
        # the LayerInfo, so this is idempotent across re-renders.
        report_dir = self.report_path.parent
        layer_hrefs: Dict[int, Optional[str]] = {}
        for layer_num, layer in self.layers.items():
            if layer.detailed_report_path:
                layer_hrefs[layer_num] = os.path.relpath(layer.detailed_report_path, start=report_dir)
            else:
                layer_hrefs[layer_num] = None

        # Add progressive-specific context
        context.update(
            {
                "strategy_info": self.strategy_info,
                "layers": self.layers,
                "layer_hrefs": layer_hrefs,
                "validation_started": self.validation_started,
                "is_final": final,
                "progress_stats": self._calculate_progress_stats(),
                "generated_at": datetime.now(),
            }
        )

        # Add comprehensive results if available
        if hasattr(self, "comprehensive_results"):
            context["comprehensive_results"] = self.comprehensive_results
            context["layers_passed_note"] = LAYERS_PASSED_NOTE

        # generate_report() sets css_path + nav_links, renders, mkdirs, and writes.
        return self.generate_report("progressive_validation.html", self.report_path, context)

    def _calculate_progress_stats(self) -> Dict[str, Any]:
        """Calculate overall progress statistics."""
        total_layers = len(self.layers)
        completed_layers = sum(1 for layer in self.layers.values() if layer.state == LayerState.COMPLETED)
        failed_layers = sum(1 for layer in self.layers.values() if layer.state == LayerState.FAILED)
        running_layers = sum(1 for layer in self.layers.values() if layer.state == LayerState.RUNNING)

        # Calculate timing statistics
        completed_times = [layer.duration for layer in self.layers.values() if layer.duration is not None]
        avg_layer_time = sum(completed_times) / len(completed_times) if completed_times else 0

        # Estimate remaining time
        pending_layers = sum(1 for layer in self.layers.values() if layer.state == LayerState.PENDING)
        estimated_remaining = avg_layer_time * pending_layers if avg_layer_time > 0 else None

        # Overall elapsed time
        overall_elapsed = None
        if self.validation_started:
            overall_elapsed = (datetime.now() - self.validation_started).total_seconds()

        return {
            "total_layers": total_layers,
            "completed_layers": completed_layers,
            "failed_layers": failed_layers,
            "running_layers": running_layers,
            "pending_layers": pending_layers,
            "progress_percentage": (completed_layers / total_layers) * 100 if total_layers > 0 else 0,
            "avg_layer_time": avg_layer_time,
            "estimated_remaining": estimated_remaining,
            "overall_elapsed": overall_elapsed,
            "has_failures": failed_layers > 0,
            "all_complete": completed_layers + failed_layers == total_layers,
        }

    def get_layer_status_summary(self) -> str:
        """Get a brief text summary of current layer status."""
        stats = self._calculate_progress_stats()

        if stats["all_complete"]:
            if stats["has_failures"]:
                return f"Validation completed with {stats['failed_layers']} failures"
            else:
                return "Validation completed successfully"
        elif stats["running_layers"] > 0:
            running_layer = next(
                layer_obj for layer_obj in self.layers.values() if layer_obj.state == LayerState.RUNNING
            )
            return f"Running {running_layer.layer_name}..."
        else:
            return f"Progress: {stats['completed_layers']}/{stats['total_layers']} layers completed"
