"""
Base Phase Report Generator

Abstract base class for all phase-specific report generators.
Provides common functionality and enforces consistent interface.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Union
from pathlib import Path

from src.visualization.generators.base_generator import BaseGenerator


class BasePhaseGenerator(BaseGenerator):
    """
    Abstract base class for phase-specific report generators.
    
    Each validation phase (optimization, permutation testing, walk-forward, etc.)
    should have its own generator that inherits from this base class.
    """
    
    def __init__(self, template_dir: Optional[str] = None):
        """Initialize base phase generator."""
        # Phase generators need access to both phase_reports and parent templates
        # for template inheritance (base.html is in parent directory)
        if template_dir is None:
            from pathlib import Path
            current_dir = Path(__file__).parent.parent.parent
            parent_templates = str(current_dir / "templates")
            # Initialize with parent directory first, then override with custom loader
            super().__init__(parent_templates)
            
            # Create custom loader that searches both phase_reports and parent templates
            from jinja2 import Environment, FileSystemLoader
            template_paths = [
                str(current_dir / "templates" / "phase_reports"),  # Phase-specific templates
                str(current_dir / "templates")  # Parent templates (base.html, etc.)
            ]
            self.env = Environment(
                loader=FileSystemLoader(template_paths),
                autoescape=True,
                trim_blocks=True,
                lstrip_blocks=True
            )
        else:
            super().__init__(template_dir)
        
        self.phase_number: Optional[int] = None
        self.phase_name: Optional[str] = None
    
    @abstractmethod
    def generate_phase_report(
        self,
        phase_results: Any,
        output_path: Union[str, Path],
        strategy_info: Dict[str, Any],
        **kwargs
    ) -> Path:
        """
        Generate phase-specific detailed report.
        
        Parameters
        ----------
        phase_results : Any
            Results from the completed validation phase
        output_path : str or Path
            Output file path for HTML report
        strategy_info : Dict[str, Any]
            Information about the strategy being validated
        **kwargs
            Additional phase-specific parameters
            
        Returns
        -------
        Path
            Path to generated HTML report
        """
        pass
    
    def get_phase_template_context(
        self,
        phase_results: Any,
        strategy_info: Dict[str, Any],
        title: str
    ) -> Dict[str, Any]:
        """
        Get common template context for phase reports.
        
        Parameters
        ----------
        phase_results : Any
            Results from the validation phase
        strategy_info : Dict[str, Any]
            Strategy information
        title : str, optional
            Report title
            
        Returns
        -------
        Dict[str, Any]
            Base template context
        """
        context = self.get_default_context(title)
        context.update({
            'phase_number': self.phase_number,
            'phase_name': self.phase_name,
            'strategy_info': strategy_info,
            'phase_results': phase_results
        })
        return context
    
    def _format_phase_metrics(self, metrics: Dict[str, float]) -> Dict[str, Dict[str, Any]]:
        """
        Format metrics for display in phase report.
        
        Parameters
        ----------
        metrics : Dict[str, float]
            Raw metrics dictionary
            
        Returns
        -------
        Dict[str, Dict[str, Any]]
            Formatted metrics with display information
        """
        formatted = {}
        for metric, value in metrics.items():
            is_percentage = 'rate' in metric.lower() or 'ratio' in metric.lower()
            
            if isinstance(value, float):
                if is_percentage:
                    # Convert decimal to percentage (0.75 -> 75.00)
                    percentage_value = value * 100
                    display_value = f"{percentage_value:.2f}"
                elif abs(value) < 0.01:
                    display_value = f"{value:.4f}"
                else:
                    display_value = f"{value:.2f}"
            else:
                display_value = str(value)
                
            formatted[metric] = {
                'value': value,
                'display_value': display_value,
                'is_percentage': is_percentage
            }
        return formatted