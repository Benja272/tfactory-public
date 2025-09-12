"""
Base generator class for Jinja2 template rendering.

Provides common functionality for all visualization generators including
template loading, chart serialization, and output management.
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
from jinja2 import Environment, FileSystemLoader, Template
import plotly.graph_objects as go


class BaseGenerator:
    """
    Base class for generating HTML reports using Jinja2 templates.
    
    This class provides the foundation for creating modular, template-based
    HTML reports from trading analysis data. It handles:
    - Template loading and environment setup
    - Chart serialization to HTML snippets
    - Common template variables and metadata
    - File output management
    """
    
    def __init__(self, template_dir: Optional[str] = None):
        """
        Initialize the generator with template directory.
        
        Parameters
        ----------
        template_dir : str, optional
            Path to templates directory. If None, uses default location
            relative to this module.
        """
        if template_dir is None:
            # Default to templates directory relative to this module
            current_dir = Path(__file__).parent.parent
            template_dir = current_dir / "templates"
        
        self.template_dir = Path(template_dir)
        
        # Initialize Jinja2 environment
        self.env = Environment(
            loader=FileSystemLoader(str(self.template_dir)),
            autoescape=True,  # Security: auto-escape HTML
            trim_blocks=True,
            lstrip_blocks=True
        )
        
        # Add custom filters
        self._setup_custom_filters()
    
    def _setup_custom_filters(self):
        """Setup custom Jinja2 filters for trading data."""
        
        def format_percentage(value: float, decimals: int = 2) -> str:
            """Format float as percentage with specified decimals."""
            if value is None:
                return "N/A"
            return f"{value * 100:.{decimals}f}%"
        
        def format_currency(value: float, symbol: str = "$") -> str:
            """Format float as currency."""
            if value is None:
                return "N/A"
            return f"{symbol}{value:,.2f}"
        
        def format_number(value: float, decimals: int = 2) -> str:
            """Format float with specified decimals."""
            if value is None:
                return "N/A"
            return f"{value:.{decimals}f}"
        
        # Register filters
        self.env.filters['percentage'] = format_percentage
        self.env.filters['currency'] = format_currency
        self.env.filters['number'] = format_number
    
    def serialize_chart(self, figure: go.Figure) -> str:
        """
        Convert Plotly figure to HTML snippet for template embedding.
        
        Uses Plotly's to_html() with full_html=False to generate clean
        HTML snippets that can be embedded in Jinja2 templates without
        duplicate Plotly.js loading.
        
        Parameters
        ----------
        figure : go.Figure
            Plotly figure to serialize
            
        Returns
        -------
        str
            HTML snippet containing the chart div and JavaScript
        """
        if figure is None:
            return '<div class="chart-loading">No chart data available</div>'
        
        try:
            # Generate HTML snippet without full page structure
            html_snippet = figure.to_html(
                full_html=False,
                include_plotlyjs='cdn',  # Use CDN to avoid loading conflicts
                div_id=None,  # Let Plotly generate unique IDs
                config={
                    'displayModeBar': True,
                    'displaylogo': False,
                    'modeBarButtonsToRemove': ['pan2d', 'lasso2d', 'select2d']
                }
            )
            return html_snippet
        
        except Exception as e:
            # Fallback error display
            return f'<div class="chart-loading">Error rendering chart: {str(e)}</div>'
    
    def serialize_charts(self, figures: List[go.Figure]) -> List[str]:
        """
        Serialize multiple charts to HTML snippets.
        
        Parameters
        ----------
        figures : List[go.Figure]
            List of Plotly figures to serialize
            
        Returns
        -------
        List[str]
            List of HTML snippets
        """
        return [self.serialize_chart(fig) for fig in figures]
    
    def get_default_context(self, title: str, subtitle: Optional[str] = None) -> Dict[str, Any]:
        """
        Get default template context variables.
        
        Parameters
        ----------
        title : str
            Page title
        subtitle : str, optional
            Page subtitle
            
        Returns
        -------
        Dict[str, Any]
            Default context variables for templates
        """
        current_time = datetime.now()
        return {
            'title': title,
            'subtitle': subtitle,
            'timestamp': current_time,
            'generated_at': current_time,  # Alias for phase report templates
            'metadata': {
                'generator': 'Trading Factory',
                'version': '1.0.0'
            }
        }
    
    def render_template(self, template_name: str, context: Dict[str, Any]) -> str:
        """
        Render a template with given context.
        
        Parameters
        ----------
        template_name : str
            Name of template file (e.g., 'strategy_report.html')
        context : Dict[str, Any]
            Template context variables
            
        Returns
        -------
        str
            Rendered HTML content
        """
        try:
            template = self.env.get_template(template_name)
            return template.render(**context)
        except Exception as e:
            raise RuntimeError(f"Error rendering template '{template_name}': {str(e)}")
    
    def save_html(self, html_content: str, output_path: Union[str, Path]) -> Path:
        """
        Save HTML content to file.
        
        Parameters
        ----------
        html_content : str
            HTML content to save
        output_path : str or Path
            Output file path
            
        Returns
        -------
        Path
            Absolute path to saved file
        """
        output_path = Path(output_path).resolve()
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write HTML content
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return output_path
    
    def generate_report(
        self,
        template_name: str,
        output_path: Union[str, Path],
        context: Dict[str, Any]
    ) -> Path:
        """
        Generate complete HTML report.
        
        High-level method that combines template rendering and file output.
        
        Parameters
        ----------
        template_name : str
            Template file name
        output_path : str or Path
            Output file path
        context : Dict[str, Any]
            Template context variables
            
        Returns
        -------
        Path
            Absolute path to generated report
        """
        # Render template
        html_content = self.render_template(template_name, context)
        
        # Save to file
        return self.save_html(html_content, output_path)
    
    def list_templates(self) -> List[str]:
        """
        List available template files.
        
        Returns
        -------
        List[str]
            List of template filenames
        """
        if not self.template_dir.exists():
            return []
        
        return [
            f.name for f in self.template_dir.iterdir()
            if f.suffix == '.html' and f.is_file()
        ]