"""
Base generator class for Jinja2 template rendering.

Provides common functionality for all visualization generators including
template loading, chart serialization, and output management.
"""

import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import plotly.graph_objects as go
from jinja2 import Environment, FileSystemLoader


def _is_displayable_number(value: Any) -> bool:
    """Check whether a value can be rendered as a real number.

    Returns False for None and for non-finite floats (NaN, +inf, -inf) so
    templates render an explicit "N/A" instead of leaking "-inf"/"nan" text.
    """
    if value is None:
        return False
    try:
        return math.isfinite(value)
    except (TypeError, ValueError):
        return False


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
            lstrip_blocks=True,
        )

        # Add custom filters
        self._setup_custom_filters()

    def _setup_custom_filters(self):
        """Setup custom Jinja2 filters for trading data."""

        def format_percentage(value: float, decimals: int = 2) -> str:
            """Format float as percentage with specified decimals.

            Guards against None and non-finite values (NaN, +inf, -inf) —
            these render as "N/A" rather than leaking "-inf%"/"nan%".
            """
            if not _is_displayable_number(value):
                return "N/A"
            return f"{value * 100:.{decimals}f}%"

        def format_currency(value: float, symbol: str = "$") -> str:
            """Format float as currency.

            Guards against None and non-finite values (NaN, +inf, -inf) —
            these render as "N/A" rather than leaking "-inf"/"nan".
            """
            if not _is_displayable_number(value):
                return "N/A"
            return f"{symbol}{value:,.2f}"

        def format_number(value: float, decimals: int = 2) -> str:
            """Format float with specified decimals.

            Guards against None and non-finite values (NaN, +inf, -inf) —
            these render as "N/A" rather than leaking "-inf"/"nan".
            """
            if not _is_displayable_number(value):
                return "N/A"
            return f"{value:.{decimals}f}"

        # Register filters
        self.env.filters["percentage"] = format_percentage
        self.env.filters["currency"] = format_currency
        self.env.filters["number"] = format_number

        # Register a shared "finite" test so templates can guard raw
        # "%.4f"|format(value) calls that don't go through the filters above,
        # e.g. {% if value is finite %}{{ "%.4f"|format(value) }}{% else %}N/A{% endif %}
        self.env.tests["finite"] = _is_displayable_number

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
                include_plotlyjs="cdn",  # Use CDN to avoid loading conflicts
                div_id=None,  # Let Plotly generate unique IDs
                config={
                    "displayModeBar": True,
                    "displaylogo": False,
                    "modeBarButtonsToRemove": ["pan2d", "lasso2d", "select2d"],
                },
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
            "title": title,
            "subtitle": subtitle,
            "timestamp": current_time,
            "generated_at": current_time,  # Alias for phase report templates
            "metadata": {"generator": "Trading Factory", "version": "1.0.0"},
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
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        return output_path

    def _discover_nav_links(self, output_path: Path) -> List[Dict[str, Any]]:
        """
        Discover available HTML reports in the same directory for navigation.

        Parameters
        ----------
        output_path : Path
            Absolute path to the output HTML file

        Returns
        -------
        List[Dict[str, Any]]
            List of navigation link dicts with 'href', 'label', and 'active' keys
        """
        output_dir = output_path.parent
        current_file = output_path.name

        # Map common report patterns to friendly labels
        label_patterns = {
            "phase1_optimization": "Phase 1: Optimization",
            "phase2": "Phase 2: Permutation",
            "phase3": "Phase 3: Walk-Forward",
            "phase4": "Phase 4: WF Permutation",
            "phase5": "Phase 5: Position Sizing",
            "strategy_report": "Strategy Analysis",
            "progressive_validation": "Progressive Validation",
            "validation_summary": "Validation Summary",
            "regime_analysis": "Regime Analysis",
            "comparison": "Comparison",
        }

        nav_links = []
        if output_dir.exists():
            html_files = sorted(output_dir.glob("*.html"))
            for html_file in html_files:
                filename = html_file.name
                # Generate label from filename
                label = filename.replace(".html", "").replace("_", " ").title()
                # Check for pattern matches
                for pattern, friendly_label in label_patterns.items():
                    if pattern in filename.lower():
                        label = friendly_label
                        break

                nav_links.append({"href": filename, "label": label, "active": filename == current_file})

        return nav_links

    def _calculate_css_path(self, output_path: Path) -> str:
        """
        Calculate relative path from output file to CSS file.

        Parameters
        ----------
        output_path : Path
            Absolute path to the output HTML file

        Returns
        -------
        str
            Relative path from output file to trading.css
        """
        css_file = Path(__file__).parent.parent / "static" / "css" / "trading.css"
        css_file = css_file.resolve()

        try:
            relative_path = os.path.relpath(css_file, output_path.parent)
            return relative_path
        except ValueError:
            # Different drives on Windows - fall back to absolute path
            return css_file.as_posix()

    def generate_report(self, template_name: str, output_path: Union[str, Path], context: Dict[str, Any]) -> Path:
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
        output_path = Path(output_path).resolve()

        # Add dynamic CSS path to context
        context["css_path"] = self._calculate_css_path(output_path)

        # Add navigation links (discover existing reports in same directory)
        context["nav_links"] = self._discover_nav_links(output_path)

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

        return [f.name for f in self.template_dir.iterdir() if f.suffix == ".html" and f.is_file()]
