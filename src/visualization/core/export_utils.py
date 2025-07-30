"""
Static export utilities for Plotly figures.

This module provides functions to export Plotly figures to static formats
like PNG and PDF. HTML generation is handled by the Jinja2 template system.
"""

from pathlib import Path
from typing import Optional
import plotly.graph_objects as go


def export_to_png(
    figure: go.Figure,
    output_path: str,
    width: Optional[int] = None,
    height: Optional[int] = None,
    scale: float = 1.0
) -> Path:
    """
    Export Plotly figure to PNG file.
    
    Parameters
    ----------
    figure : go.Figure
        Plotly figure to export
    output_path : str
        Path to save PNG file
    width : int, optional
        Image width in pixels (uses figure width if None)
    height : int, optional
        Image height in pixels (uses figure height if None)
    scale : float, default 1.0
        Scale factor for image resolution
        
    Returns
    -------
    Path
        Absolute path to created PNG file
        
    Raises
    ------
    ImportError
        If kaleido is not installed
    """
    try:
        import kaleido
    except ImportError:
        raise ImportError(
            "kaleido is required for PNG export. Install with: pip install kaleido"
        )
    
    # Ensure output directory exists
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Use figure dimensions if not specified
    if width is None:
        width = getattr(figure.layout, 'width', None) or 1200
    if height is None:
        height = getattr(figure.layout, 'height', None) or 600
    
    # Export to PNG
    figure.write_image(
        str(output_path),
        width=int(width * scale),
        height=int(height * scale),
        format='png'
    )
    
    return output_path


def export_to_pdf(
    figure: go.Figure,
    output_path: str,
    width: Optional[int] = None,
    height: Optional[int] = None
) -> Path:
    """
    Export Plotly figure to PDF file.
    
    Parameters
    ----------
    figure : go.Figure
        Plotly figure to export
    output_path : str
        Path to save PDF file
    width : int, optional
        Image width in pixels (uses figure width if None)
    height : int, optional
        Image height in pixels (uses figure height if None)
        
    Returns
    -------
    Path
        Absolute path to created PDF file
    """
    # Ensure output directory exists
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Use figure dimensions if not specified
    if width is None:
        width = getattr(figure.layout, 'width', None) or 1200
    if height is None:
        height = getattr(figure.layout, 'height', None) or 600
    
    # Export to PDF
    figure.write_image(
        str(output_path),
        width=width,
        height=height,
        format='pdf'
    )
    
    return output_path