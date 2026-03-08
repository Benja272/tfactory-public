"""
Core Chart Factory for Trading Visualization

This module provides the main chart creation functions for converting
result objects into interactive Plotly charts.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional, List, Union
from enum import Enum


class ChartType(Enum):
    """Supported chart types for price visualization."""
    LINE = 'line'
    CANDLESTICK = 'candlestick'
    OHLC = 'ohlc'
    BAR = 'bar'


class ChartFactory:
    """Factory class for creating standardized trading charts."""
    
    # Default styling configuration
    DEFAULT_CONFIG = {
        'theme': 'plotly_white',
        'width': 1200,
        'height': 600,
        'line_color': '#1f77b4',
        'positive_color': '#2ca02c',
        'negative_color': '#d62728',
        'trade_marker_size': 8,
        'font_size': 12,
        # Candlestick colors - more distinguishable from signal markers
        'candle_bullish_color': '#26a69a',     # Teal/cyan for bullish candles
        'candle_bearish_color': '#ef5350',     # Light red for bearish candles  
        'candle_bullish_fill': '#4db6ac',      # Lighter teal for candle bodies
        'candle_bearish_fill': '#e57373',      # Lighter red for candle bodies
        # Signal marker colors - high contrast
        'buy_signal_color': '#00e676',         # Bright green for buy signals
        'sell_signal_color': '#ff1744'         # Bright red for sell signals
    }
    
    @staticmethod
    def _create_buy_signal_scatter(
        timestamps: List[pd.Timestamp],
        y_values: List[float],
        chart_config: dict,
        hover_label: str = "Buy Signal"
    ) -> go.Scatter:
        """Create buy signal scatter trace (green triangles)."""
        return go.Scatter(
            x=timestamps,
            y=y_values,
            mode='markers',
            name='Buy Signal',
            marker=dict(
                symbol='triangle-up',
                size=chart_config['trade_marker_size'] + 4,
                color=chart_config.get('buy_signal_color', '#00e676'),
                line=dict(width=2, color='white')
            ),
            hovertemplate=f'<b>{hover_label}:</b> %{{x}}<br>' +
                         '<b>Value:</b> %{y:.2f}<br>' +
                         '<extra></extra>'
        )
    
    @staticmethod
    def _create_sell_signal_scatter(
        timestamps: List[pd.Timestamp],
        y_values: List[float],
        chart_config: dict,
        hover_label: str = "Sell Signal"
    ) -> go.Scatter:
        """Create sell signal scatter trace (red triangles)."""
        return go.Scatter(
            x=timestamps,
            y=y_values,
            mode='markers',
            name='Sell Signal',
            marker=dict(
                symbol='triangle-down',
                size=chart_config['trade_marker_size'] + 4,
                color=chart_config.get('sell_signal_color', '#ff1744'),
                line=dict(width=2, color='white')
            ),
            hovertemplate=f'<b>{hover_label}:</b> %{{x}}<br>' +
                         '<b>Value:</b> %{y:.2f}<br>' +
                         '<extra></extra>'
        )
    
    @staticmethod
    def _find_matching_values(
        timestamps: List[pd.Timestamp],
        data_series: pd.Series
    ) -> List[float]:
        """Find matching values in data series for given timestamps."""
        values = []
        for timestamp in timestamps:
            try:
                matching_data = data_series.loc[data_series.index <= timestamp]
                if len(matching_data) > 0:
                    value = matching_data.iloc[-1]
                else:
                    value = data_series.iloc[0] if len(data_series) > 0 else 0
                values.append(value)
            except (IndexError, KeyError):
                continue
        return values
    
    @staticmethod
    def create_equity_curve(
        equity_series: pd.Series,
        buy_timestamps: List[pd.Timestamp],
        sell_timestamps: List[pd.Timestamp],
        title: str,
        config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create an interactive equity curve chart.

        Parameters
        ----------
        equity_series : pd.Series
            Cumulative simple returns in decimal form (e.g., 0.05 for 5% gain).
            Must be converted from log returns before passing:
            ``cumulative_simple = np.exp(np.cumsum(log_returns)) - 1``
        buy_timestamps : List[pd.Timestamp]
            List of buy signal timestamps
        sell_timestamps : List[pd.Timestamp]
            List of sell signal timestamps
        title : str
            Chart title
        config : dict, optional
            Chart styling configuration

        Returns
        -------
        go.Figure
            Interactive Plotly figure
        """
        # Merge configuration
        chart_config = {**ChartFactory.DEFAULT_CONFIG, **(config or {})}
        
        if equity_series.empty:
            # Create empty chart for no data case
            fig = go.Figure()
            fig.add_annotation(
                text="No equity data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16)
            )
            fig.update_layout(
                title=title,
                width=chart_config['width'],
                height=chart_config['height'],
                template=chart_config['theme']
            )
            return fig
        
        # Create main equity curve
        fig = go.Figure()
        
        # Convert to percentage returns for better readability
        equity_pct = equity_series * 100
        
        fig.add_trace(go.Scatter(
            x=equity_series.index,
            y=equity_pct,
            mode='lines',
            name='Cumulative Return (%)',
            line=dict(
                color=chart_config['line_color'],
                width=2
            ),
            hovertemplate='<b>Date:</b> %{x}<br>' +
                         '<b>Return:</b> %{y:.2f}%<br>' +
                         '<extra></extra>'
        ))
        
        # Add buy signal markers
        buy_equity_values = ChartFactory._find_matching_values(buy_timestamps, equity_pct)
        if buy_timestamps and buy_equity_values:
            fig.add_trace(ChartFactory._create_buy_signal_scatter(
                buy_timestamps[:len(buy_equity_values)],
                buy_equity_values,
                chart_config,
                "Buy Signal"
            ))
        
        # Add sell signal markers
        sell_equity_values = ChartFactory._find_matching_values(sell_timestamps, equity_pct)
        if sell_timestamps and sell_equity_values:
            fig.add_trace(ChartFactory._create_sell_signal_scatter(
                sell_timestamps[:len(sell_equity_values)],
                sell_equity_values,
                chart_config,
                "Sell Signal"
            ))
        
        # Calculate performance metrics for subtitle
        total_return_pct = (equity_series.iloc[-1] - equity_series.iloc[0]) * 100 if len(equity_series) > 1 else 0
        num_signals = len(buy_timestamps) + len(sell_timestamps)
        
        subtitle = f"Total Return: {total_return_pct:.2f}% | Signals: {num_signals}"
        
        # Update layout
        fig.update_layout(
            title={
                'text': f"{title}<br><span style='font-size: {chart_config['font_size']}px'>{subtitle}</span>",
                'x': 0.5,
                'xanchor': 'center'
            },
            xaxis_title="Date",
            yaxis_title="Cumulative Return (%)",
            width=chart_config['width'],
            height=chart_config['height'],
            template=chart_config['theme'],
            hovermode='x unified',
            showlegend=True,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            )
        )
        
        # Add horizontal line at 0%
        fig.add_hline(
            y=0, 
            line_dash="dash", 
            line_color="gray",
            opacity=0.5,
            annotation_text="Breakeven"
        )
        
        return fig
    
    @staticmethod
    def create_price_chart_with_trades(
        price_data: pd.Series,
        buy_timestamps: List[pd.Timestamp],
        sell_timestamps: List[pd.Timestamp],
        title: str,
        chart_type: Union[ChartType, str] = ChartType.LINE,
        ohlc_data: Optional[pd.DataFrame] = None,
        config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create price chart with trade entry/exit overlays.
        
        This shows the actual asset price movements with signal markers,
        providing context for when trades were signaled at specific price levels.
        
        Parameters
        ----------
        price_data : pd.Series
            Asset price data (Close prices) with datetime index
        buy_timestamps : List[pd.Timestamp]
            List of timestamps for buy signals (green triangles)
        sell_timestamps : List[pd.Timestamp]
            List of timestamps for sell signals (red triangles)
        title : str
            Chart title
        chart_type : Union[ChartType, str], default ChartType.LINE
            Type of chart to create ('line', 'candlestick', 'ohlc', 'bar')
        ohlc_data : pd.DataFrame, optional
            OHLC data required for candlestick and OHLC charts.
            Must have columns: ['Open', 'High', 'Low', 'Close'] with datetime index
        config : dict, optional
            Chart styling configuration
            
        Returns
        -------
        go.Figure
            Interactive price chart with trade signal overlays
        """
        chart_config = {**ChartFactory.DEFAULT_CONFIG, **(config or {})}
        
        if price_data.empty:
            # Create empty chart
            fig = go.Figure()
            fig.add_annotation(
                text="No price data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16)
            )
            return fig
        
        # Create figure
        fig = go.Figure()
        
        # Convert chart_type to string if it's an enum
        chart_type_str = chart_type.value if isinstance(chart_type, ChartType) else chart_type
        
        # Add price data based on chart type
        if chart_type_str == ChartType.CANDLESTICK.value:
            if ohlc_data is None or ohlc_data.empty:
                raise ValueError("ohlc_data is required for candlestick charts")
            
            # Ensure required columns exist
            required_cols = ['Open', 'High', 'Low', 'Close']
            missing_cols = [col for col in required_cols if col not in ohlc_data.columns]
            if missing_cols:
                raise ValueError(f"ohlc_data missing required columns: {missing_cols}")
            
            fig.add_trace(go.Candlestick(
                x=ohlc_data.index,
                open=ohlc_data['Open'],
                high=ohlc_data['High'],
                low=ohlc_data['Low'],
                close=ohlc_data['Close'],
                name='Price',
                increasing_line_color=chart_config.get('candle_bullish_color', '#26a69a'),
                decreasing_line_color=chart_config.get('candle_bearish_color', '#ef5350'),
                increasing_fillcolor=chart_config.get('candle_bullish_fill', '#4db6ac'),
                decreasing_fillcolor=chart_config.get('candle_bearish_fill', '#e57373'),
                line=dict(width=1),
                hoverinfo='x+y'
            ))
            
        elif chart_type_str == ChartType.OHLC.value:
            if ohlc_data is None or ohlc_data.empty:
                raise ValueError("ohlc_data is required for OHLC charts")
            
            # Ensure required columns exist
            required_cols = ['Open', 'High', 'Low', 'Close']
            missing_cols = [col for col in required_cols if col not in ohlc_data.columns]
            if missing_cols:
                raise ValueError(f"ohlc_data missing required columns: {missing_cols}")
            
            fig.add_trace(go.Ohlc(
                x=ohlc_data.index,
                open=ohlc_data['Open'],
                high=ohlc_data['High'],
                low=ohlc_data['Low'],
                close=ohlc_data['Close'],
                name='Price',
                increasing_line_color=chart_config.get('candle_bullish_color', '#26a69a'),
                decreasing_line_color=chart_config.get('candle_bearish_color', '#ef5350'),
                line=dict(width=2),
                hoverinfo='x+y'
            ))
            
        elif chart_type_str == ChartType.BAR.value:
            fig.add_trace(go.Bar(
                x=price_data.index,
                y=price_data.values,
                name='Price',
                marker_color=chart_config['line_color'],
                hovertemplate='<b>Date:</b> %{x}<br>' +
                             '<b>Price:</b> $%{y:.2f}<br>' +
                             '<extra></extra>'
            ))
            
        else:  # Default to line chart
            fig.add_trace(go.Scatter(
                x=price_data.index,
                y=price_data.values,
                mode='lines',
                name='Asset Price',
                line=dict(color=chart_config['line_color'], width=2),
                hovertemplate='<b>Date:</b> %{x}<br>' +
                             '<b>Price:</b> $%{y:.2f}<br>' +
                             '<extra></extra>'
            ))
        
        # Add buy signals (green triangles)
        buy_prices = ChartFactory._find_matching_values(buy_timestamps, price_data)
        if buy_timestamps and buy_prices:
            fig.add_trace(ChartFactory._create_buy_signal_scatter(
                buy_timestamps[:len(buy_prices)],
                buy_prices,
                chart_config,
                "Buy Signal"
            ))
        
        # Add sell signals (red triangles)  
        sell_prices = ChartFactory._find_matching_values(sell_timestamps, price_data)
        if sell_timestamps and sell_prices:
            fig.add_trace(ChartFactory._create_sell_signal_scatter(
                sell_timestamps[:len(sell_prices)],
                sell_prices,
                chart_config,
                "Sell Signal"
            ))
        
        # Generate subtitle
        # Calculate price change percentage
        if len(price_data) > 1:
            price_change = ((price_data.iloc[-1] / price_data.iloc[0]) - 1) * 100
        else:
            price_change = 0
            
        num_signals = len(buy_timestamps) + len(sell_timestamps)
        subtitle = f"Price Change: {price_change:+.2f}% | Signals: {num_signals}"
        
        # Update layout
        fig.update_layout(
            title={
                'text': f"{title}<br><span style='font-size: {chart_config['font_size']}px'>{subtitle}</span>",
                'x': 0.5,
                'xanchor': 'center'
            },
            xaxis_title="Date",
            yaxis_title="Price ($)",
            width=chart_config['width'],
            height=chart_config['height'],
            template=chart_config['theme'],
            hovermode='x unified',
            showlegend=True,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            )
        )
        
        return fig
    
    
    @staticmethod
    def create_dual_axis_chart(
        price_data: pd.Series,
        equity_series: pd.Series,
        buy_timestamps: List[pd.Timestamp],
        sell_timestamps: List[pd.Timestamp],
        title: str,
        config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create dual-axis chart showing both asset prices and portfolio equity.

        Parameters
        ----------
        price_data : pd.Series
            Asset price data
        equity_series : pd.Series
            Cumulative simple returns in decimal form (e.g., 0.05 for 5% gain).
            Must be converted from log returns before passing:
            ``cumulative_simple = np.exp(np.cumsum(log_returns)) - 1``
        buy_timestamps : List[pd.Timestamp]
            Buy signal timestamps
        sell_timestamps : List[pd.Timestamp]
            Sell signal timestamps
        title : str
            Chart title
        config : dict, optional
            Chart configuration

        Returns
        -------
        go.Figure
            Dual-axis chart with prices and equity
        """
        chart_config = {**ChartFactory.DEFAULT_CONFIG, **(config or {})}
        
        if price_data.empty or equity_series.empty:
            # No data available - return empty chart
            fig = go.Figure()
            fig.add_annotation(
                text="No data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16)
            )
            fig.update_layout(
                title=title,
                width=chart_config['width'],
                height=chart_config['height'],
                template=chart_config['theme']
            )
            return fig
        
        # Create subplot with secondary y-axis
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        # Add price data (primary y-axis)
        fig.add_trace(
            go.Scatter(
                x=price_data.index,
                y=price_data.values,
                mode='lines',
                name='Asset Price',
                line=dict(color='#1f77b4', width=2),
                hovertemplate='<b>Date:</b> %{x}<br><b>Price:</b> $%{y:.2f}<extra></extra>'
            ),
            secondary_y=False
        )
        
        # Add equity curve (secondary y-axis)
        equity_pct = equity_series * 100
        fig.add_trace(
            go.Scatter(
                x=equity_series.index,
                y=equity_pct,
                mode='lines',
                name='Portfolio Equity (%)',
                line=dict(color='#2ca02c', width=2),
                hovertemplate='<b>Date:</b> %{x}<br><b>Return:</b> %{y:.2f}%<extra></extra>'
            ),
            secondary_y=True
        )
        
        # Add trade markers on price chart
        buy_prices = ChartFactory._find_matching_values(buy_timestamps, price_data)
        if buy_timestamps and buy_prices:
            fig.add_trace(
                ChartFactory._create_buy_signal_scatter(
                    buy_timestamps[:len(buy_prices)],
                    buy_prices,
                    chart_config,
                    "Buy Signal"
                ),
                secondary_y=False
            )
        
        sell_prices = ChartFactory._find_matching_values(sell_timestamps, price_data)
        if sell_timestamps and sell_prices:
            fig.add_trace(
                ChartFactory._create_sell_signal_scatter(
                    sell_timestamps[:len(sell_prices)],
                    sell_prices,
                    chart_config,
                    "Sell Signal"
                ),
                secondary_y=False
            )
        
        # Set axis titles
        fig.update_xaxes(title_text="Date")
        fig.update_yaxes(title_text="Asset Price ($)", secondary_y=False)
        fig.update_yaxes(title_text="Portfolio Return (%)", secondary_y=True)
        
        # Update layout
        fig.update_layout(
            title=title,
            width=chart_config['width'],
            height=chart_config['height'],
            template=chart_config['theme'],
            hovermode='x unified'
        )
        
        return fig
    
    @staticmethod
    def create_drawdown_chart(
        equity_series: pd.Series,
        title: str,
        config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create a drawdown chart showing peak-to-trough declines.

        Parameters
        ----------
        equity_series : pd.Series
            Cumulative simple returns in decimal form (e.g., 0.05 for 5% gain).
            Must be converted from log returns before passing:
            ``cumulative_simple = np.exp(np.cumsum(log_returns)) - 1``
        title : str
            Chart title
        config : dict, optional
            Chart styling configuration

        Returns
        -------
        go.Figure
            Interactive Plotly figure
        """
        # Merge configuration
        chart_config = {**ChartFactory.DEFAULT_CONFIG, **(config or {})}
        
        if equity_series.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="No data available for drawdown calculation",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            fig.update_layout(
                title=title,
                width=chart_config['width'],
                height=chart_config['height'] // 2,
                template=chart_config['theme']
            )
            return fig
        
        # Calculate drawdowns
        cumulative = 1 + equity_series
        peak = cumulative.expanding().max()
        drawdown = (cumulative / peak - 1) * 100  # Convert to percentage
        
        # Create figure
        fig = go.Figure()
        
        # Add drawdown area
        fig.add_trace(go.Scatter(
            x=drawdown.index,
            y=drawdown,
            mode='lines',
            fill='tonexty',
            name='Drawdown (%)',
            line=dict(color=chart_config['negative_color']),
            fillcolor=f"rgba{(*tuple(int(chart_config['negative_color'][i:i+2], 16) for i in (1, 3, 5)), 0.3)}",
            hovertemplate='<b>Date:</b> %{x}<br>' +
                         '<b>Drawdown:</b> %{y:.2f}%<br>' +
                         '<extra></extra>'
        ))
        
        # Add zero line
        fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=1)
        
        # Calculate max drawdown for subtitle
        max_drawdown = drawdown.min()
        subtitle = f"Maximum Drawdown: {max_drawdown:.2f}%"
        
        fig.update_layout(
            title={
                'text': f"{title}<br><span style='font-size: {chart_config['font_size']}px'>{subtitle}</span>",
                'x': 0.5,
                'xanchor': 'center'
            },
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            width=chart_config['width'],
            height=chart_config['height'] // 2,  # Smaller height for drawdown
            template=chart_config['theme'],
            showlegend=False
        )
        
        return fig
    
    @staticmethod
    def create_histogram(
        data: pd.Series,
        title: Optional[str] = None,
        x_label: str = "Value",
        y_label: str = "Frequency",
        bins: int = 50,
        config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create histogram chart from data series.
        
        Parameters
        ----------
        data : pd.Series
            Data to plot as histogram
        title : str, optional
            Chart title
        x_label : str
            X-axis label
        y_label : str
            Y-axis label
        bins : int
            Number of histogram bins
        config : dict, optional
            Chart configuration overrides
            
        Returns
        -------
        go.Figure
            Plotly histogram figure
        """
        chart_config = {**ChartFactory.DEFAULT_CONFIG, **(config or {})}
        
        fig = go.Figure()
        
        # Add histogram
        fig.add_trace(go.Histogram(
            x=data,
            nbinsx=bins,
            marker_color=chart_config['line_color'],
            opacity=0.7,
            name=x_label
        ))
        
        # Add mean line
        mean_val = data.mean()
        fig.add_vline(
            x=mean_val,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Mean: {mean_val:.3f}"
        )
        
        fig.update_layout(
            title=title or f"{x_label} Distribution",
            xaxis_title=x_label,
            yaxis_title=y_label,
            width=chart_config['width'],
            height=chart_config['height'] // 2,
            template=chart_config['theme'],
            showlegend=False
        )
        
        return fig
    
    @staticmethod
    def create_line_chart(
        data: pd.Series,
        title: Optional[str] = None,
        y_label: str = "Value",
        config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create line chart from time series data.
        
        Parameters
        ----------
        data : pd.Series
            Time series data to plot
        title : str, optional
            Chart title
        y_label : str
            Y-axis label
        config : dict, optional
            Chart configuration overrides
            
        Returns
        -------
        go.Figure
            Plotly line chart figure
        """
        chart_config = {**ChartFactory.DEFAULT_CONFIG, **(config or {})}
        
        fig = go.Figure()
        
        # Add line trace
        fig.add_trace(go.Scatter(
            x=data.index,
            y=data.values,
            mode='lines',
            line=dict(color=chart_config['line_color'], width=2),
            name=y_label,
            hovertemplate='<b>Date:</b> %{x}<br>' +
                         f'<b>{y_label}:</b> %{{y:.3f}}<br>' +
                         '<extra></extra>'
        ))
        
        fig.update_layout(
            title=title or f"{y_label} Over Time",
            xaxis_title="Date",
            yaxis_title=y_label,
            width=chart_config['width'],
            height=chart_config['height'] // 2,
            template=chart_config['theme'],
            showlegend=False
        )
        
        return fig
    
    @staticmethod
    def create_monthly_heatmap(
        monthly_returns: pd.Series,
        title: Optional[str] = None,
        config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create monthly returns heatmap.
        
        Parameters
        ----------
        monthly_returns : pd.Series
            Monthly returns with datetime index
        title : str, optional
            Chart title
        config : dict, optional
            Chart configuration overrides
            
        Returns
        -------
        go.Figure
            Plotly heatmap figure
        """
        chart_config = {**ChartFactory.DEFAULT_CONFIG, **(config or {})}
        
        # Prepare data for heatmap
        monthly_data = monthly_returns.copy()
        monthly_data.index = pd.to_datetime(monthly_data.index)
        
        # Create year-month matrix
        years = sorted(monthly_data.index.year.unique())
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        # Build matrix
        heatmap_data = []
        for year in years:
            year_data = []
            for month in range(1, 13):
                try:
                    value = monthly_data[
                        (monthly_data.index.year == year) & 
                        (monthly_data.index.month == month)
                    ].iloc[0]
                    year_data.append(value * 100)  # Convert to percentage
                except (IndexError, KeyError):
                    year_data.append(None)
            heatmap_data.append(year_data)
        
        fig = go.Figure(data=go.Heatmap(
            z=heatmap_data,
            x=months,
            y=[str(year) for year in years],
            colorscale='RdYlGn',
            zmid=0,
            text=[[f"{val:.1f}%" if val is not None else "" for val in row] for row in heatmap_data],
            texttemplate="%{text}",
            textfont={"size": 10},
            hovertemplate='<b>%{y} %{x}</b><br>' +
                         '<b>Return:</b> %{z:.2f}%<br>' +
                         '<extra></extra>'
        ))
        
        fig.update_layout(
            title=title or "Monthly Returns Heatmap",
            xaxis_title="Month",
            yaxis_title="Year",
            width=chart_config['width'],
            height=len(years) * 40 + 200,  # Dynamic height based on years
            template=chart_config['theme']
        )
        
        return fig