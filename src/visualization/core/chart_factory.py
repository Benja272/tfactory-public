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
from src.core.result_types.backtest_results import BacktestResult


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
        'font_size': 12
    }
    
    @staticmethod
    def create_equity_curve(
        backtest_result: BacktestResult,
        title: Optional[str] = None,
        show_trades: bool = True,
        config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create an interactive equity curve chart from backtest results.
        
        Parameters
        ----------
        backtest_result : BacktestResult
            The backtest result object containing performance data
        title : str, optional
            Chart title (auto-generated if None)
        show_trades : bool, default True
            Whether to overlay trade markers
        config : dict, optional
            Chart styling configuration
            
        Returns
        -------
        go.Figure
            Interactive Plotly figure
        """
        # Merge configuration
        chart_config = {**ChartFactory.DEFAULT_CONFIG, **(config or {})}
        
        # Get equity curve data
        equity_series = backtest_result.to_series()
        
        if equity_series.empty:
            # Create empty chart for no data case
            fig = go.Figure()
            fig.add_annotation(
                text="No trading data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16)
            )
            fig.update_layout(
                title="Equity Curve - No Data",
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
        
        # Add trade markers if requested
        if show_trades and backtest_result.trades:
            trade_data = backtest_result.get_trade_timestamps()
            
            if isinstance(trade_data, pd.DataFrame) and not trade_data.empty:
                # Add entry markers
                fig.add_trace(go.Scatter(
                    x=trade_data['entry_date'],
                    y=[equity_pct.loc[equity_pct.index <= date].iloc[-1] 
                       if not equity_pct.loc[equity_pct.index <= date].empty else 0
                       for date in trade_data['entry_date']],
                    mode='markers',
                    name='Trade Entry',
                    marker=dict(
                        symbol='triangle-up',
                        size=chart_config['trade_marker_size'],
                        color=chart_config['positive_color']
                    ),
                    hovertemplate='<b>Entry:</b> %{x}<br>' +
                                 '<b>Portfolio:</b> %{y:.2f}%<br>' +
                                 '<extra></extra>'
                ))
                
                # Add exit markers with return info
                exit_colors = [
                    chart_config['positive_color'] if ret > 0 
                    else chart_config['negative_color']
                    for ret in trade_data['return']
                ]
                
                fig.add_trace(go.Scatter(
                    x=trade_data['exit_date'],
                    y=[equity_pct.loc[equity_pct.index <= date].iloc[-1] 
                       if not equity_pct.loc[equity_pct.index <= date].empty else 0
                       for date in trade_data['exit_date']],
                    mode='markers',
                    name='Trade Exit',
                    marker=dict(
                        symbol='triangle-down',
                        size=chart_config['trade_marker_size'],
                        color=exit_colors
                    ),
                    customdata=trade_data['return'] * 100,  # Convert to percentage
                    hovertemplate='<b>Exit:</b> %{x}<br>' +
                                 '<b>Portfolio:</b> %{y:.2f}%<br>' +
                                 '<b>Trade Return:</b> %{customdata:.2f}%<br>' +
                                 '<extra></extra>'
                ))
        
        # Calculate performance metrics for subtitle
        total_return_pct = backtest_result.total_return * 100
        num_trades = backtest_result.num_trades
        win_rate = backtest_result.win_rate * 100
        
        # Generate title
        if title is None:
            title = f"Strategy Equity Curve"
        
        subtitle = (f"Total Return: {total_return_pct:.2f}% | "
                   f"Trades: {num_trades} | "
                   f"Win Rate: {win_rate:.1f}%")
        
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
        backtest_result: BacktestResult,
        price_data: Optional[pd.Series] = None,
        title: Optional[str] = None,
        config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create price chart with trade entry/exit overlays.
        
        This shows the actual asset price movements with trade markers,
        providing context for why trades were taken at specific price levels.
        
        Parameters
        ----------
        backtest_result : BacktestResult
            Backtest results containing trade data
        price_data : pd.Series, optional
            Asset price data (Close prices). If None, attempts to extract from backtest_result
        title : str, optional
            Chart title
        config : dict, optional
            Chart styling configuration
            
        Returns
        -------
        go.Figure
            Interactive price chart with trade overlays
        """
        chart_config = {**ChartFactory.DEFAULT_CONFIG, **(config or {})}
        
        
        # Price data must be provided explicitly - not stored in backtest result
        if price_data is None:
            price_data = pd.Series()
        
        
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
        
        
        # Add price line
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
        
        # Add trade markers if available
        if backtest_result.trades:
            trade_data = backtest_result.get_trade_timestamps()
            
            if isinstance(trade_data, pd.DataFrame) and not trade_data.empty:
                # Get trade prices (entry/exit prices)
                entry_prices = []
                exit_prices = []
                
                for i, trade_row in trade_data.iterrows():
                    # Find closest price data points
                    entry_date = trade_row['entry_date']
                    exit_date = trade_row['exit_date']
                    
                    # Get entry price
                    try:
                        # Find closest price point to entry date
                        matching_prices = price_data.loc[price_data.index <= entry_date]
                        if len(matching_prices) > 0:
                            entry_price = matching_prices.iloc[-1]
                        else:
                            # No data before entry date, use first available
                            entry_price = price_data.iloc[0]
                        entry_prices.append(entry_price)
                    except (IndexError, KeyError):
                        # Fallback to nearby price
                        entry_price = price_data.iloc[0] if len(price_data) > 0 else 100
                        entry_prices.append(entry_price)
                    
                    # Get exit price  
                    try:
                        exit_price = price_data.loc[price_data.index <= exit_date].iloc[-1]
                        exit_prices.append(exit_price)
                    except (IndexError, KeyError):
                        # Fallback calculation
                        exit_price = entry_price * (1 + trade_row['return'])
                        exit_prices.append(exit_price)
                
                # Add entry markers
                fig.add_trace(go.Scatter(
                    x=trade_data['entry_date'],
                    y=entry_prices,
                    mode='markers',
                    name='Trade Entry',
                    marker=dict(
                        symbol='triangle-up',
                        size=chart_config['trade_marker_size'] + 4,  # Nicely sized
                        color=chart_config['positive_color'],  # Green
                        line=dict(width=2, color='white')  # White border
                    ),
                    hovertemplate='<b>Entry:</b> %{x}<br>' +
                                 '<b>Price:</b> $%{y:.2f}<br>' +
                                 '<extra></extra>'
                ))
                
                # Add exit markers with color coding
                exit_colors = [
                    chart_config['positive_color'] if ret > 0 
                    else chart_config['negative_color']
                    for ret in trade_data['return']
                ]
                
                fig.add_trace(go.Scatter(
                    x=trade_data['exit_date'],
                    y=exit_prices,
                    mode='markers',
                    name='Trade Exit',
                    marker=dict(
                        symbol='triangle-down',
                        size=chart_config['trade_marker_size'] + 4,  # Nicely sized
                        color=exit_colors,  # Red for losses, green for wins
                        line=dict(width=2, color='white')  # White border
                    ),
                    customdata=trade_data['return'] * 100,
                    hovertemplate='<b>Exit:</b> %{x}<br>' +
                                 '<b>Price:</b> $%{y:.2f}<br>' +
                                 '<b>Trade Return:</b> %{customdata:.2f}%<br>' +
                                 '<extra></extra>'
                ))
        
        # Generate title and subtitle
        if title is None:
            title = "Asset Price with Trade Signals"
        
        # Calculate price change percentage
        if len(price_data) > 1:
            # For price space, calculate percentage change
            price_change = ((price_data.iloc[-1] / price_data.iloc[0]) - 1) * 100
        else:
            price_change = 0
            
        num_trades = backtest_result.num_trades
        subtitle = f"Price Change: {price_change:+.2f}% | Trades: {num_trades}"
        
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
        backtest_result: BacktestResult,
        price_data: Optional[pd.Series] = None,
        title: Optional[str] = None,
        config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create dual-axis chart showing both asset prices and portfolio equity.
        
        Parameters
        ----------
        backtest_result : BacktestResult
            Backtest results
        price_data : pd.Series, optional
            Asset price data
        title : str, optional
            Chart title
        config : dict, optional
            Chart configuration
            
        Returns
        -------
        go.Figure
            Dual-axis chart with prices and equity
        """
        chart_config = {**ChartFactory.DEFAULT_CONFIG, **(config or {})}
        
        # Get data
        equity_series = backtest_result.to_series()
        if price_data is None:
            # Try to get price data from backtest result
            if hasattr(backtest_result, 'price_data') and backtest_result.price_data is not None:
                price_data = backtest_result.price_data
            else:
                # No price data available - return empty chart
                fig = go.Figure()
                fig.add_annotation(
                    text="No price data available",
                    xref="paper", yref="paper",
                    x=0.5, y=0.5, showarrow=False,
                    font=dict(size=16)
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
        if backtest_result.trades:
            trade_data = backtest_result.get_trade_timestamps()
            if isinstance(trade_data, pd.DataFrame) and not trade_data.empty:
                # Entry markers
                entry_prices = [price_data.loc[price_data.index <= date].iloc[-1] 
                               if not price_data.loc[price_data.index <= date].empty else price_data.iloc[0]
                               for date in trade_data['entry_date']]
                
                fig.add_trace(
                    go.Scatter(
                        x=trade_data['entry_date'],
                        y=entry_prices,
                        mode='markers',
                        name='Trade Entry',
                        marker=dict(symbol='triangle-up', size=8, color='green'),
                        hovertemplate='<b>Entry:</b> %{x}<br><b>Price:</b> $%{y:.2f}<extra></extra>'
                    ),
                    secondary_y=False
                )
        
        # Set axis titles
        fig.update_xaxes(title_text="Date")
        fig.update_yaxes(title_text="Asset Price ($)", secondary_y=False)
        fig.update_yaxes(title_text="Portfolio Return (%)", secondary_y=True)
        
        # Update layout
        fig.update_layout(
            title=title or "Asset Price vs Portfolio Performance",
            width=chart_config['width'],
            height=chart_config['height'],
            template=chart_config['theme'],
            hovermode='x unified'
        )
        
        return fig
    
    @staticmethod
    def create_drawdown_chart(
        backtest_result: BacktestResult,
        title: Optional[str] = None,
        config: Optional[dict] = None
    ) -> go.Figure:
        """
        Create a drawdown chart showing peak-to-trough declines.
        
        Parameters
        ----------
        backtest_result : BacktestResult
            The backtest result object
        title : str, optional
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
        
        # Get equity curve
        equity_series = backtest_result.to_series()
        
        if equity_series.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="No data available for drawdown calculation",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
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
        
        if title is None:
            title = "Strategy Drawdown"
        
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