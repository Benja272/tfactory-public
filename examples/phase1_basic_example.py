"""
Phase 1 Basic Example

Demonstrates basic data fetching, preprocessing, and backtesting functionality.
"""

import sys
import os
from datetime import date, datetime, timedelta
import pandas as pd
import numpy as np

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_fetcher import DataFetcher
from src.preprocessing import compute_log_returns, align_signals_and_prices, validate_data_quality
from src.backtest import Backtester


def main():
    """Run basic Phase 1 example"""
    
    print("=== Phase 1 Trading Library Example ===\n")
    
    # 1. Data Fetching
    print("1. Fetching historical data...")
    fetcher = DataFetcher()
    
    # Get some Apple stock data
    end_date = date.today()
    start_date = end_date - timedelta(days=365)  # 1 year of data
    
    try:
        data = fetcher.get_historical('AAPL', start_date, end_date)
        # Handle MultiIndex columns from yfinance
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(1)  # Remove ticker level
        print(f"   Downloaded {len(data)} days of AAPL data")
        print(f"   Date range: {data.index[0].date()} to {data.index[-1].date()}")
    except Exception as e:
        print(f"   Error downloading data: {e}")
        return
    
    # 2. Data Quality Validation
    print("\n2. Validating data quality...")
    quality_report = validate_data_quality(data)
    print(f"   Total rows: {quality_report['total_rows']}")
    print(f"   Missing values: {sum(quality_report['missing_values'].values())}")
    print(f"   Date gaps: {quality_report['date_gaps']}")
    
    # 3. Preprocessing
    print("\n3. Computing log returns...")
    prices = data['Close']
    log_returns = compute_log_returns(prices)
    print(f"   Calculated {len(log_returns)} log returns")
    print(f"   Mean daily return: {log_returns.mean():.4f}")
    print(f"   Daily volatility: {log_returns.std():.4f}")
    
    # 4. Generate Simple Trading Signals
    print("\n4. Generating simple moving average signals...")
    
    # Simple strategy: buy when price > 20-day MA, sell when price < 20-day MA
    ma_20 = prices.rolling(window=20).mean()
    signals = pd.Series(0, index=prices.index)
    
    # Generate signals
    signals[prices > ma_20] = 1   # Buy signal
    signals[prices < ma_20] = -1  # Sell signal
    
    # Clean signals (only change when crossing)
    signals = signals.diff().fillna(0)
    signals = signals[signals != 0]  # Keep only signal changes
    
    print(f"   Generated {len(signals)} signal changes")
    print(f"   Buy signals: {(signals > 0).sum()}")
    print(f"   Sell signals: {(signals < 0).sum()}")
    
    # 5. Align signals and prices
    print("\n5. Aligning signals and prices...")
    aligned_signals, aligned_prices = align_signals_and_prices(signals, prices)
    print(f"   Aligned data: {len(aligned_signals)} signal periods")
    
    # 6. Run Backtest
    print("\n6. Running backtest...")
    backtester = Backtester(
        initial_capital=10000.0,
        slippage=0.001,  # 0.1% slippage
        commission=0.001  # 0.1% commission
    )
    
    try:
        results = backtester.run_backtest(aligned_signals, aligned_prices)
        
        print(f"   Initial capital: ${results['initial_capital']:,.2f}")
        print(f"   Final equity: ${results['final_equity']:,.2f}")
        print(f"   Total return: {results['total_return']:.2%}")
        print(f"   Number of trades: {results['num_trades']}")
        
        if results['num_trades'] > 0:
            print(f"   Average return per trade: {results['total_return']/results['num_trades']:.2%}")
        
    except Exception as e:
        print(f"   Backtest error: {e}")
    
    print("\n=== Phase 1 Example Complete ===")


if __name__ == "__main__":
    main() 