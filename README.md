# Trading Library - Phase 1

A modular algorithmic trading library currently in Phase 1 development, focusing on basic data infrastructure and backtesting capabilities.

## Phase 1 Features

- **Data Acquisition**: Historical data via yfinance, real-time crypto data via ccxt
- **Preprocessing**: Log returns calculation and signal-price alignment
- **Basic Backtesting**: Simple backtesting engine with slippage and commission costs
- **Data Validation**: Quality checks and missing data handling

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd tfactory
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the Phase 1 example:
```bash
python examples/phase1_basic_example.py
```

## Quick Start

```python
from src.data_fetcher import DataFetcher
from src.preprocessing import compute_log_returns
from src.backtest import Backtester
from datetime import date, timedelta

# 1. Fetch data
fetcher = DataFetcher()
end_date = date.today()
start_date = end_date - timedelta(days=365)
data = fetcher.get_historical('AAPL', start_date, end_date)

# 2. Calculate returns
prices = data['Close']
returns = compute_log_returns(prices)

# 3. Generate simple signals (example: buy above 20-day MA)
ma_20 = prices.rolling(20).mean()
signals = pd.Series(0, index=prices.index)
signals[prices > ma_20] = 1
signals[prices < ma_20] = -1

# 4. Run backtest
backtester = Backtester(initial_capital=10000, slippage=0.001, commission=0.001)
results = backtester.run_backtest(signals, prices)
print(f"Total return: {results['total_return']:.2%}")
```

## Phase 1 Modules

### `src/data_fetcher.py`
- `DataFetcher`: Class for downloading historical and live data
- `get_historical()`: Download historical data with yfinance
- `get_live()`: Fetch real-time cryptocurrency data with ccxt

### `src/preprocessing.py`
- `compute_log_returns()`: Calculate logarithmic returns
- `align_signals_and_prices()`: Synchronize time series data
- `validate_data_quality()`: Check for data issues
- `fill_missing_data()`: Handle missing values

### `src/backtest.py`
- `Backtester`: Backtesting engine with integrated costs
- `run_backtest()`: Execute backtest with slippage and commission
- `_apply_slippage()`: Apply directional slippage based on signals
- `apply_trading_costs()`: Apply trading costs to returns series
- Placeholder for future vectorbt integration

## Data Sources

- **Historical Financial Data**: Yahoo Finance via `yfinance`
- **Real-time Crypto Data**: Multiple exchanges via `ccxt`
- **Supported Assets**: Stocks, ETFs, cryptocurrencies

## Coming in Future Phases

- **Phase 2**: Performance metrics (geometric mean, RoMaD, Sharpe ratio)
- **Phase 3**: Leverage Space Model position sizing
- **Phase 4**: Robust validation (permutation tests, walk-forward analysis)
- **Phase 5**: Monte Carlo simulations
- **Phase 6**: Advanced analysis (seasonality, regime correlations)
- **Phase 7**: Complete library packaging and documentation

## Development Status

🟢 **Phase 1**: Basic Infrastructure ✅ **CURRENT**
- Data fetching and preprocessing
- Simple backtesting framework
- Cost integration (slippage, commissions)

🔄 **Phase 2**: Performance Metrics (Next)
🔄 **Phase 3**: Position Sizing
🔄 **Phase 4**: Robustness Testing
🔄 **Phase 5**: Monte Carlo Analysis
🔄 **Phase 6**: Advanced Analysis
🔄 **Phase 7**: Final Integration

## Requirements

- Python 3.8+
- pandas >= 2.0.0
- numpy >= 1.24.0
- yfinance >= 0.2.0
- ccxt >= 4.0.0

## Testing

Run basic tests:
```bash
python -m pytest tests/ -v
```

## License

[Add your license here]

## Contributing

This is currently in Phase 1 development. Focus areas:
1. Testing data fetching with various symbols
2. Validating log returns calculations
3. Improving basic backtesting accuracy
4. Adding error handling and edge cases

See the [development phases documentation](.cursor/rules/development-phases.mdc) for the full roadmap. 