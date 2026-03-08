---
name: tfactory-strategy
description: >
  Writing custom trading strategies: Strategy ABC interface, signal generation,
  parameter validation, vectorization, and directory structure.
  Trigger: When creating or modifying a trading strategy class.
license: MIT
metadata:
  author: tfactory
  version: "1.0"
  scope:
    - root
    - strategies
  auto_invoke:
    - "Creating or modifying a trading strategy class"
---

## When to Use

- Creating a new custom trading strategy
- Implementing `generate_signals()`, `generate_holding_signals()`, or `generate_signals_batch()`
- Setting up strategy directory structure with config files
- Adding parameter validation to a strategy
- Optimizing signal generation for batch processing

---

## Strategy ABC Interface

Subclass `Strategy` from `src.core.strategies` and implement 3 required methods:

```python
from src.core.strategies import Strategy
from src.preprocessing import OHLCData
import pandas as pd
import numpy as np
from typing import Dict, Any, Union, List

class MyStrategy(Strategy):

    def _validate_parameters(self) -> None:
        defaults = {'fast_window': 10, 'slow_window': 30}
        for param, default in defaults.items():
            if param not in self.parameters:
                self.parameters[param] = default

        if not isinstance(self.parameters['fast_window'], int) or self.parameters['fast_window'] <= 0:
            raise ValueError("fast_window must be a positive integer")
        if self.parameters['fast_window'] >= self.parameters['slow_window']:
            raise ValueError("fast_window must be less than slow_window")

    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        """Return DataFrame: 1 (entry), -1 (exit), 0 (no action)."""
        ohlc_data = self._ensure_ohlc_data(data)  # Converts to price space
        close = ohlc_data['Close']

        fast_ma = close.rolling(self.parameters['fast_window']).mean()
        slow_ma = close.rolling(self.parameters['slow_window']).mean()

        signals = pd.Series(0, index=close.index, dtype=int)
        signals[(fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))] = 1
        signals[(fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))] = -1

        return signals.to_frame('signals')

    def generate_holding_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        """Return DataFrame: 1 (long), -1 (short), 0 (flat)."""
        ohlc_data = self._ensure_ohlc_data(data)
        close = ohlc_data['Close']

        fast_ma = close.rolling(self.parameters['fast_window']).mean()
        slow_ma = close.rolling(self.parameters['slow_window']).mean()

        positions = pd.DataFrame(index=close.index)
        positions['position'] = 0
        positions.loc[fast_ma > slow_ma, 'position'] = 1
        return positions
```

---

## Batch Vectorization Pattern

Override `generate_signals_batch()` for optimized multi-parameter testing.
Key: **pre-compute shared calculations**, then reuse across combinations.

```python
def generate_signals_batch(
    self, data: Union[OHLCData, pd.DataFrame],
    param_combinations: List[Dict[str, Any]]
) -> pd.DataFrame:
    ohlc_data = self._ensure_ohlc_data(data)
    close = ohlc_data['Close']

    # Pre-compute all unique MAs once
    ma_cache = {}
    for params in param_combinations:
        for window in [params['fast_window'], params['slow_window']]:
            if window not in ma_cache:
                ma_cache[window] = close.rolling(window).mean()

    # Generate signals for all combinations using cached MAs
    signals_matrix = pd.DataFrame(0, index=close.index,
        columns=[f"strategy_{i}" for i in range(len(param_combinations))],
        dtype=int)

    for i, params in enumerate(param_combinations):
        fast_ma = ma_cache[params['fast_window']]
        slow_ma = ma_cache[params['slow_window']]
        buy = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
        sell = (fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))
        signals_matrix.loc[buy, signals_matrix.columns[i]] = 1
        signals_matrix.loc[sell, signals_matrix.columns[i]] = -1

    return signals_matrix
```

---

## Directory Structure for Custom Strategies

```
strategies/{strategy_name}/
├── strategy/
│   └── {name}_strategy.py      # Strategy class
├── config/
│   ├── strategy_config.json     # Parameters + optimization grid
│   └── validation_config.json   # Symbol, data splitting, test counts
└── reports/                     # Generated (gitignored)
```

### strategy_config.json Template

```json
{
  "name": "My Strategy",
  "description": "Strategy description",
  "color": "#1f77b4",
  "parameters": {
    "fast_window": 10,
    "slow_window": 30
  },
  "optimization_grid": {
    "fast_window": [5, 10, 15, 20],
    "slow_window": [20, 30, 40, 50]
  }
}
```

### validation_config.json Template

```json
{
  "symbol": "AAPL",
  "initial_capital": 100000.0,
  "commission": 0.001,
  "commission_type": "percentage",
  "data_splitting": {
    "insample_ratio": 0.60,
    "oos_start_ratio": 0.60,
    "minimum_oos_periods": 5
  }
}
```

---

## Commands

```bash
# Validate a custom strategy
python src/scripts/strategy_validation_analysis.py --strategy custom --custom-strategy {name} --symbol {SYM}

# Validate all custom strategies
python src/scripts/strategy_validation_analysis.py --strategy custom

# Validate all strategies (default + custom)
python src/scripts/strategy_validation_analysis.py --strategy all
```
