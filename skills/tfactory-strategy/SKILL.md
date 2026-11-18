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

## Signal Vocabulary

`generate_signals()` emits **sparse events** using `SignalCode` — intents, not held positions:

| Value | `SignalCode` | Meaning |
|-------|-------------|---------|
| `1` | `GO_LONG` | Long-side trigger (enter long, or reverse from short to long) |
| `-1` | `GO_SHORT` | Short-side trigger (enter short, or close long if `ALLOW_SHORT=False`) |
| `2` | `CLOSE` | Explicit exit to flat, regardless of current side or allow-flags |
| `0` | `NO_ACTION` | Hold current position unchanged |

**No forward-fill** in `generate_signals()` — emitting `0` means "nothing happened this bar", not "stay long". The interpreter (`events_to_positions`) carries state forward.

### Capability flags

```python
ALLOW_LONG: bool = True   # default: long-side enabled
ALLOW_SHORT: bool = False  # default: short-side disabled (long-only)
```

Interpreter behavior with `ALLOW_SHORT=False`:
- `GO_SHORT` when flat → ignored
- `GO_SHORT` when long → close to flat (not a reversal)
- `CLOSE` → always exits to flat (no flag check)

Set `ALLOW_SHORT = True` in the class body for a long/short strategy.

### Conversion pipeline

```
generate_signals()  →  events_to_positions()  →  held positions {-1, 0, 1}  →  run_backtest()
     (sparse events)        (via resolve_positions)      (dense, cost on transitions)
```

`resolve_positions(data, allow_long, allow_short)` is the single call site used by the backtester and all validation layers. A strategy never needs to call `events_to_positions` directly.

### Held-position override

If your strategy tracks state internally and already emits dense positions, set `SIGNALS_ARE_EVENTS = False`. `resolve_positions()` will then call `generate_holding_signals()` directly and skip the event interpreter. `MeanReversionStrategy` uses this pattern.

### Signal legend

Every strategy should override `signal_legend()` with strategy-specific wording. The base implementation generates generic descriptions from the capability flags. The legend is shown in Phase 1 and Phase 3 reports.

```python
def signal_legend(self) -> Dict[int, str]:
    return {
        1:  "Enter long — fast MA crosses above slow MA",
        -1: "Short-side trigger (disabled: long-only)",
        2:  "Close position to flat (explicit exit)",
        0:  "No action — hold current position",
    }
```

---

## Strategy ABC Interface

Subclass `Strategy` from `src.core.strategies` and implement 3 required methods:

```python
from src.core.strategies import Strategy
from src.core.signal_conversion import SignalCode
from src.preprocessing import OHLCData
import pandas as pd
import numpy as np
from typing import Dict, Any, Union, List

class MyStrategy(Strategy):

    # Capability flags — override as needed
    ALLOW_LONG: bool = True
    ALLOW_SHORT: bool = False  # set True for long/short strategies

    def _validate_parameters(self) -> None:
        defaults = {'fast_window': 10, 'slow_window': 30}
        for param, default in defaults.items():
            if param not in self.parameters:
                self.parameters[param] = default

        if not isinstance(self.parameters['fast_window'], int) or self.parameters['fast_window'] <= 0:
            raise ValueError("fast_window must be a positive integer")
        if self.parameters['fast_window'] >= self.parameters['slow_window']:
            raise ValueError("fast_window must be less than slow_window")

    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        """Sparse events using SignalCode: GO_LONG=1, GO_SHORT=-1, CLOSE=2, NO_ACTION=0.
        Do NOT forward-fill — emit 0 on bars where nothing happens."""
        ohlc_data = self._ensure_ohlc_data(data)  # Converts to price space
        close = ohlc_data['Close']

        fast_ma = close.rolling(self.parameters['fast_window']).mean()
        slow_ma = close.rolling(self.parameters['slow_window']).mean()

        signals = pd.Series(SignalCode.NO_ACTION, index=close.index, dtype=int)
        signals[(fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))] = SignalCode.GO_LONG
        signals[(fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))] = SignalCode.GO_SHORT

        return signals  # pd.Series, not DataFrame

    def generate_holding_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        """Dense held positions {-1, 0, 1}. Only used when SIGNALS_ARE_EVENTS=False."""
        ohlc_data = self._ensure_ohlc_data(data)
        close = ohlc_data['Close']

        fast_ma = close.rolling(self.parameters['fast_window']).mean()
        slow_ma = close.rolling(self.parameters['slow_window']).mean()

        positions = pd.DataFrame(index=close.index)
        positions['position'] = 0
        positions.loc[fast_ma > slow_ma, 'position'] = 1
        return positions

    def signal_legend(self) -> Dict[int, str]:
        fast = self.parameters.get('fast_window', 'fast')
        slow = self.parameters.get('slow_window', 'slow')
        return {
            1:  f"Enter long — fast MA ({fast}) crosses above slow MA ({slow})",
            -1: f"Short-side trigger (disabled: long-only)",
            2:  "Close position to flat (explicit exit)",
            0:  "No action — hold current position",
        }
```

---

## Volume and Other Non-OHLC Columns

The permutation nulls (Layers 2 and 4, single asset and panel) move the whole bar
record: every non-OHLC column of the frame travels with its bar, under the same
index that moves High, Low and Close. Each bar keeps its own value; the column's
serial structure does not survive, exactly as for prices.

- Reading a column **per bar** (the bar's own `Volume`, a flag, a precomputed
  feature) is valid.
- Do NOT compute a statistic of **several bars'** values of such a column inside
  the strategy (`Volume / Volume.rolling(20).mean()`): on a permuted frame the
  trailing window mixes unrelated volume regimes and the rule fires at a different
  rate than on the observed series. Nothing detects this at run time.
- Compute that feature ONCE on the observed frame, before building `OHLCData` /
  `ValidationOrchestrator`, and read it as a column:

```python
frame["rel_volume"] = frame["Volume"] / frame["Volume"].rolling(20).mean().shift(1)
ohlc = create_ohlc_data(frame, symbol, "1d", log_space=False)   # extra columns are kept end to end

# inside the strategy
rel_volume = self._ensure_ohlc_data(data).data["rel_volume"]
```

The feature must be causal (trailing values only, no full-sample normalisation):
the walk-forward causality guards cannot see a lookahead baked into a precomputed
column. Calendar features (weekday, expiry
day) come from the frame's datetime index, which stays in calendar order; do not
store them as columns, or they will travel with the bar.
See `docs/STATISTICAL_FRAMEWORK.md` §1.2.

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
