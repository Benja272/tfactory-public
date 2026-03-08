---
name: tfactory-testing
description: >
  Test patterns for tfactory: synthetic OHLC data fixtures, mathematical precision
  assertions, strict error testing, BacktestResult verification, integration scaffolds.
  Trigger: When writing unit or integration tests.
license: MIT
metadata:
  author: tfactory
  version: "1.0"
  scope:
    - root
    - tests
  auto_invoke:
    - "Writing unit or integration tests"
---

## When to Use

- Writing new unit or integration tests for tfactory
- Setting up test fixtures with synthetic OHLC data
- Asserting mathematical precision on backtest results
- Testing strategy signal generation
- Verifying validation layer results

---

## Test Setup Pattern

```python
import pytest
import numpy as np
import pandas as pd
from src.core.backtest import Backtester
from src.preprocessing import compute_log_returns, create_ohlc_data
from src.core.result_types.backtest_results import BacktestResult

class TestMyComponent:

    def setup_method(self):
        np.random.seed(42)

        dates = pd.date_range('2024-01-01', periods=100, freq='D')
        base_prices = np.linspace(100.0, 120.0, len(dates))
        noise = np.random.normal(0, 0.5, len(dates))
        prices = base_prices + noise

        self.test_data = pd.DataFrame({
            'Open': prices * (1 + np.random.normal(0, 0.001, len(dates))),
            'High': prices * (1 + np.abs(np.random.normal(0, 0.002, len(dates)))),
            'Low': prices * (1 - np.abs(np.random.normal(0, 0.002, len(dates)))),
            'Close': prices,
            'Volume': np.random.randint(1000, 10000, len(dates))
        }, index=dates)

        self.log_returns = compute_log_returns(self.test_data['Close'])

        signals_data = [1, 0, 0, -1, 0, 1, 0, 0, -1, 0] + [0] * 90
        self.signals = pd.DataFrame({'strategy_0': signals_data}, index=dates)

        self.backtester = Backtester(
            initial_capital=10000.0, slippage=0.001,
            commission=0.001, commission_type='percentage'
        )
```

---

## Precision Assertions

```python
# Critical calculations: 1e-12
np.testing.assert_allclose(actual, expected, atol=1e-12,
    err_msg="Log return calculation failed precision check")

# Statistical values: 1e-6
np.testing.assert_allclose(p_value, expected_p, atol=1e-6)

# General numeric: 1e-10
assert abs(result.total_return - expected) < 1e-10
```

---

## Error Testing

```python
def test_invalid_parameters_raise_error(self):
    with pytest.raises(ValueError, match="fast_window must be a positive integer"):
        MyStrategy({'fast_window': -5, 'slow_window': 20})

    with pytest.raises(ValueError, match="fast_window must be less than slow_window"):
        MyStrategy({'fast_window': 30, 'slow_window': 20})
```

---

## BacktestResult Verification

```python
def test_backtest_result_types(self):
    results = self.backtester.run_backtest(self.signals, self.log_returns)
    result = results[0]

    assert isinstance(result, BacktestResult)
    assert isinstance(result.total_return, float)
    assert result.total_costs >= 0

    # total_return is a LOG return
    simple_return = np.exp(result.total_return) - 1
    assert isinstance(simple_return, float)
```

---

## Strategy Signal Verification

```python
def test_signal_values_valid(self):
    strategy = MyStrategy({'fast_window': 10, 'slow_window': 30})
    signals = strategy.generate_signals(self.ohlc_data)

    unique_values = set(signals.values.flatten())
    assert unique_values.issubset({-1, 0, 1}), \
        f"Invalid signal values: {unique_values - {-1, 0, 1}}"
```

---

## Integration Test Scaffold

```python
class TestValidationPipeline:

    def setup_method(self):
        np.random.seed(42)
        dates = pd.date_range('2020-01-01', periods=500, freq='D')
        # Build realistic OHLC data...

        self.ohlc_data = create_ohlc_data(
            dataframe=df, symbol="TEST", timeframe="1d", log_space=True
        )

    def test_full_pipeline(self):
        orchestrator = ValidationOrchestrator(
            data=self.ohlc_data,
            strategy_class=MovingAverageCrossStrategy,
            optimizer=optimizer,
            enable_persistent_cache=False
        )
        orchestrator.configure_data_boundaries(insample_ratio=0.60)

        result = orchestrator.run_layer(1)
        assert hasattr(result, 'recommendation')
```

---

## Commands

```bash
source venv/bin/activate             # Required
pytest                               # All tests
pytest tests/unit/ -v                # Unit tests
pytest tests/integration/ -v         # Integration tests
pytest --cov=src/ tests/             # With coverage
pytest -x                            # Stop on first failure
pytest -k "test_backtest"            # Run matching tests
```
