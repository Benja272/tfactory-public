# Core Trading Engine

> For code examples and templates, invoke the relevant skill: `tfactory-strategy`, `tfactory-log-returns`, `tfactory-validation`.

---

## Rules

### ALWAYS
- Use `OHLCData` as the data container — not raw DataFrames
- Strategies receive price-space data via `_ensure_ohlc_data(data)` which calls `to_price_space()`
- Backtester uses log returns for P&L calculation
- Return typed dataclasses from `result_types/`, not dicts
- Parameter validation raises `ValueError` with descriptive messages
- `BacktestResult.total_return` is a **log return** — convert with `np.exp(x) - 1` before display

### NEVER
- Pass raw DataFrames to new code — wrap in `OHLCData` first
- Use `typing.Any` in interfaces
- Call `pct_change()` on cumulative log returns
- Multiply log returns by 100 for display without converting first
- Add backward-compatibility wrappers or shims

---

## Decision Tree

### Adding a new strategy
1. Subclass `Strategy` from `src.core.strategies`
2. Implement: `_validate_parameters()`, `generate_signals()`, `generate_holding_signals()`
3. Optionally override `generate_signals_batch()` for optimized multi-parameter testing
4. Place in `strategies/{name}/strategy/{name}_strategy.py`

### Adding a new result type
1. Create dataclass in `src/core/result_types/`
2. Use typed fields — no `Any`, no dicts
3. Export from `result_types/__init__.py`

### Adding a new metric
1. Add to `src/core/metrics.py`
2. Register in `MetricType` enum in `src/preprocessing.py`

---

## QA Checklist

- [ ] All result types use typed dataclasses
- [ ] `total_return` fields are documented as log returns
- [ ] Parameter validation raises `ValueError` (not warnings)
- [ ] Strategy signals contain only `{-1, 0, 1}`
- [ ] No raw DataFrame passed where `OHLCData` is expected
