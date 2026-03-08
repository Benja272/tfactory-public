# Tests

> For test setup templates, assertion patterns, and fixture examples, invoke: `tfactory-testing`.

---

## Rules

### ALWAYS
- Use real synthetic data (seeded `np.random`) — no mocking of data
- Use mathematical precision `1e-12` for critical calculations (log returns, cumulative sums)
- Use `1e-6` for statistical values (p-values, confidence intervals)
- Expect strict errors (`pytest.raises(ValueError)`) — not warnings
- Activate venv before running tests: `source venv/bin/activate`
- Seed random state (`np.random.seed(42)`) in `setup_method()`

### NEVER
- Add tests that pass trivially (e.g., `assert True`)
- Fix failing tests by weakening assertions — investigate the root cause first, ask user if unsure
- Mock core library components (Backtester, OHLCData, strategies)
- Skip precision checks on financial calculations

---

## Decision Tree

### Where to place a test
- **Unit test** (`tests/unit/`): Tests a single function or class in isolation with synthetic data
- **Integration test** (`tests/integration/`): Tests multiple components together, end-to-end pipelines

### Test file naming
- `test_{component}.py` matching the source module name
- Example: `src/core/backtest.py` → `tests/unit/test_backtest.py`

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

---

## QA Checklist

- [ ] Synthetic data uses seeded randomness (`np.random.seed(42)`)
- [ ] Precision assertions use appropriate tolerance (`1e-12`, `1e-6`, `1e-10`)
- [ ] Error cases tested with `pytest.raises(ValueError, match=...)`
- [ ] No mocked core components
- [ ] Test passes locally before commit


### Auto-invoke Skills

When performing these actions, ALWAYS invoke the corresponding skill FIRST:

| Action | Skill |
|--------|-------|
| Writing unit or integration tests | `tfactory-testing` |
