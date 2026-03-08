# Custom Strategies

> For code examples, templates, and config file formats, invoke: `tfactory-strategy`.

---

## Rules

### ALWAYS
- Follow directory layout: `strategy/`, `config/`, `reports/`
- Subclass `Strategy` ABC from `src.core.strategies`
- Implement all 3 abstract methods: `_validate_parameters()`, `generate_signals()`, `generate_holding_signals()`
- Use `_ensure_ohlc_data(data)` to convert input, then work in price space
- Signal values must be exactly `1` (entry), `-1` (exit), `0` (no action)
- Return `pd.DataFrame` from signal methods
- Include both `strategy_config.json` and `validation_config.json` in `config/`

### NEVER
- Generate signals from log-space data — always convert to price space first
- Return signals outside `{-1, 0, 1}`
- Skip parameter validation — raise `ValueError` for invalid inputs
- Import from relative paths — use absolute imports (`from src.core.strategies import Strategy`)

---

## Naming

| Entity | Convention | Example |
|--------|-----------|---------|
| Directory | `snake_case` | `cvx_rsi_range` |
| Strategy class | `PascalCaseStrategy` | `RSIRangeStrategy` |
| Strategy file | `{name}_strategy.py` | `rsi_range_strategy.py` |
| Config files | Fixed names | `strategy_config.json`, `validation_config.json` |

---

## Directory Layout

```
strategies/{strategy_name}/
├── strategy/
│   └── {name}_strategy.py
├── config/
│   ├── strategy_config.json
│   └── validation_config.json
└── reports/                    # Generated (gitignored)
```

---

## Validation Command

```bash
python src/scripts/strategy_validation_analysis.py --strategy custom --custom-strategy {name} --symbol {SYM}
```

---

## QA Checklist

- [ ] All 3 abstract methods implemented
- [ ] `_validate_parameters()` raises `ValueError` for invalid params
- [ ] Signals contain only `{-1, 0, 1}`
- [ ] Both config JSON files present with valid structure
- [ ] Strategy runs without error via validation script


### Auto-invoke Skills

When performing these actions, ALWAYS invoke the corresponding skill FIRST:

| Action | Skill |
|--------|-------|
| Creating or modifying a trading strategy class | `tfactory-strategy` |
