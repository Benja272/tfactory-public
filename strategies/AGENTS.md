# Custom Strategies

> For code examples, templates, and config file formats, invoke: `tfactory-strategy`.

---

## Signal Vocabulary

`generate_signals()` returns **sparse events** using `SignalCode` (from `src.core.signal_conversion`):

| Value | Name | Meaning |
|-------|------|---------|
| `1` | `GO_LONG` | Long-side trigger: enter long, or reverse from short to long |
| `-1` | `GO_SHORT` | Short-side trigger: enter short, or close long (if `ALLOW_SHORT=False`) |
| `2` | `CLOSE` | Explicit exit to flat — regardless of current side or allow-flags |
| `0` | `NO_ACTION` | Hold current position unchanged |

These are **intents**, not positions. `events_to_positions()` (called via `resolve_positions()`) converts them to held positions `{-1, 0, 1}`.

### Capability flags

Declared as class attributes on every strategy (overridable by subclass or run-time config):

```python
ALLOW_LONG: bool = True   # strategy may open/hold long positions
ALLOW_SHORT: bool = False  # never assume always-in-market; short-side is opt-in
```

Interpreter behavior with `ALLOW_SHORT=False` (long-only default):
- `GO_SHORT` when **flat** → ignored (stay flat)
- `GO_SHORT` when **long** → close to flat (not a reversal)
- `CLOSE` → always exits to flat, regardless of flags

To build a long/short strategy: set `ALLOW_SHORT = True` in the class body.

### Held-position override (`SIGNALS_ARE_EVENTS`)

The default path is: `generate_signals()` → `events_to_positions()` → held positions.

If your strategy tracks state internally and already emits dense positions (`1,1,1,0,-1,-1,…`), set:

```python
SIGNALS_ARE_EVENTS: bool = False
```

Then `resolve_positions()` calls `generate_holding_signals()` directly — no event conversion applied. `MeanReversionStrategy` uses this pattern.

---

## Rules

### ALWAYS
- Follow directory layout: `strategy/`, `config/`, `reports/`
- Subclass `Strategy` ABC from `src.core.strategies`
- Implement all 3 abstract methods: `_validate_parameters()`, `generate_signals()`, `generate_holding_signals()`
- Use `_ensure_ohlc_data(data)` to convert input, then work in price space
- `generate_signals()` emits only `SignalCode` values `{1, -1, 2, 0}` — sparse events, no ffill
- `generate_signals()` returns `pd.Series`; `generate_holding_signals()` returns `pd.DataFrame`
- Include both `strategy_config.json` and `validation_config.json` in `config/`
- Override `signal_legend()` to provide human-readable descriptions of your signal codes

### NEVER
- Generate signals from log-space data — always convert to price space first
- Return values outside `{1, -1, 2, 0}` from `generate_signals()`, or outside `{-1, 0, 1}` from `generate_holding_signals()`
- Forward-fill event signals — that is the interpreter's job, not the strategy's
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
- [ ] `generate_signals()` returns `pd.Series` with values only in `{1, -1, 2, 0}` (SignalCode), no ffill
- [ ] `generate_holding_signals()` returns `pd.DataFrame` with values only in `{-1, 0, 1}`
- [ ] `ALLOW_LONG` / `ALLOW_SHORT` declared (or inherited defaults are intentional)
- [ ] `signal_legend()` returns non-empty dict covering all codes the strategy emits
- [ ] Both config JSON files present with valid structure
- [ ] Strategy runs without error via validation script


### Auto-invoke Skills

When performing these actions, ALWAYS invoke the corresponding skill FIRST:

| Action | Skill |
|--------|-------|
| Creating or modifying a trading strategy class | `tfactory-strategy` |
| Deciding whether to close or retire a strategy idea | `tfactory-strategy-research` |
| Diagnosing why a strategy fails validation | `tfactory-strategy-research` |
| Iterating on a strategy hypothesis | `tfactory-strategy-research` |
| Preparing a held-out look | `tfactory-strategy-research` |
| Turning a trading idea into a strategy | `tfactory-strategy-research` |
