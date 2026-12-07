# CLAUDE.md

This file provides guidance to Claude Code when working with this repository.
Component AGENTS.md files (`src/core/AGENTS.md`, etc.) have guardrails. Skills (`skills/*/SKILL.md`) have procedural how-to.

## Skills

### Auto-invoke Skills
When performing these actions, ALWAYS invoke the corresponding skill FIRST:

| Action | Skill |
|--------|-------|
| Working with returns, equity curves, metrics | `tfactory-log-returns` |
| Creating or modifying a strategy class | `tfactory-strategy` |
| Turning a trading idea into a strategy, iterating on a hypothesis, diagnosing a failing strategy, preparing a held-out look | `tfactory-strategy-research` |
| Running or configuring validation layers | `tfactory-validation` |
| Creating charts, HTML reports, Jinja2 templates | `tfactory-visualization` |
| Writing unit or integration tests | `tfactory-testing` |
| Creating/modifying a skill | `skill-sync` |

## Project Overview

tfactory is a Python trading strategy validation library with a 5-layer validation pipeline, matrix-based backtesting, and HTML report generation. All calculations use **log returns** internally.

| Component | Location | Purpose |
|-----------|----------|---------|
| Core Engine | `src/core/` | Backtester, strategies, optimization, position sizing |
| Validation | `src/core/validation/` | 5-layer validation orchestrator |
| Visualization | `src/visualization/` | ChartFactory, Jinja2 report generators |
| Analysis | `src/analysis/` | HMM regime detection, feature engineering |
| Simulation | `src/simulation/` | Bootstrap, Monte Carlo, multiple testing |
| Custom Strategies | `strategies/` | User-defined strategy implementations |
| Tests | `tests/` | Unit and integration tests |

## Development Commands

```bash
source venv/bin/activate
pip install -r requirements.txt
pytest                                    # all tests
pytest tests/integration/ -v              # integration only
pytest --cov=src/ tests/                  # with coverage

# Cache management
python cache/tools/cache_inspector.py
python cache/tools/cache_cleaner.py --dry-run
python cache/tools/cache_cleaner.py --full-clean

# Custom strategy validation
python src/scripts/strategy_validation_analysis.py --strategy custom --custom-strategy cvx_rsi_range --symbol CVX
python src/scripts/strategy_validation_analysis.py --strategy all
# Panel (multi-asset) validation: layers 1-5, HTML + panel_summary.json in strategies/<name>/reports/panel/
python src/scripts/strategy_validation_analysis.py --symbols XOM,CVX,COP --strategy custom --custom-strategy cvx_rsi_range
# Reports: strategies/[strategy_name]/reports/
```

## Key Dependencies

pandas/numpy, yfinance/ccxt, scikit-learn, scipy, hmmlearn, pygad, pytest

## Log Returns - Critical Design Decision

**The entire library uses LOG RETURNS internally, not simple returns.**

- **Additive**: `log(P2/P0) = log(P2/P1) + log(P1/P0)` — cumulative returns are sums
- **Stability**: Better for long time series and extreme values
- **Statistical**: More normally distributed, suitable for statistical tests

### Where Log Returns Are Used
| Component | Data Type | Notes |
|-----------|-----------|-------|
| `OHLCData` | Log space by default | `is_log_space=True` |
| `Backtester.run_backtest()` | Expects log returns | Input: `log_returns` series |
| `BacktestResult.total_return` | Sum of log returns | NOT a simple return |
| `DetailedTradeAnalysis.trade_returns` | Individual log returns | Per-trade log returns |
| `DetailedTradeAnalysis.cumulative_returns` | Cumsum of log returns | NOT equity curve |
| `OptimizationResult.best_strategy_returns` | Log returns series | Signal * log_return |

### Conversion Formulas
```python
import numpy as np
simple_return = np.exp(log_return) - 1                    # single
total_simple = np.exp(np.sum(log_returns)) - 1            # total
cumulative_simple = np.exp(np.cumsum(log_returns)) - 1    # equity curve
# Max drawdown
running_max = np.maximum.accumulate(np.cumsum(log_returns))
max_dd_simple = 1 - np.exp(-np.max(running_max - np.cumsum(log_returns)))
```

### Common Mistakes
1. DON'T `pct_change()` on cumulative log returns — they're already returns
2. DON'T treat `total_return` as percentage — it's a log return
3. DON'T divide cumulative returns for drawdown — use log space formula
4. DON'T multiply log returns by 100 — convert first with `exp(x) - 1`

Strategies receive price-space data via `ohlc_data.to_price_space()` for signal generation, but the backtester uses log returns for P&L.

## Naming Conventions

| Entity | Pattern | Example |
|--------|---------|---------|
| Strategy class | `PascalCaseStrategy` | `RSIRangeStrategy` |
| Strategy file | `{name}_strategy.py` | `rsi_range_strategy.py` |
| Strategy directory | `snake_case` | `cvx_rsi_range` |
| Result type | `PascalCaseResult` | `BacktestResult` |
| Config dataclass | `PascalCaseConfig` | `OptimizationLayerConfig` |
| Validation layer | `{Concept}Layer` | `PermutationLayer` |
| Chart method | `create_{chart_type}` | `create_equity_curve` |
| Report generator | `{Type}Generator` | `StrategyGenerator` |
| Test class | `Test{Component}` | `TestBacktester` |

## Commit Guidelines

Conventional-commit style: `<type>[scope]: <description>`
Types: `feat`, `fix`, `docs`, `chore`, `perf`, `refactor`, `test`
Scopes: `core`, `validation`, `visualization`, `analysis`, `simulation`, `strategies`, `cache`, `tests`

## General Rules

- Maintain code modularity. Keep code concise.
- Read pertinent rules before coding. Read necessary docs and files before implementation.
- Look after warnings/errors before assuming completion. Search for statistical errors in test logs.
- Fix errors properly — no capping, no swallowing errors without throwing.
- Imports at top of file, not inside functions. No functions inside functions.
- No conditional imports — always assume libs are installed.
- Before implementing, check the right files first.
- Use `OHLCData` from `preprocessing.py` everywhere for bars.
- No function wrappers. No relative imports.
- Don't simplify complex statistical implementations to bypass errors — ask me.
- No backward compatibility functions. No dicts — return typed objects. No `typing.Any` for interfaces.
- `Optional[Type]` for parameters defaulting to `None`.
- Ask me about doubts, statistical problems, or documentation errors before coding.

## Persistent Caching Rules

- Implemented for computation-heavy phases (Phase 2, 4, 5, Monkey Test).
- Fingerprint: strategy_class + param_grid + data_metadata + config_hash.
- Data metadata: symbol, timeframe, start_date, end_date, n_rows (NOT actual OHLCV).
- Hybrid storage: `.pkl` for speed, `.json` for inspection.
- Optional via `enable_persistent_cache` in TesterCore.

## Testing Rules

- Activate venv first. Include tests in `/tests`.
- Strict: expect errors for real problems, don't rely on warnings.
- Avoid obvious mocked data testing. Prioritize critical errors over type issues.
- Verify test problems aren't bugs in main code — ask me if unsure.
- Keep iterating until all tests pass or a code issue is found.

## File Structure

**Keep updated. Last Updated: 2026-12-07**

```
tfactory/
├── CLAUDE.md
├── src/
│   ├── preprocessing.py                # OHLCData class, log returns
│   ├── logger_instance.py / validation_logger.py
│   ├── core/
│   │   ├── backtest.py                 # Matrix-based backtesting engine
│   │   ├── strategies.py               # Strategy framework (base class)
│   │   ├── signal_conversion.py        # Event signals to positions
│   │   ├── metrics.py                  # LSM performance metrics
│   │   ├── position_sizing.py          # Ralph Vince LSM
│   │   ├── optimization.py             # Vectorized parameter optimization
│   │   ├── panel_*.py / portfolio_*.py # Multi-asset (panel) scoring, objective and return series
│   │   ├── data_fetcher.py / tester.py
│   │   ├── cache/                      # strategy_cache, fingerprint, serialization, cache_manager
│   │   ├── result_types/               # backtest, metrics, optimization, position_sizing, tester results
│   │   └── validation/
│   │       ├── orchestrator.py         # Main validation orchestrator
│   │       ├── base/                   # layer_base, execution_context, config_classes
│   │       └── layers/                 # optimization, permutation, walk_forward, wf_permutation, position_sizing, monkey_test
│   ├── analysis/                       # regime detection (HMM, macro), features, persistence, seasonality, cross_timeframe
│   ├── simulation/                     # bootstrap, monte_carlo, romano_wolf, westfall_young, reality_check, HAC, calibration
│   ├── ar_bonds/                       # Argentine sovereign bonds: cash flows, settlement, yields, total return
│   ├── carry/                          # Funding-carry core: windows, aggregation, ledger, hedge cost
│   ├── data912/                        # data912 market-data recorders (live quotes, daily history)
│   ├── visualization/
│   │   ├── core/                       # chart_factory, export_utils
│   │   ├── charts/                     # metrics, regime, validation charts
│   │   ├── generators/                 # base, strategy, regime, validation, comparison, progressive + phase_generators/
│   │   ├── templates/                  # HTML templates
│   │   └── static/css/
│   └── scripts/                        # strategy_validation_analysis, panel_validation, strategy_comparison_analysis
├── strategies/                         # Example strategy implementations (cvx_rsi_range, trend_rsi_reversal)
├── examples/                           # Usage examples (phases, regime, cross_timeframe)
├── tests/                              # unit/, integration/, calibration/
├── cache/tools/                        # cache_inspector, cache_cleaner
├── skills/                             # Agent skills (procedural how-to)
├── openspec/                           # Design history: proposals, specs, decision logs
└── docs/                               # Design and statistical documentation
```
