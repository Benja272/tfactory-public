# Repository Guidelines

## How to Use This Guide

- **CLAUDE.md** has full project rules and detailed explanations (always loaded).
- **This file** provides routing: which skill to load, which component rules apply.
- **Component AGENTS.md** files (`src/core/AGENTS.md`, etc.) have guardrails: ALWAYS/NEVER rules, naming, QA checklists.
- **Skills** (`skills/*/SKILL.md`) have procedural how-to: code examples, templates, step-by-step patterns.
- Component docs override this file when guidance conflicts.

---

## Available Skills

### Project Skills
| Skill | Description | Trigger |
|-------|-------------|---------|
| `tfactory-log-returns` | Log return conversions, OHLCData methods, display patterns | Working with returns, equity curves, metrics |
| `tfactory-strategy` | Strategy ABC interface, signal generation, batch vectorization | Creating or modifying a strategy class |
| `tfactory-validation` | Orchestrator usage, layer configs, run_layer patterns | Running or configuring validation layers |
| `tfactory-visualization` | ChartFactory, BaseGenerator, Jinja2 templates | Creating charts, HTML reports, templates |
| `tfactory-testing` | Synthetic OHLC fixtures, precision assertions, test scaffolds | Writing unit or integration tests |

### Utility Skills
| Skill | Description | Trigger |
|-------|-------------|---------|
| `skill-creator` | Create new skills following the Agent Skills spec | Creating a new skill |
| `skill-sync` | Sync skill metadata to AGENTS.md Auto-invoke tables | After creating or modifying a skill |

### Auto-invoke Skills

When performing these actions, ALWAYS invoke the corresponding skill FIRST:

| Action | Skill |
|--------|-------|
| After creating/modifying a skill | `skill-sync` |
| Creating charts, HTML reports, or Jinja2 templates | `tfactory-visualization` |
| Creating or modifying a trading strategy class | `tfactory-strategy` |
| Regenerate AGENTS.md Auto-invoke tables (sync.sh) | `skill-sync` |
| Running or configuring validation layers | `tfactory-validation` |
| Troubleshoot why a skill is missing from AGENTS.md auto-invoke | `skill-sync` |
| Working with returns data, equity curves, or performance metrics | `tfactory-log-returns` |
| Writing unit or integration tests | `tfactory-testing` |

---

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

---

## Development Setup

```bash
source venv/bin/activate
pip install -r requirements.txt
pytest
```

---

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

---

## Commit Guidelines

Follow conventional-commit style: `<type>[scope]: <description>`

**Types:** `feat`, `fix`, `docs`, `chore`, `perf`, `refactor`, `test`

**Scopes:** `core`, `validation`, `visualization`, `analysis`, `simulation`, `strategies`, `cache`, `tests`
