# tfactory

[![Test Python](https://github.com/Benja272/tfactory-public/actions/workflows/python-tests.yml/badge.svg)](https://github.com/Benja272/tfactory-public/actions/workflows/python-tests.yml)

A Python library for deciding whether a trading strategy has a real edge or just looks good by
chance. It backtests a strategy, optimizes its parameters, and then puts the optimized result
through a pipeline of statistical tests designed to catch data-snooping and overfitting.

The library is built around one question: if you try many parameter combinations, some will look
great on historical data by luck alone. Each validation layer attacks that question from a
different angle, and every test is calibrated against cases where the right answer is known.

## Validation pipeline

| Layer | Question it answers | Method |
|---|---|---|
| 1. In-sample optimization | Which parameters perform best on the design window? | Vectorized grid search with a minimum-trades gate |
| 2. In-sample permutation | Is the optimized result better than optimizing on noise? | Monte Carlo permutation test (MCPT) that re-runs the full optimization on permuted bars |
| 3. Walk-forward | Does the edge survive on data the optimizer never saw? | Sliding or expanding walk-forward with re-optimization per window |
| 4. Walk-forward permutation | Is the out-of-sample result distinguishable from luck? | Permutation null over the out-of-sample segments |
| 5. Position sizing | How much to risk, and what drawdown to expect? | Ralph Vince's optimal f and leverage space model on the empirical trade distribution |

A monkey test runs as an additional control: it keeps every exposure segment the strategy actually held and randomizes only when it held it.

Multi-asset (panel) validation pools evidence across a universe of symbols and controls the
family-wise error rate with Romano-Wolf and Westfall-Young step-down procedures, White's Reality
Check and Hansen's SPA. Design and held-out symbol sets are declared and checked disjoint.

## Design decisions

- **Log returns everywhere.** Prices are converted once; returns are additive, so cumulative
  performance is a sum and drawdowns are computed in log space. Conversion to simple returns
  happens only for display.
- **Matrix backtesting.** The whole parameter grid is backtested as one vectorized operation,
  which is what makes permutation tests that re-optimize hundreds of times affordable.
- **Calibrated statistics.** `tests/calibration/` checks the size and power of every test against
  closed-form ground truth (for example, that a test at alpha 0.05 rejects about 5% of true nulls).
  A test whose calibration drifts fails the calibration suite.
- **Typed results, explicit errors.** Layers return typed result objects, never loose dicts.
  Invalid inputs raise; nothing is silently clipped or defaulted.
- **Persistent caching.** Expensive layers are cached under a fingerprint of the strategy class,
  parameter grid, data metadata and configuration, so re-running a report is cheap.
- **HTML reports.** Every layer renders an interactive report (Plotly charts, Jinja2 templates).

The statistical design of each layer, with its null hypothesis, assumptions and known
limitations, is documented in [docs/STATISTICAL_FRAMEWORK.md](docs/STATISTICAL_FRAMEWORK.md).
Risks of the overall approach are listed in [docs/FACTORY_RISKS.md](docs/FACTORY_RISKS.md).

## Quick start

Requires Python 3.12.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Validate the bundled RSI range strategy on one symbol (downloads daily data from Yahoo Finance):

```bash
python src/scripts/strategy_validation_analysis.py \
  --strategy custom --custom-strategy cvx_rsi_range --symbol CVX --non-interactive
```

Panel validation over a universe, with the symbols the strategy was designed on declared
separately:

```bash
python src/scripts/strategy_validation_analysis.py \
  --symbols XOM,CVX,COP --strategy custom --custom-strategy cvx_rsi_range --non-interactive
```

Reports are written to `strategies/<strategy_name>/reports/`.

From Python:

```python
from src.core.backtest import Backtester
from src.core.optimization import StrategyOptimizer
from src.core.strategies import MovingAverageCrossStrategy
from src.core.validation import ValidationOrchestrator

optimizer = StrategyOptimizer(
    strategy_class=MovingAverageCrossStrategy,
    param_grid={"fast_window": [5, 10, 20], "slow_window": [50, 100, 200]},
    backtester=Backtester(),
)
orchestrator = ValidationOrchestrator(
    data=ohlc_data,  # src.preprocessing.OHLCData
    strategy_class=MovingAverageCrossStrategy,
    optimizer=optimizer,
    random_state=42,
)
orchestrator.configure_data_boundaries(insample_ratio=0.60, oos_start_ratio=0.60)
results = orchestrator.run_comprehensive()
```

API keys for optional data sources (Alpha Vantage, Tiingo) are read from the
`ALPHA_VANTAGE_API_KEY` and `TIINGO_API_KEY` environment variables, or from a local
`config.json` (see [config.example.json](config.example.json); never commit the real file).

## Writing a strategy

A strategy subclasses `src.core.strategies.Strategy`, declares its parameters and emits signals
from price-space data; the backtester handles positions and log-return P&L. See
[strategies/](strategies/) for complete examples with their configuration, and
[skills/tfactory-strategy/SKILL.md](skills/tfactory-strategy/SKILL.md) for the interface.

## Project layout

```
src/
  preprocessing.py      OHLCData and log-return handling
  core/                 backtester, strategies, optimization, position sizing, caching
  core/validation/      orchestrator and the validation layers
  simulation/           bootstrap, permutation engines, multiple-testing procedures, calibration
  analysis/             HMM and macro regime detection, features, seasonality
  visualization/        chart factory, report generators, HTML templates
  ar_bonds/             Argentine sovereign bonds: cash flows, settlement, yields, total return
  carry/                funding-carry accounting: windows, aggregation, ledger, hedge cost
  data912/              market-data recorders for Argentine quotes
  scripts/              command-line entry points
strategies/             example strategies
examples/               usage examples per module
tests/                  unit, integration and calibration tests
docs/                   statistical framework and design notes
openspec/               design history: proposals, specs and decision logs
skills/                 agent skills used to develop this repository
```

## Testing

```bash
pytest                                  # unit and integration tests (fast and slow)
pytest -m "not slow"                    # what runs on every pull request
pytest -m calibration_deep              # full-size calibration studies (on demand)
```

Linting and formatting use Ruff; a pre-commit configuration runs Ruff and the fast test set.

## How this repository is developed

Development is AI-assisted under explicit engineering rules: changes are specified before they
are built (`openspec/`), statistical code is test-first with calibration against known answers,
reviews are adversarial, and strategy research follows a pre-registration protocol (decide the
test, the threshold and the stopping rule before looking at any outcome). The rules agents follow
live in [CLAUDE.md](CLAUDE.md) and [skills/](skills/).

Strategy research built on this library (pre-registrations, measurements and verdicts) is not
part of this public mirror; it contains the library, its tests and its documentation.

## License

[MIT](LICENSE). Two agent skills are third-party components under Apache-2.0; see [NOTICE](NOTICE).
