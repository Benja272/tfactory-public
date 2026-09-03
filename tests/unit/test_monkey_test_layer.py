"""Unit tests for MonkeyTestLayer after the P5 redesign.

The B5-era tests that pinned the random-signal sampler (`p_hold`,
`match_activity`, the quasi-Monte-Carlo / Dirichlet generators and their
clamping behaviour) are GONE: D4 (revised 2026-08-24) replaced random signal
generation with an exposure-segment re-placement null over the strategy's own
trades, so there is no hold probability left to match or clamp.

What survives from B5 is the SCOPE question — the monkey comparison must run on
OOS bars only by default — and it is asserted here against behaviour the layer
actually exhibits rather than against a patched-out collaborator.
"""

from typing import Any, Dict, Union

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from src.core.backtest import Backtester
from src.core.result_types.tester_results import MonkeyTestResults, RandomDistributionStats
from src.core.return_series import ReturnSeriesKind
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import MonkeyTestLayerConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.monkey_test_layer import (
    RESERVED_TRAILING_FLAT_BARS,
    MonkeyTestLayer,
    alternative_for_metric,
)
from src.core.validation.results.monkey_test_results import MonkeyPlacementResults, PlacementAlgorithm
from src.preprocessing import MetricType, OHLCData
from src.simulation.calibration.tiers import REJECTED_B_VALUES
from src.simulation.resampling import Alternative

_SEED = 4242


def _make_prices(n: int, seed: int = _SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.005,
            "Low": prices * 0.995,
            "Close": prices,
            "Volume": np.full(n, 1000),
        },
        index=dates,
    )


def _alternating_positions(n: int, duration: int = 6, gap: int = 8) -> NDArray[np.float64]:
    """Pre-formed positions: a long block every ``duration + gap`` bars."""
    positions = np.zeros(n, dtype=float)
    start = gap
    while start + duration <= n - gap:
        positions[start : start + duration] = 1.0
        start += duration + gap
    return positions


class _WindowIndexedStrategy(Strategy):
    """Positions derived from bar POSITION, so any window slice stays valid.

    Using the integer offset inside whatever frame it is handed means the same
    class produces a consistent trading pattern for both the OOS slice and the
    full dataset, which is what lets the scope test compare the two directly.
    """

    SIGNALS_ARE_EVENTS = False
    ALLOW_LONG = True
    ALLOW_SHORT = False

    def _validate_parameters(self) -> None:
        return None

    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        return self.generate_holding_signals(data).iloc[:, 0]

    def generate_holding_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        frame = data.data if isinstance(data, OHLCData) else data
        return pd.DataFrame({"strategy_0": _alternating_positions(len(frame))}, index=frame.index)


def _make_context(full_n: int = 400, oos_n: int = 150) -> LayerExecutionContext:
    frame = _make_prices(full_n)
    ohlc = OHLCData(frame, symbol="TEST", timeframe="1d", is_log_space=False)
    memory_cache: Dict[str, Any] = {"_optimization_cache": {0: {"best_params": {}}}}
    return LayerExecutionContext(
        data=ohlc,
        strategy_class=_WindowIndexedStrategy,
        optimizer=None,
        memory_cache=memory_cache,
        random_state=_SEED,
        data_boundaries={
            "insample_start": 0,
            "insample_end": full_n - oos_n,
            "oos_start": full_n - oos_n,
            "oos_end": full_n,
        },
        backtester_oos=Backtester(slippage=0.001, commission=0.001, commission_type="percentage"),
        backtester_insample=Backtester(slippage=0.001, commission=0.001, commission_type="percentage"),
    )


class TestOOSScope:
    """use_oos_only controls the window the whole comparison runs on."""

    def test_default_run_scores_only_the_oos_window(self):
        full_n, oos_n = 400, 150
        context = _make_context(full_n=full_n, oos_n=oos_n)
        config = MonkeyTestLayerConfig(n_monkey_strategies=20, metric=MetricType.TOTAL_RETURN, use_oos_only=True)

        result = MonkeyTestLayer()._execute_layer(context, config)

        # compute_log_returns() drops the first bar of the sliced window, and
        # RESERVED_TRAILING_FLAT_BARS more carry no layout in ANY column.
        assert result.granularity.window_bars == oos_n - 1 - RESERVED_TRAILING_FLAT_BARS
        assert result.layout_bars == result.granularity.window_bars
        assert result.oos_only is True

    def test_full_dataset_run_scores_every_bar(self):
        full_n, oos_n = 400, 150
        context = _make_context(full_n=full_n, oos_n=oos_n)
        config = MonkeyTestLayerConfig(n_monkey_strategies=20, metric=MetricType.TOTAL_RETURN, use_oos_only=False)

        result = MonkeyTestLayer()._execute_layer(context, config)

        assert result.granularity.window_bars == full_n - 1 - RESERVED_TRAILING_FLAT_BARS
        assert result.oos_only is False
        # A wider window holds strictly more trades than the OOS slice alone.
        assert result.n_segments > 10


class TestResultSurface:
    """The typed evidence P11 renders, and the field P5 retired."""

    def test_layer_returns_the_placement_result_and_keeps_the_shared_contract(self):
        context = _make_context()
        config = MonkeyTestLayerConfig(n_monkey_strategies=20, metric=MetricType.TOTAL_RETURN)

        result = MonkeyTestLayer()._execute_layer(context, config)

        # Still a MonkeyTestResults, so the orchestrator keeps resolving the
        # layer status from `recommendation` exactly as before.
        assert isinstance(result, MonkeyPlacementResults)
        assert isinstance(result, MonkeyTestResults)
        assert result.recommendation in ("PASS", "FAIL", "NOT_VALIDATABLE")
        assert result.placement_algorithm is PlacementAlgorithm.SEGMENT_REPLACEMENT
        assert result.series_kind is ReturnSeriesKind.IN_MARKET_BARS
        assert result.n_valid == 20
        assert result.n_attempted == 20
        assert result.n_random_strategies == 20

    def test_the_default_replicate_count_attains_an_exact_level(self):
        """B=1000 is rejected outright by the calibration tiers, so it cannot
        be the layer's default either.

        A permutation-style p-value is `(b+1)/(m+1)`, so the attained level is
        exact only when `alpha * (B+1)` is an integer. At the default
        alpha=0.05, B=1000 gives 50.05 — the test's real level is NOT 0.05,
        which is why `tiers.REJECTED_B_VALUES` lists it. B=999 gives exactly
        50 and the same order of runtime.
        """
        config = MonkeyTestLayerConfig()

        assert config.n_monkey_strategies == 999
        assert config.n_monkey_strategies not in REJECTED_B_VALUES
        attained = config.alpha * (config.n_monkey_strategies + 1)
        assert attained == pytest.approx(round(attained))

    def test_retired_hold_probability_field_is_gone(self):
        """The activity-matched sampler was deleted, so its metadata is too."""
        assert not hasattr(
            MonkeyTestResults(
                original_performance=0.2,
                percentile_rank=96.0,
                p_value=0.04,
                is_significant=True,
                random_distribution=RandomDistributionStats(
                    mean=0.1, std=0.05, min=0.0, max=0.3, p5=0.02, p95=0.25, skewness=0.1, kurtosis=0.0
                ),
                n_random_strategies=1000,
                recommendation="PASS",
            ),
            "empirical_hold_prob",
        )


class TestPValueFloor:
    """DG1: the shared primitive's floor reaches the layer's verdict."""

    def test_p_value_never_reaches_zero_and_respects_its_floor(self):
        context = _make_context()
        config = MonkeyTestLayerConfig(n_monkey_strategies=49, metric=MetricType.TOTAL_RETURN)

        result = MonkeyTestLayer()._execute_layer(context, config)

        assert result.p_min == pytest.approx(1.0 / 50.0)
        assert result.p_value >= result.p_min
        assert result.p_value > 0.0
        assert result.p_value <= 1.0

    def test_drawdown_criterion_uses_the_lower_tail(self):
        """A metric where lower is better must not be tested in the upper tail."""
        assert alternative_for_metric(MetricType.MAX_DRAWDOWN) is Alternative.LESS
        assert alternative_for_metric(MetricType.TOTAL_RETURN) is Alternative.GREATER
        assert alternative_for_metric(MetricType.ROMAD) is Alternative.GREATER


class TestPhaseReportWiring:
    """11.16: the layer must call MonkeyTestReportGenerator, mirroring every
    other layer's `enable_phase_reports`/`output_dir`-gated wiring."""

    def test_the_layer_publishes_the_report_path_when_reports_are_enabled(self, tmp_path):
        context = _make_context()
        context.enable_phase_reports = True
        context.output_dir = tmp_path
        context.strategy_name = "TestStrategy"
        config = MonkeyTestLayerConfig(n_monkey_strategies=20, metric=MetricType.TOTAL_RETURN)

        result = MonkeyTestLayer()._execute_layer(context, config)

        assert result.detailed_report_path, "the layer produced no monkey-test report path"
        from pathlib import Path

        assert Path(result.detailed_report_path).exists()

    def test_no_report_is_generated_when_reports_are_disabled(self, tmp_path):
        context = _make_context()
        context.enable_phase_reports = False
        context.output_dir = tmp_path
        config = MonkeyTestLayerConfig(n_monkey_strategies=20, metric=MetricType.TOTAL_RETURN)

        result = MonkeyTestLayer()._execute_layer(context, config)

        assert result.detailed_report_path is None
        assert not any(tmp_path.iterdir())


class TestReproducibility:
    """The whole null is a pure function of the context seed."""

    def test_same_seed_reproduces_the_null_distribution_exactly(self):
        config = MonkeyTestLayerConfig(n_monkey_strategies=25, metric=MetricType.TOTAL_RETURN)

        first = MonkeyTestLayer()._execute_layer(_make_context(), config)
        second = MonkeyTestLayer()._execute_layer(_make_context(), config)

        assert first.null_statistics == second.null_statistics
        assert first.p_value == second.p_value

    def test_the_default_romad_configuration_is_reproducible_too(self):
        """C2: reproducibility must hold for the DEFAULT criterion, not only
        for the fast TOTAL_RETURN one every other test happens to use."""
        config = MonkeyTestLayerConfig(n_monkey_strategies=25, metric=MetricType.ROMAD)

        first = MonkeyTestLayer()._execute_layer(_make_context(), config)
        second = MonkeyTestLayer()._execute_layer(_make_context(), config)

        assert first.null_statistics == second.null_statistics
        assert first.original_performance == second.original_performance
        assert first.p_value == second.p_value

    def test_a_different_seed_moves_the_null(self):
        config = MonkeyTestLayerConfig(n_monkey_strategies=25, metric=MetricType.TOTAL_RETURN)

        context = _make_context()
        baseline = MonkeyTestLayer()._execute_layer(context, config)

        other = _make_context()
        other.random_state = _SEED + 1
        shifted = MonkeyTestLayer()._execute_layer(other, config)

        assert baseline.null_statistics != shifted.null_statistics
        assert baseline.original_performance == pytest.approx(shifted.original_performance)
