"""RED tests for the autocorrelation pre-flight ladder (P3, DG8/DG9/DG10, R#8/R#18).

Tasks 3.1-3.5 of `statistical-calibration-audit`. Covers:
- tier 1: clean series proceeds, Ljung-Box recorded as positive evidence
- tier 2: significant autocorrelation escalates to preserve_trend block permutation
  with a Politis-White block length
- tier 3: significant autocorrelation on a series too short for usable blocks ->
  NOT_VALIDATABLE, no p-value
- independent Fisher-Yates gap/intrabar permutation passes (DG10, R#18)
- the stationary bootstrap path sources its block length from the Politis-White
  provider, not the flat `max(3, 0.1n)` heuristic (DG9, R#8)
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.core.return_series import ReturnSeries, ReturnSeriesKind
from src.simulation.autocorr_detection import (
    AutocorrelationDetector,
    AutocorrelationGate,
    AutocorrTier,
)
from src.simulation.bootstrap_engine import BootstrapEngine

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _series(values: np.ndarray) -> ReturnSeries:
    return ReturnSeries(
        kind=ReturnSeriesKind.IN_MARKET_BARS,
        values=values,
        index=np.arange(len(values)),
        time_in_market=1.0,
        valid=np.ones(len(values), dtype=bool),
    )


class TestAutocorrLadderTier1CleanSeries:
    """DG8 scenario 'Clean series proceeds with evidence'."""

    def test_clean_series_proceeds_with_positive_evidence(self):
        rng = np.random.default_rng(20260819)
        clean = rng.normal(0.0, 0.01, size=250)  # IID: no serial dependence

        decision = AutocorrelationGate.evaluate(_series(clean))

        assert decision.tier is AutocorrTier.PROCEED
        assert decision.is_significant is False
        # The Ljung-Box check result MUST be recorded as POSITIVE EVIDENCE, not
        # merely discarded once the tier is decided.
        assert decision.ljung_box_p_value >= decision.significance_level
        assert decision.ljung_box_statistic >= 0.0
        assert "evidence" in decision.evidence.lower()
        assert decision.block_length is None
        assert decision.warning is None

    def test_requires_in_market_bars(self):
        rng = np.random.default_rng(1)
        all_bars = ReturnSeries(
            kind=ReturnSeriesKind.ALL_BARS,
            values=rng.normal(0.0, 0.01, size=100),
            index=np.arange(100),
            time_in_market=0.5,
            valid=np.ones(100, dtype=bool),
        )
        with pytest.raises(ValueError, match="IN_MARKET_BARS"):
            AutocorrelationGate.evaluate(all_bars)


class TestAutocorrLadderTier2Escalation:
    """DG8 scenario 'Serial correlation escalates'."""

    def test_significant_autocorrelation_escalates_to_block_with_warning(self):
        rng = np.random.default_rng(20260819)
        n = 400
        rho = 0.6
        ar1 = np.empty(n)
        ar1[0] = rng.normal(0.0, 0.01)
        innovations = rng.normal(0.0, 0.01 * np.sqrt(1 - rho**2), size=n)
        for t in range(1, n):
            ar1[t] = rho * ar1[t - 1] + innovations[t]

        decision = AutocorrelationGate.evaluate(_series(ar1))

        assert decision.tier is AutocorrTier.ESCALATE_BLOCK
        assert decision.is_significant is True
        assert decision.ljung_box_p_value < decision.significance_level
        assert decision.block_length is not None and decision.block_length >= 2
        assert decision.n_usable_blocks is not None
        assert decision.n_usable_blocks >= decision.min_usable_blocks_required
        # A prominent warning MUST be attached (spec: "a warning is attached").
        assert decision.warning is not None
        assert "block" in decision.warning.lower()
        # The escalation MUST use the single Politis-White provider, not an
        # inline/ad hoc formula.
        expected_block_length = AutocorrelationDetector.optimal_block_length(ar1)
        assert decision.block_length == expected_block_length


class TestAutocorrLadderTier3NotValidatable:
    """DG8 scenario 'Short series cannot be blocked'."""

    def test_short_significant_series_is_not_validatable(self):
        # A slow sinusoid (period 7) over a series barely above the Ljung-Box
        # floor (15 obs): its dependence horizon is long relative to n, so the
        # RAW (unclamped) Politis-White block-length estimate cannot fit even 2
        # non-overlapping blocks in so few observations.
        n = 15
        t = np.arange(n)
        short_series = 0.01 * np.sin(2 * np.pi * t / 7)

        decision = AutocorrelationGate.evaluate(_series(short_series))

        assert decision.is_significant is True
        assert decision.tier is AutocorrTier.NOT_VALIDATABLE
        assert decision.n_usable_blocks is not None
        assert decision.n_usable_blocks < decision.min_usable_blocks_required
        # No p-value may ever be reported from a null known to be illegal: the
        # ladder itself carries no p_value field, only the verdict + evidence.
        assert not hasattr(decision, "p_value")
        assert decision.warning is None  # escalation warning only fires for tier 2

    def test_series_below_ljung_box_floor_is_not_validatable_not_an_exception(self):
        """Judgment Day P3 round 1, Judge B WARNING: `AutocorrelationGate`'s own
        contract says illegal tests yield a typed tier, never an exception —
        but `ljung_box_test`'s own minimum (15 observations at the default
        max_lag=10) is strictly BELOW `evaluate()`'s own tier-2/tier-3
        threshold, so a 10 <= n < 15 series used to propagate an unhandled
        `ValueError` instead of a typed `NOT_VALIDATABLE` decision.
        """
        rng = np.random.default_rng(20260819)
        for n in (10, 12, 14):
            too_short = rng.normal(0.0, 0.01, size=n)

            decision = AutocorrelationGate.evaluate(_series(too_short))

            assert decision.tier is AutocorrTier.NOT_VALIDATABLE
            assert decision.series_length == n
            assert decision.ljung_box_statistic is None
            assert decision.ljung_box_p_value is None
            assert decision.warning is None
            assert "15" in decision.evidence or "Ljung-Box" in decision.evidence


class TestIndependentGapAndIntrabarPermutation:
    """DG10 both scenarios, R#18: gap and intrabar draws are independent passes."""

    def _make_ohlc(self, n=60, seed=7):
        import pandas as pd

        from src.preprocessing import OHLCData

        rng = np.random.default_rng(seed)
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        close = 100 + np.cumsum(rng.normal(0, 0.5, n))
        open_ = close + rng.normal(0, 0.1, n)
        high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.05, n))
        low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.05, n))
        df = pd.DataFrame(
            {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": 1000},
            index=dates,
        )
        return OHLCData(data=df, symbol="TEST", timeframe="1d", is_log_space=False).to_log_space()

    def test_gap_and_intrabar_indices_are_independently_drawn(self, monkeypatch):
        from src.simulation.monte_carlo_engine import MonteCarloEngine

        captured = {}
        engine = MonteCarloEngine(use_gpu=False, random_state=123)

        original = engine._generate_random_permutation_indices

        def _spy(n_movements, n_permutations, use_gpu):
            result = original(n_movements, n_permutations, use_gpu)
            captured.setdefault("calls", []).append(result.copy())
            return result

        monkeypatch.setattr(engine, "_generate_random_permutation_indices", _spy)

        ohlc = self._make_ohlc()
        engine.generate_permutation_batch(ohlc, n_permutations=5, seed=42)

        # Two independent Fisher-Yates passes MUST occur: one for the intrabar
        # group, one for gaps — never a single shared draw reused for both.
        assert len(captured["calls"]) == 2
        intrabar_call, gap_call = captured["calls"]
        assert not np.array_equal(intrabar_call, gap_call)

    def test_close_only_strategy_sees_valid_single_price_null(self):
        """Close-to-close returns remain a valid single-price permutation null
        even though gap and intrabar are now drawn independently."""
        from src.simulation.monte_carlo_engine import MonteCarloEngine

        engine = MonteCarloEngine(use_gpu=False, random_state=99)
        ohlc = self._make_ohlc()
        permuted = engine.generate_permutation_batch(ohlc, n_permutations=3, seed=99)

        assert len(permuted) == 3
        for perm in permuted:
            close_col = perm.data["Close"].values
            # Still a legitimate, finite, non-degenerate close-to-close series —
            # the two-pass draw does not corrupt or drop the close price path.
            assert np.all(np.isfinite(close_col))
            assert len(close_col) == len(ohlc.data)
            assert not np.allclose(close_col, ohlc.data["Close"].values)


class TestStationaryBootstrapUsesPolitisWhiteProvider:
    """DG9 scenario 'Stationary path uses the automatic rule', R#8."""

    def test_n2000_block_length_not_flat_heuristic(self):
        rng = np.random.default_rng(20260819)
        n = 2000
        data = rng.normal(0.0, 0.01, size=n)

        provider_length = AutocorrelationDetector.optimal_block_length(data)
        flat_heuristic_length = max(3, int(0.1 * n))  # the old bootstrap_engine.py:172 formula

        assert provider_length != flat_heuristic_length

        engine = BootstrapEngine(use_gpu=False, random_state=20260819)
        samples = engine.resample(data, n_bootstrap=5, method="stationary")
        assert samples.shape == (5, n)

    def test_stationary_path_calls_the_single_provider(self, monkeypatch):
        rng = np.random.default_rng(20260819)
        data = rng.normal(0.0, 0.01, size=2000)

        calls = []
        original = AutocorrelationDetector.optimal_block_length

        def _spy(cls_data):
            calls.append(cls_data)
            return original(cls_data)

        monkeypatch.setattr(AutocorrelationDetector, "optimal_block_length", staticmethod(_spy))

        engine = BootstrapEngine(use_gpu=False, random_state=20260819)
        engine.resample(data, n_bootstrap=2, method="stationary")

        assert len(calls) == 1  # the provider, not the flat 0.1n heuristic, was consulted


class TestBlockLengthMatchesArchReference:
    """Judgment Day P3 round 1, Judge A finding 4: numeric ground-truth check
    against `arch.bootstrap.optimal_block_length` / `_single_optimal_block`.

    Series generated exactly per the orchestrator's reference script
    (seed `default_rng(42)`, cases drawn in this exact order from one shared
    generator instance — reordering or reseeding changes every downstream
    draw). The two "no consecutive insignificant run found" cases (AR(1)
    rho=0.97, and the period-25 sinusoid) exercise the search-failure
    fallback this fix corrected; the two others exercise the ordinary
    convergent path and were ALREADY exact before this fix.
    """

    @staticmethod
    def _reference_cases():
        rng = np.random.default_rng(42)
        cases = {}

        x = np.zeros(2000)
        for t in range(1, 2000):
            x[t] = 0.5 * x[t - 1] + rng.standard_normal()
        cases["AR1_rho0.5_n2000"] = x

        cases["whitenoise_n2000"] = rng.standard_normal(2000)

        x = np.zeros(400)
        for t in range(1, 400):
            x[t] = 0.97 * x[t - 1] + rng.standard_normal()
        cases["AR1_rho0.97_n400"] = x

        t = np.arange(300)
        cases["sinusoid_n300"] = np.sin(2 * np.pi * t / 25) + 0.3 * rng.standard_normal(300)

        return cases

    def test_convergent_cases_match_arch_to_high_precision(self):
        cases = self._reference_cases()
        expected = {
            "AR1_rho0.5_n2000": 13.787972730750893,
            "whitenoise_n2000": 1.8764167774338685,
        }
        for name, series in cases.items():
            if name not in expected:
                continue
            value = AutocorrelationDetector._raw_block_length_estimate(series)
            assert value == pytest.approx(expected[name], abs=1e-9), name

    def test_search_failure_fallback_cases_match_arch(self):
        """The two cases where no consecutive insignificant Ljung-Box window is
        found within the search range: BEFORE this fix, the peak-correlation
        fallback underestimated these by 5-10x (AR1 rho=0.97: 5.58 vs the
        reference's 30.60; sinusoid: 4.88 vs 52.0 clamped at b_max).
        """
        cases = self._reference_cases()
        expected = {
            "AR1_rho0.97_n400": 30.59797028412169,
            "sinusoid_n300": 52.0,
        }
        for name, series in cases.items():
            if name not in expected:
                continue
            value = AutocorrelationDetector._raw_block_length_estimate(series)
            assert value == pytest.approx(expected[name], rel=1e-6), name


class TestP3TokensRegisteredBeforeFingerprinting:
    """Judgment Day P3 round 1, Judge B CRITICAL: `generate_strategy_fingerprint`
    runs at the START of a validation run, before any P3 algorithm function
    ever executes. The three P3 cache tokens (`autocorr_ladder`,
    `block_length_provider`, `gap_permutation`) MUST already be present in
    `registered_tokens()` by then, in every process that can read the
    persistent cache — otherwise a fresh process's fingerprint is identical to
    pre-P3 and serves a stale HIT for an old-algorithm result, and the
    cache-hit path means the tokens never register at all (D3's core
    guarantee: a MISSING registration must only ever cost an extra cache
    MISS, never risk a stale HIT).

    Runs in a genuinely FRESH subprocess: within the same pytest process,
    other test modules may have already imported everything, making this
    assertion trivially (and misleadingly) true even if the registration
    were still function-scoped.
    """

    def test_tokens_registered_on_production_entry_order_without_calling_any_p3_function(self):
        # Mirrors the real production entry path (`strategy_validation_analysis.py`'s
        # FIRST import is `from src.core.backtest import Backtester`) — never
        # imports `src.simulation` directly, and never calls
        # `optimal_block_length` / `AutocorrelationGate.evaluate` /
        # `generate_permutation_batch`.
        script = (
            "from src.core.backtest import Backtester\n"
            "from src.core.cache.algo_registry import registered_tokens\n"
            "names = {t.name for t in registered_tokens()}\n"
            "required = {'autocorr_ladder', 'block_length_provider', 'gap_permutation'}\n"
            "missing = sorted(required - names)\n"
            "print('MISSING:' + ','.join(missing) if missing else 'OK')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            cwd=str(_REPO_ROOT),
            timeout=60,
        )
        assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
        assert result.stdout.strip() == "OK", f"stdout={result.stdout!r} stderr={result.stderr!r}"

    def test_tokens_registered_on_simulation_first_then_core_order(self):
        """Judgment Day P3 round 2, Judge B CRITICAL: `src.simulation.calibration.*`
        imported before `src.core` genuinely raises `ImportError` inside the
        module-level registration attempt (reentrant `src.core` <->
        `src.simulation` cycle) — Python never re-runs an already-imported
        module's top-level code, so a single `except: pass` leaves the tokens
        permanently missing even once `src.core.backtest` becomes importable
        later in the same process. Fixed via an immediate retry (see the
        module note in `autocorr_detection.py`) plus reinforcement from
        `src/core/tester.py`'s own module scope.
        """
        script = (
            "from src.simulation.calibration.assertions import assert_size_contains_alpha\n"
            "from src.core.backtest import Backtester\n"
            "from src.core.cache.algo_registry import registered_tokens\n"
            "names = {t.name for t in registered_tokens()}\n"
            "required = {'autocorr_ladder', 'block_length_provider', 'gap_permutation'}\n"
            "missing = sorted(required - names)\n"
            "print('MISSING:' + ','.join(missing) if missing else 'OK')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            cwd=str(_REPO_ROOT),
            timeout=60,
        )
        assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
        assert result.stdout.strip() == "OK", f"stdout={result.stdout!r} stderr={result.stderr!r}"

    def test_actual_judge_scenario_plain_pytest_collection_order(self):
        """End-to-end, one process: `pytest.main()` runs the real
        `test_harness_self_validation.py` (imports `src.simulation.*` first)
        + `test_persistent_cache_integration.py` (real fingerprinting), then
        checks token completeness in that same process. `pytest.main()`'s own
        pass/fail is irrelevant (those files may have unrelated pre-existing
        failures out of this phase's manifest); only the import side effects
        matter.
        """
        script = (
            "import pytest\n"
            "pytest.main(['-q', '--no-header',\n"
            "    'tests/calibration/test_harness_self_validation.py',\n"
            "    'tests/integration/test_persistent_cache_integration.py'])\n"
            "from src.core.cache.algo_registry import registered_tokens\n"
            "names = {t.name for t in registered_tokens()}\n"
            "required = {'autocorr_ladder', 'block_length_provider', 'gap_permutation'}\n"
            "missing = sorted(required - names)\n"
            "print('MISSING:' + ','.join(missing) if missing else 'OK')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            cwd=str(_REPO_ROOT),
            timeout=180,
        )
        assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
        assert result.stdout.strip().endswith("OK"), f"stdout={result.stdout!r} stderr={result.stderr!r}"
