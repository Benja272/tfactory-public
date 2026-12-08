"""
Autocorrelation detection for time series data.

This module provides methods to detect autocorrelation in time series,
which is crucial for selecting appropriate bootstrap methods.
Enhanced with financial-specific pattern detection.
"""

import warnings
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Dict, Optional

import numpy as np
from scipy.stats import chi2, ttest_ind
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, acovf, adfuller

from src.simulation.autocorr_results import (
    ArchEffectsResult,
    AutocorrelationResult,
    FinancialAutocorrMetrics,
    FinancialComprehensiveAnalysis,
    FinancialRiskIndicators,
    LeverageEffectsResult,
    LjungBoxResult,
    RegimeAutocorrelation,
    RegimeDependenceResult,
    SeriesAnalysis,
)

if TYPE_CHECKING:
    from src.core.return_series import ReturnSeries

# NOTE: `..core.return_series` (RS6 check in `AutocorrelationGate.evaluate`)
# is imported LAZILY where used — unrelated to the token discussion below.
#
# D3 cache-token registration (Judgment Day P3 round 1+2, Judge B CRITICAL):
# `generate_config_hash` folds `registered_tokens()` into the fingerprint
# BEFORE any P3 function runs, so lazy-only registration risks a stale cache
# HIT. Round 1's single `try/except ImportError` was NOT sufficient: a plain
# `pytest` run collecting `tests/calibration/` first imports `src.simulation.*`
# before `src.core` is importable, hits the reentrant `src.core` <->
# `src.simulation` cycle, and Python never re-runs an already-imported
# module's top-level code — so the tokens stayed permanently missing even
# once `src.core` became importable later in the same process.
#
# KEY FINDING (round 2, empirically proven): that first failing attempt's own
# nested execution reaches `core/__init__.py`'s `.backtest` import (which
# loads `.cache.algo_registry`) BEFORE failing later at `.tester` — so by the
# time the `ImportError` is caught here, `..core.cache.algo_registry` is
# ALREADY importable (orphaned in `sys.modules`). An IMMEDIATE RETRY inside
# the except therefore succeeds deterministically, robust to every import
# order — unlike a `src/core/tester.py`-only fix, which was tried first and
# found insufficient (`from src.core.backtest import Backtester` alone
# resolves via an already-cached submodule shortcut and never re-triggers
# `.tester`'s body). `ensure_autocorr_tokens_registered()` is ALSO called
# from `tester.py`'s module scope (manifest extension granted) as a
# secondary, idempotent reinforcement.


def ensure_autocorr_tokens_registered() -> None:
    """Idempotently register this module's two P3 cache tokens
    (`autocorr_ladder`, `block_length_provider`). Retries once immediately on
    `ImportError` — see the module note above for why that retry is
    deterministic, not speculative.
    """
    try:
        from src.core.cache.algo_registry import register_algo_token
    except ImportError:
        from src.core.cache.algo_registry import register_algo_token  # retry: see module note

    # v2 (P4b, task 4b.6b): the ladder's decision rule changed from the MINIMUM
    # Ljung-Box p-value across 10 cumulative lags to ONE test at a prespecified
    # lag. Unchanged inputs now produce a different tier on borderline series,
    # and every cached statistic downstream of a tier decision must invalidate.
    register_algo_token("autocorr_ladder", "v2")
    register_algo_token("block_length_provider", "v1")


# NOTE (import-cycle fix, 2026-08-25): the module-scope call to ensure_autocorr_tokens_registered()
# moved to src/simulation/__init__.py (after every submodule has loaded). Calling it here
# imported src.core mid-module, and src/core/tester.py re-entered the still-partial
# src.simulation package — the swallowed ImportError left orphaned src.core.* entries in
# sys.modules and later imports of src.visualization failed with KeyError: 'src.core'.


class AutocorrelationDetector:
    """
    Detects autocorrelation in time series data with financial-specific enhancements.

    Features:
    - Standard autocorrelation detection (backward compatible)
    - ARCH/GARCH effect detection for volatility clustering
    - Leverage effect testing for asymmetric volatility
    - Extended lag testing for financial time series
    - Regime-aware autocorrelation analysis
    """

    @staticmethod
    def detect_autocorrelation(
        data: np.ndarray, max_lag: int = 10, financial_mode: bool = False
    ) -> AutocorrelationResult:
        """
        Detect autocorrelation in time series data.

        Args:
            data: Time series data
            max_lag: Maximum lag to test
            financial_mode: If True, uses financial-specific settings

        Returns:
            AutocorrelationResult with the ACF, its significant lags and (financial mode) extra metrics
        """
        if len(data) < 10:
            raise ValueError(
                f"Autocorrelation analysis requires minimum 10 observations for reliable estimates, "
                f"got {len(data)}. Fewer observations produce unstable autocorrelation coefficients."
            )

        if len(data) < 20:
            warnings.warn(
                f"Autocorrelation analysis with {len(data)} observations may be unreliable. "
                f"Autocorrelation function stabilizes with larger samples (recommended minimum: 20).",
                UserWarning,
                stacklevel=2,
            )

        n = len(data)

        # Enhanced lag selection for financial data
        if financial_mode:
            # Financial data: test up to n/2 to capture longer dependencies
            max_lag = min(max_lag, max(10, n // 2))
        else:
            # Original behavior for backward compatibility
            max_lag = min(max_lag, n // 4)

        # Calculate autocorrelation function using statsmodels
        acf_result = acf(data, nlags=max_lag, alpha=0.05)

        # Handle different return types from statsmodels
        if isinstance(acf_result, tuple):
            acf_values = acf_result[0]
            confint = acf_result[1] if len(acf_result) > 1 else None
        else:
            acf_values = acf_result
            confint = None

        # First-order autocorrelation
        first_order_acf = float(acf_values[1]) if len(acf_values) > 1 else 0.0

        # Find significant lags (outside confidence interval)
        significant_lags = []
        if confint is not None:
            for lag in range(1, len(acf_values)):
                if lag < len(confint) and (acf_values[lag] < confint[lag][0] or acf_values[lag] > confint[lag][1]):
                    significant_lags.append(lag)

        # Add financial-specific analysis if requested
        financial = AutocorrelationDetector._financial_analysis(data, acf_values) if financial_mode else None

        return AutocorrelationResult(
            first_order_acf=first_order_acf,
            max_significant_lag=max(significant_lags) if significant_lags else 0,
            num_significant_lags=len(significant_lags),
            acf_values=acf_values.tolist(),
            financial=financial,
        )

    @staticmethod
    def _financial_analysis(data: np.ndarray, acf_values: np.ndarray) -> FinancialAutocorrMetrics:
        """
        Perform financial-specific time series analysis.

        Args:
            data: Time series data (returns)
            acf_values: Autocorrelation function values

        Returns:
            FinancialAutocorrMetrics (fields None when the ACF is too short)
        """
        long_range_autocorr: Optional[float] = None
        market_pattern: Optional[str] = None
        short_term_persistence_value: Optional[float] = None

        # Long-range autocorrelation (financial series often have longer dependencies)
        if len(acf_values) > 20:
            long_range_acf = np.mean(np.abs(acf_values[10:21]))  # lags 10-20
            long_range_autocorr = float(long_range_acf)

        # Momentum vs mean reversion classification
        if len(acf_values) > 5:
            short_term_persistence = np.mean(acf_values[1:6])  # lags 1-5
            if short_term_persistence > 0.05:
                pattern = "momentum"
            elif short_term_persistence < -0.05:
                pattern = "mean_reversion"
            else:
                pattern = "random_walk"
            market_pattern = pattern
            short_term_persistence_value = float(short_term_persistence)

        return FinancialAutocorrMetrics(
            long_range_autocorr=long_range_autocorr,
            market_pattern=market_pattern,
            short_term_persistence=short_term_persistence_value,
        )

    @staticmethod
    def detect_arch_effects(data: np.ndarray, max_lag: int = 5) -> ArchEffectsResult:
        """
        Detect ARCH/GARCH effects (volatility clustering) in financial returns.

        Args:
            data: Time series data (typically returns)
            max_lag: Maximum lag for ARCH test

        Returns:
            ArchEffectsResult; `reason` is set when the test could not be run
        """
        if len(data) < max_lag + 5:
            return ArchEffectsResult(
                has_arch_effects=False,
                arch_statistic=0.0,
                arch_p_value=1.0,
                volatility_clustering_strength=None,
                reason="Insufficient data for ARCH testing",
            )

        # Engle's ARCH test using squared residuals
        residuals = data - np.mean(data)
        squared_residuals = residuals**2

        # LM test for ARCH effects
        # Regress squared residuals on lagged squared residuals
        y = squared_residuals[max_lag:]
        X = np.column_stack([squared_residuals[max_lag - i - 1 : -i - 1] for i in range(max_lag)])

        # Add constant
        X = np.column_stack([np.ones(len(X)), X])

        # OLS regression
        try:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
        except np.linalg.LinAlgError:
            # Intended fallback: SVD non-convergence is reported as "test not run" via `reason`
            # (statistic 0, p-value 1), never as evidence for ARCH effects.
            return ArchEffectsResult(
                has_arch_effects=False,
                arch_statistic=0.0,
                arch_p_value=1.0,
                volatility_clustering_strength=None,
                reason="Numerical issues in ARCH test",
            )

        fitted = X @ beta
        residuals_arch = y - fitted

        # LM statistic
        n = len(y)
        ssr_restricted = np.sum((y - np.mean(y)) ** 2)
        ssr_unrestricted = np.sum(residuals_arch**2)

        lm_statistic = n * (1 - ssr_unrestricted / ssr_restricted)

        # Chi-square p-value (approximate)
        p_value = 1 - chi2.cdf(lm_statistic, df=max_lag)

        return ArchEffectsResult(
            has_arch_effects=bool(p_value < 0.05),
            arch_statistic=float(lm_statistic),
            arch_p_value=float(p_value),
            volatility_clustering_strength=float(np.std(squared_residuals) / np.mean(squared_residuals)),
            reason=None,
        )

    @staticmethod
    def detect_leverage_effects(data: np.ndarray, window_size: int = 20) -> LeverageEffectsResult:
        """
        Detect leverage effects (asymmetric volatility response) in returns.

        Args:
            data: Time series data (returns)
            window_size: Window for volatility calculation

        Returns:
            LeverageEffectsResult; `reason` is set when the test could not be run
        """
        if len(data) < window_size * 2:
            return AutocorrelationDetector._leverage_not_run("Insufficient data for leverage testing")

        # Calculate rolling volatility
        volatility = np.array(
            [
                np.std(data[i : i + window_size]) if i + window_size <= len(data) else np.nan
                for i in range(len(data) - window_size + 1)
            ]
        )

        # Align data
        aligned_returns = data[window_size - 1 : -1]  # One lag
        future_volatility = volatility[1:]  # Next period volatility

        # Remove NaN values
        valid_mask = ~(np.isnan(aligned_returns) | np.isnan(future_volatility))
        aligned_returns = aligned_returns[valid_mask]
        future_volatility = future_volatility[valid_mask]

        if len(aligned_returns) < 30:
            return AutocorrelationDetector._leverage_not_run("Insufficient valid data after preprocessing")

        # Separate positive and negative returns
        pos_mask = aligned_returns > 0
        neg_mask = aligned_returns < 0

        if not np.any(pos_mask) or not np.any(neg_mask):
            return AutocorrelationDetector._leverage_not_run("Insufficient positive or negative returns")

        # Calculate average volatility impact
        pos_vol_impact = np.mean(future_volatility[pos_mask])
        neg_vol_impact = np.mean(future_volatility[neg_mask])

        # Leverage ratio (negative returns should increase volatility more)
        leverage_ratio = neg_vol_impact / pos_vol_impact if pos_vol_impact > 0 else 1.0

        # Statistical test for asymmetry
        test_result = ttest_ind(future_volatility[neg_mask], future_volatility[pos_mask], equal_var=False)
        p_val = test_result.__getattribute__("pvalue")

        return LeverageEffectsResult(
            has_leverage_effects=bool(leverage_ratio > 1.1 and p_val < 0.1),  # 10% significance
            leverage_ratio=float(leverage_ratio),
            asymmetry_p_value=float(p_val),
            pos_vol_impact=float(pos_vol_impact),
            neg_vol_impact=float(neg_vol_impact),
            reason=None,
        )

    @staticmethod
    def _leverage_not_run(reason: str) -> LeverageEffectsResult:
        """Result of a leverage test that could not run for lack of usable data (no evidence either way)."""
        return LeverageEffectsResult(
            has_leverage_effects=False,
            leverage_ratio=0.0,
            asymmetry_p_value=1.0,
            pos_vol_impact=None,
            neg_vol_impact=None,
            reason=reason,
        )

    @staticmethod
    def ljung_box_test(data: np.ndarray, max_lag: int = 10, return_df: bool = False) -> LjungBoxResult:
        """
        Perform Ljung-Box test for autocorrelation using statsmodels.

        Args:
            data: Time series data
            max_lag: Maximum lag to test
            return_df: Whether to return full dataframe

        Returns:
            LjungBoxResult (per-lag `dataframe` only when `return_df`)
        """
        if len(data) < max_lag + 5:
            raise ValueError(
                f"Ljung-Box test requires minimum {max_lag + 5} observations for {max_lag} lags "
                f"to ensure reliable test statistics, got {len(data)}. Test asymptotic properties "
                f"require sufficient degrees of freedom."
            )

        if len(data) < max_lag + 1:
            raise ValueError(f"Need at least {max_lag + 1} observations for Ljung-Box test with {max_lag} lags")

        # Use statsmodels implementation
        result = acorr_ljungbox(data, lags=max_lag, return_df=return_df)

        if return_df:
            # Return the full dataframe
            df = result
            return LjungBoxResult(
                min_p_value=float(df["lb_pvalue"].min()) if "lb_pvalue" in df.columns else 0.0,
                max_statistic=float(df["lb_stat"].max()) if "lb_stat" in df.columns else 0.0,
                statistic=None,
                p_value=None,
                dataframe=df,
            )
        else:
            # statsmodels returns a DataFrame by default, extract values
            if hasattr(result, "iloc"):
                # It's a DataFrame, extract the last row values
                lb_stat = result["lb_stat"].iloc[-1]
                lb_pvalue = result["lb_pvalue"].iloc[-1]
                min_p_value = result["lb_pvalue"].min()
                max_statistic = result["lb_stat"].max()
            else:
                # Handle unexpected return format
                raise ValueError("Unexpected return format from acorr_ljungbox")

            return LjungBoxResult(
                min_p_value=float(min_p_value),
                max_statistic=float(max_statistic),
                statistic=float(lb_stat),
                p_value=float(lb_pvalue),
                dataframe=None,
            )

    @staticmethod
    def recommend_method(
        data: np.ndarray,
        autocorr_threshold: float = 0.1,
        significance_level: float = 0.05,
        financial_mode: bool = False,
    ) -> str:
        """
        Recommend bootstrap method based on autocorrelation analysis.
        Enhanced with financial-specific logic.

        Args:
            data: Time series data
            autocorr_threshold: Threshold for first-order autocorrelation
            significance_level: Significance level for Ljung-Box test
            financial_mode: If True, uses financial-specific method selection

        Returns:
            Recommended method: 'simple', 'block', 'stationary', or 'garch_bootstrap'
        """
        if len(data) < 10:
            raise ValueError(
                f"Bootstrap method recommendation requires minimum 10 observations for autocorrelation analysis, "
                f"got {len(data)}. Cannot reliably assess temporal dependence structure with fewer observations."
            )

        if len(data) < 3:
            # Too few observations, default to simple
            return "simple"

        try:
            # Basic autocorrelation analysis
            acf_results = AutocorrelationDetector.detect_autocorrelation(data, financial_mode=financial_mode)
            first_order_acf = abs(acf_results.first_order_acf)

            # Enhanced lag testing for financial data
            if financial_mode:
                max_lag_test = min(20, len(data) // 2)  # Extended lag testing
            else:
                max_lag_test = min(10, len(data) // 4)  # Original behavior

            # Ljung-Box test
            lb_results = AutocorrelationDetector.ljung_box_test(data, max_lag=max_lag_test)
            lb_p_value = lb_results.min_p_value

            # Financial-specific analysis
            if financial_mode:
                # Test for ARCH effects
                arch_results = AutocorrelationDetector.detect_arch_effects(data)
                has_arch = arch_results.has_arch_effects

                # Test for leverage effects
                leverage_results = AutocorrelationDetector.detect_leverage_effects(data)
                has_leverage = leverage_results.has_leverage_effects

                # Enhanced decision logic for financial data
                if has_arch and has_leverage:
                    return "garch_bootstrap"  # Need GARCH-aware bootstrap
                elif has_arch or first_order_acf > autocorr_threshold * 2:
                    return "stationary"  # Moderate dependence
                elif first_order_acf > autocorr_threshold or lb_p_value < significance_level:
                    return "block"  # Standard temporal dependence
                else:
                    return "simple"  # No significant dependence

            else:
                # Original logic for backward compatibility
                if first_order_acf < autocorr_threshold and lb_p_value > significance_level:
                    return "simple"
                else:
                    return "block"

        except (ValueError, np.linalg.LinAlgError):
            # Intended fallback: a diagnostic that cannot run on this series (statsmodels rejects the
            # lag count or sample with ValueError, or an SVD fails to converge) defaults to the
            # conservative dependence-preserving "block" method. Any other error propagates.
            return "block"

    @staticmethod
    def financial_comprehensive_analysis(
        data: np.ndarray, regimes: Optional[np.ndarray] = None
    ) -> FinancialComprehensiveAnalysis:
        """
        Comprehensive financial time series analysis with all enhanced features.

        Args:
            data: Time series data (returns), at least 10 observations
            regimes: Optional regime labels for regime-dependent analysis

        Returns:
            FinancialComprehensiveAnalysis with every diagnostic and the derived risk indicators

        Raises:
            ValueError: If fewer than 10 observations are given.
        """
        if len(data) < 10:
            raise ValueError(f"Comprehensive financial analysis requires minimum 10 observations, got {len(data)}.")

        # Enhanced autocorrelation analysis
        autocorr_results = AutocorrelationDetector.detect_autocorrelation(data, financial_mode=True)

        # ARCH/GARCH effects
        arch_results = AutocorrelationDetector.detect_arch_effects(data)

        # Leverage effects
        leverage_results = AutocorrelationDetector.detect_leverage_effects(data)

        # Enhanced method recommendation
        recommended_method = AutocorrelationDetector.recommend_method(data, financial_mode=True)

        # Regime-dependent analysis if regimes provided
        regime_analysis: Optional[RegimeDependenceResult] = None
        if regimes is not None and len(np.unique(regimes)) > 1:
            regime_analysis = AutocorrelationDetector._analyze_regime_dependence(data, regimes)

        # Financial risk indicators
        financial = autocorr_results.financial
        market_pattern = financial.market_pattern if financial is not None and financial.market_pattern else "unknown"
        risk_indicators = FinancialRiskIndicators(
            volatility_clustering=arch_results.has_arch_effects,
            asymmetric_volatility=leverage_results.has_leverage_effects,
            temporal_dependence=autocorr_results.num_significant_lags > 2,
            market_pattern=market_pattern,
            bootstrap_complexity=recommended_method,
        )

        return FinancialComprehensiveAnalysis(
            autocorrelation=autocorr_results,
            arch_effects=arch_results,
            leverage_effects=leverage_results,
            recommended_bootstrap_method=recommended_method,
            regime_dependence=regime_analysis,
            risk_indicators=risk_indicators,
        )

    @staticmethod
    def _analyze_regime_dependence(data: np.ndarray, regimes: np.ndarray) -> RegimeDependenceResult:
        """
        Analyze if autocorrelation structure varies across market regimes.

        Args:
            data: Time series data
            regimes: Regime labels

        Returns:
            RegimeDependenceResult with per-regime autocorrelation and the heterogeneity measure
        """
        unique_regimes = np.unique(regimes)
        regime_autocorr: Dict[str, RegimeAutocorrelation] = {}

        for regime in unique_regimes:
            regime_mask = regimes == regime
            regime_data = data[regime_mask]

            if len(regime_data) > 10:  # Minimum data for analysis
                autocorr_result = AutocorrelationDetector.detect_autocorrelation(regime_data)
                regime_autocorr[f"regime_{regime}"] = RegimeAutocorrelation(
                    first_order_acf=autocorr_result.first_order_acf,
                    significant_lags=autocorr_result.num_significant_lags,
                    sample_size=len(regime_data),
                )

        # Test for heterogeneity across regimes
        if len(regime_autocorr) >= 2:
            acf_values = [r.first_order_acf for r in regime_autocorr.values()]
            heterogeneity_measure = np.std(acf_values)

            return RegimeDependenceResult(
                regime_autocorrelations=regime_autocorr,
                heterogeneity_measure=float(heterogeneity_measure),
                is_regime_dependent=bool(heterogeneity_measure > 0.05),
            )

        return RegimeDependenceResult(
            regime_autocorrelations=regime_autocorr, heterogeneity_measure=0.0, is_regime_dependent=False
        )

    @staticmethod
    def _flat_top_lag_window(x: float) -> float:
        """Politis-Romano flat-top lag window used by the b* procedure below."""
        ax = abs(x)
        if ax <= 0.5:
            return 1.0
        if ax <= 1.0:
            return 2.0 * (1.0 - ax)
        return 0.0

    @staticmethod
    def _estimate_dependence_horizon(data: np.ndarray, c: float = 2.0) -> float:
        """The b*_SB estimate WITHOUT the `b_max` clamp `_raw_block_length_estimate`
        (and therefore `optimal_block_length`) applies.

        Steps 1-4 of the Politis & White (2004) / Patton, Politis & White (2009)
        procedure, with NO `b_max = ceil(min(3*sqrt(n), n/3))` cap applied. This
        is the number `AutocorrelationGate` uses to judge whether a series is
        genuinely too short for a usable block plan (DG8 tier applicability):
        `b_max`-clamped values always guarantee `n // block_length >= 3` by
        construction (`block_length <= n/3`), which would silently hide an
        underlying "not enough data for this dependence horizon" condition from
        the ladder's own gating decision — this function deliberately never
        clamps, so that signal survives.
        """
        n = len(data)

        threshold = c * np.sqrt(np.log10(n) / n)
        # kn/m_max/fallback below are aligned to the `arch.bootstrap`
        # reference implementation's `_single_optimal_block` (empirically
        # cross-checked, Judgment Day P3 round 1, Judge A): kn uses
        # `int(log10(n))`, not `ceil(sqrt(log10(n)))` — both formulas
        # happen to agree at kn=5 across this module's typical n range,
        # but the reference form is adopted verbatim to remove ambiguity.
        k_n = max(5, int(np.log10(n)))
        m_max = int(np.ceil(np.sqrt(n))) + k_n
        max_lag_search = min(n - 1, m_max)
        if max_lag_search < k_n + 1:
            return n ** (1 / 3)

        rho = acf(data, nlags=max_lag_search, fft=True)

        m_hat = None
        for m in range(1, max_lag_search - k_n + 1):
            window = rho[m : m + k_n]
            if np.all(np.abs(window) < threshold):
                m_hat = m
                break

        if m_hat is not None:
            block_bandwidth = min(2 * max(m_hat, 1), m_max)
        else:
            # Reference fallback (`arch.bootstrap.optimal_block_length` /
            # `_single_optimal_block`): no consecutive insignificant run
            # found within the search range -> use the FULL search
            # bandwidth `m_max`, not the lag of peak correlation. The
            # peak-correlation fallback this replaced systematically
            # UNDERESTIMATED the true dependence horizon by 5-10x on
            # series with a slow-decaying dependence structure (confirmed
            # against the reference: AR(1) rho=0.97, n=400 gave 5.58 vs
            # the reference's 30.60; a period-25 sinusoid gave 4.88 vs
            # 52.0 clamped at b_max).
            block_bandwidth = m_max

        block_bandwidth = max(1, min(block_bandwidth, n - 1)) if n > 1 else 1

        autocov = acovf(data, fft=True, nlag=block_bandwidth)

        g_hat = 0.0
        d_hat = float(autocov[0])
        for k in range(1, block_bandwidth + 1):
            weight = AutocorrelationDetector._flat_top_lag_window(k / block_bandwidth)
            g_hat += 2.0 * weight * k * autocov[k]
            d_hat += 2.0 * weight * autocov[k]

        d_sb = 2.0 * (d_hat**2)
        if d_sb <= 0 or g_hat == 0:
            return n ** (1 / 3)

        return ((2.0 * (g_hat**2)) / d_sb) ** (1 / 3) * n ** (1 / 3)

    @staticmethod
    def _raw_block_length_estimate(data: np.ndarray, c: float = 2.0) -> float:
        """The b*_SB estimate WITH the `b_max` clamp applied — matches the
        `arch.bootstrap.optimal_block_length` / `_single_optimal_block`
        reference exactly (empirically cross-checked, Judgment Day P3 round 1,
        Judge A): `min(_estimate_dependence_horizon(data, c), b_max)`, where
        `b_max = ceil(min(3*sqrt(n), n/3))`. This is a FLOAT (the clamp is a
        `min`, not a ceil-then-clamp) — `optimal_block_length` ceils the
        result to a usable integer block length; this function is the
        numerically-verified ground truth those integers derive from.
        """
        n = len(data)
        horizon = AutocorrelationDetector._estimate_dependence_horizon(data, c)
        b_max = float(int(np.ceil(min(3 * np.sqrt(n), n / 3))))
        return min(horizon, b_max)

    @staticmethod
    def optimal_block_length(data: np.ndarray, c: float = 2.0) -> int:
        """
        Automatic block-length selection: Politis & White (2004, JBES 22(4)) as
        corrected by Patton, Politis & White (2009, "Correction to Automatic
        Block-Length Selection for the Dependent Bootstrap", JBES 27(3)).

        This is the SINGLE block-length provider for every resampling path in the
        codebase (DG9, registry item 8): both the moving-block bootstrap
        (`_block_bootstrap`) and the stationary bootstrap (`_stationary_bootstrap`)
        MUST source their block length here, never from an inline heuristic such
        as the flat `max(3, 0.1 * n)` rule this replaced.

        Verification note (task 3.8): the PRIOR implementation at this call site
        was a "simplified version" (its own docstring) of the 2004 method — a
        Bartlett-weighted sum cut off at the first negative autocovariance, with
        no significance-based bandwidth selection and no flat-top kernel. It did
        NOT implement the corrected procedure. This rewrite replaces it with the
        b*_SB estimator (`_raw_block_length_estimate`, cross-checked against the
        `arch` reference implementation), then ceils to an integer no smaller
        than 2.

        Two DISTINCT fallback branches exist, at two different levels:
        1. HERE, for `n < 10`: too few observations for ANY autocorrelation
           estimate to be reliable (matches this module's other minimum-length
           guards); returns `max(2, n // 3)` without attempting the b* procedure
           at all.
        2. Inside `_estimate_dependence_horizon` (`n >= 10`), the b* procedure
           itself falls back to `ceil(n^(1/3))` — a rule-of-thumb, not the
           search-failure fallback fixed in this round — ONLY when the
           autocovariance structure degenerates (`d_hat <= 0` or `g_hat == 0`,
           e.g. a near-constant series) or the significance-band search range is
           itself too narrow to run (`max_lag_search < k_n + 1`). This is
           unrelated to whether a consecutive-insignificant-lags run was found;
           that case now uses the FULL search bandwidth `m_max` (see
           `_estimate_dependence_horizon`'s docstring), not this rule-of-thumb.
        """
        try:
            ensure_autocorr_tokens_registered()
        except ImportError:
            # Best-effort: a missed token registration only causes an extra cache MISS (see algo_registry).
            pass

        n = len(data)
        if n < 10:
            return max(2, n // 3)

        raw = AutocorrelationDetector._raw_block_length_estimate(data, c)
        return max(2, int(np.ceil(raw)))

    @staticmethod
    def analyze_series(data: np.ndarray) -> SeriesAnalysis:
        """
        Comprehensive analysis of time series properties.

        Args:
            data: Time series data

        Returns:
            SeriesAnalysis; only length, recommendation and `reason` are set below 3 observations
        """
        if len(data) < 3:
            return SeriesAnalysis(
                series_length=len(data),
                method_recommendation="simple",
                reason="Insufficient data for autocorrelation analysis",
                mean=None,
                std=None,
                first_order_acf=None,
                num_significant_lags=None,
                ljung_box_p_value=None,
                ljung_box_statistic=None,
                optimal_block_length=None,
                adf_statistic=None,
                adf_p_value=None,
                is_stationary=None,
            )

        # Autocorrelation analysis
        acf_results = AutocorrelationDetector.detect_autocorrelation(data)

        # Ljung-Box test
        lb_results = AutocorrelationDetector.ljung_box_test(data)

        # Method recommendation
        method = AutocorrelationDetector.recommend_method(data)

        # Optimal block length (if block method recommended)
        block_length = AutocorrelationDetector.optimal_block_length(data) if method == "block" else None

        # Stationarity test (ADF)
        adf_statistic: Optional[float] = None
        adf_p_value: Optional[float] = None
        is_stationary: Optional[bool] = None
        try:
            adf_result = adfuller(data, autolag="AIC")
            adf_statistic = float(adf_result[0])
            adf_p_value = float(adf_result[1])
            is_stationary = bool(adf_result[1] < 0.05)
        except ValueError:
            # Intended fallback: statsmodels raises ValueError when ADF is undefined for the series
            # (constant input, or too few observations for the lag search). Stationarity stays None
            # ("not testable"), never a guessed True/False.
            pass

        return SeriesAnalysis(
            series_length=len(data),
            method_recommendation=method,
            reason=None,
            mean=float(np.mean(data)),
            std=float(np.std(data, ddof=1)),
            first_order_acf=acf_results.first_order_acf,
            num_significant_lags=acf_results.num_significant_lags,
            ljung_box_p_value=lb_results.p_value,
            ljung_box_statistic=lb_results.statistic,
            optimal_block_length=block_length,
            adf_statistic=adf_statistic,
            adf_p_value=adf_p_value,
            is_stationary=is_stationary,
        )


class AutocorrTier(Enum):
    """The three outcomes of the autocorrelation pre-flight ladder (DG8)."""

    PROCEED = "proceed"
    ESCALATE_BLOCK = "escalate_block"
    NOT_VALIDATABLE = "not_validatable"


@dataclass(frozen=True)
class AutocorrLadderDecision:
    """Outcome of the autocorrelation pre-flight ladder (DG8, registry item 13).

    Tier PROCEED: no significant Ljung-Box autocorrelation. The Ljung-Box result
    itself is recorded as POSITIVE evidence the resampling/permutation plan is
    legal, not discarded once the tier is decided.
    The decision comes from ONE test at the PRESPECIFIED lag `ljung_box_lag`
    (4b.6b). It used to come from the minimum p-value over the ten cumulative
    lags `acorr_ljungbox` returns, which is a maximum-selection rule: measured
    on exchangeable IID Gaussian windows it escalated 17% of them at a nominal
    5%. Ljung-Box at lag `m` is ALREADY the joint test of "no autocorrelation
    at lags 1..m", so the minimum added multiplicity to a question one
    statistic answers. Bonferroni across the ten was rejected as
    over-conservative — the cumulative statistics are strongly positively
    correlated by construction, each containing the previous one.
    Tier ESCALATE_BLOCK: significant autocorrelation AND enough data to form
    `min_usable_blocks_required` non-overlapping blocks at the Politis-White
    length; escalates to `preserve_trend` block permutation, with a warning.
    Tier NOT_VALIDATABLE: significant autocorrelation but too little data for a
    usable block plan (OR the series is below `ljung_box_test`'s own testable
    minimum, in which case `ljung_box_statistic`/`ljung_box_p_value`/
    `is_significant` are `None` — the check itself could not run, not "ran and
    found nothing significant"). A test known to be illegal is never run, no
    exception ever propagates from `evaluate()`, and no p-value is reported
    (there is deliberately no `p_value` field on this object).
    """

    tier: AutocorrTier
    ljung_box_statistic: Optional[float]
    ljung_box_p_value: Optional[float]
    ljung_box_lag: Optional[int]
    """The prespecified lag `m` the single Ljung-Box test was run at, `None`
    when the series was too short for the check to run at all. A Ljung-Box
    p-value cannot be read without it: the same number means different things
    at lag 3 and at lag 10."""
    is_significant: Optional[bool]
    significance_level: float
    series_length: int
    block_length: Optional[int]
    n_usable_blocks: Optional[int]
    min_usable_blocks_required: int
    warning: Optional[str]
    evidence: str


class AutocorrelationGate:
    """Pre-flight autocorrelation ladder gating any resampling plan (DG8, R#13).

    Before any permutation or bootstrap is run against a series, callers MUST
    consult `evaluate()` first: a test known to be illegal (significant serial
    dependence with no usable block plan) MUST NEVER be run and its p-value MUST
    NEVER be reported.
    """

    # Applicability criterion separating tier ESCALATE_BLOCK from
    # NOT_VALIDATABLE (RS6/DG8, deferred to design by the spec). Mirrors the
    # ALREADY-EXISTING hard floor `BootstrapEngine.resample` enforces for block
    # bootstrap: `len(data) < 2 * block_size` raises ValueError because fewer
    # than 2 non-overlapping blocks cannot form any resampling variability at
    # all. Reusing that exact floor here (rather than inventing a new one) keeps
    # the ladder's tier-3 boundary consistent with the one hard constraint the
    # block-resampling code already enforces elsewhere in this phase.
    MIN_USABLE_BLOCKS = 2

    # Shortest series the pre-flight check will run on at all. Below this, this
    # class's contract is that an illegal-or-untestable test NEVER propagates an
    # exception, so a shorter series yields a typed NOT_VALIDATABLE decision
    # instead (Judgment Day P3 round 1, Judge B WARNING).
    #
    # The number is UNCHANGED by 4b.6b, deliberately: the prespecified lag rule
    # `m = min(10, n // 5)` would keep `ljung_box_test`'s own `n >= m + 5`
    # requirement satisfiable well below 15 observations, but a Ljung-Box test
    # on a dozen bars has no asymptotic justification whatever its lag, and
    # widening what the ladder is willing to test is not part of a multiplicity
    # fix.
    MIN_TESTABLE_LENGTH = 15

    MAX_PRESPECIFIED_LAG = 10
    """Cap on `m`. Matches the horizon the ladder has always examined, so the
    fix changes the DECISION RULE (one joint test instead of a minimum over
    ten) without also changing which lags are under test."""

    @staticmethod
    def prespecified_lag(series_length: int) -> int:
        """The lag `m` the single Ljung-Box test runs at, fixed BEFORE the data.

        `m = min(10, n // 5)` is the standard rule of thumb: the test's
        chi-square approximation degrades once `m` grows past roughly a fifth
        of the sample, because each additional lag costs a degree of freedom
        while the autocorrelation estimate at that lag is built from fewer
        pairs. The cap keeps the examined horizon the one the ladder always
        used.

        It is a function of the series LENGTH only — never of the observed
        autocorrelations — which is what makes the resulting test a single
        prespecified test rather than a selected one.
        """
        return min(AutocorrelationGate.MAX_PRESPECIFIED_LAG, series_length // 5)

    @staticmethod
    def _too_short_decision(n: int, significance_level: float) -> AutocorrLadderDecision:
        """NOT_VALIDATABLE decision for a series below the pre-flight testable minimum."""
        return AutocorrLadderDecision(
            tier=AutocorrTier.NOT_VALIDATABLE,
            ljung_box_statistic=None,
            ljung_box_p_value=None,
            ljung_box_lag=None,
            is_significant=None,
            significance_level=significance_level,
            series_length=n,
            block_length=None,
            n_usable_blocks=None,
            min_usable_blocks_required=AutocorrelationGate.MIN_USABLE_BLOCKS,
            warning=None,
            evidence=(
                f"Series length {n} is below the pre-flight testable minimum "
                f"({AutocorrelationGate.MIN_TESTABLE_LENGTH} observations): a "
                "Ljung-Box test on this few bars has no asymptotic justification "
                "at any lag, so the check itself cannot run. NOT_VALIDATABLE, no "
                "p-value reported."
            ),
        )

    @staticmethod
    def _proceed_decision(
        lb_stat: float, lb_p: float, lag: int, n: int, significance_level: float
    ) -> AutocorrLadderDecision:
        """PROCEED decision: no significant serial correlation at the prespecified lag."""
        return AutocorrLadderDecision(
            tier=AutocorrTier.PROCEED,
            ljung_box_statistic=lb_stat,
            ljung_box_p_value=lb_p,
            ljung_box_lag=lag,
            is_significant=False,
            significance_level=significance_level,
            series_length=n,
            block_length=None,
            n_usable_blocks=None,
            min_usable_blocks_required=AutocorrelationGate.MIN_USABLE_BLOCKS,
            warning=None,
            evidence=(
                f"Ljung-Box p-value={lb_p:.4g} at the prespecified lag {lag} "
                f">= {significance_level}: no significant serial correlation over "
                "lags 1.."
                f"{lag}; recorded as POSITIVE evidence the permutation/bootstrap "
                "plan is legal."
            ),
        )

    @staticmethod
    def _significant_decision(
        data: np.ndarray, lb_stat: float, lb_p: float, lag: int, significance_level: float
    ) -> AutocorrLadderDecision:
        """Escalate to block permutation or declare NOT_VALIDATABLE for a significant Ljung-Box result."""
        n = len(data)
        # The applicability criterion uses the fully UNCLAMPED dependence-
        # horizon estimate, not `optimal_block_length`'s (or
        # `_raw_block_length_estimate`'s) `b_max`-clamped output: the clamp
        # exists so a bootstrap call site always gets a numerically usable
        # value, which would otherwise hide a genuine "not enough data for
        # this dependence horizon" condition from this gating decision.
        horizon_estimate = AutocorrelationDetector._estimate_dependence_horizon(data)
        n_usable_blocks = int(n // horizon_estimate) if horizon_estimate > 0 else 0
        # `block_length` reports the OPERATIONAL value — the one that would
        # actually be used for `preserve_trend` block permutation if this tier
        # proceeds (test scenario: same value `optimal_block_length` returns).
        block_length = AutocorrelationDetector.optimal_block_length(data)

        if n_usable_blocks >= AutocorrelationGate.MIN_USABLE_BLOCKS:
            warning = (
                f"Significant Ljung-Box autocorrelation (p-value={lb_p:.4g} at the "
                f"prespecified lag {lag} < {significance_level}): escalated to "
                f"preserve_trend block permutation with Politis-White block length "
                f"{block_length}."
            )
            return AutocorrLadderDecision(
                tier=AutocorrTier.ESCALATE_BLOCK,
                ljung_box_statistic=lb_stat,
                ljung_box_p_value=lb_p,
                ljung_box_lag=lag,
                is_significant=True,
                significance_level=significance_level,
                series_length=n,
                block_length=block_length,
                n_usable_blocks=n_usable_blocks,
                min_usable_blocks_required=AutocorrelationGate.MIN_USABLE_BLOCKS,
                warning=warning,
                evidence=warning,
            )

        return AutocorrLadderDecision(
            tier=AutocorrTier.NOT_VALIDATABLE,
            ljung_box_statistic=lb_stat,
            ljung_box_p_value=lb_p,
            ljung_box_lag=lag,
            is_significant=True,
            significance_level=significance_level,
            series_length=n,
            block_length=block_length,
            n_usable_blocks=n_usable_blocks,
            min_usable_blocks_required=AutocorrelationGate.MIN_USABLE_BLOCKS,
            warning=None,
            evidence=(
                f"Significant Ljung-Box autocorrelation (p-value={lb_p:.4g} at the "
                f"prespecified lag {lag}) but "
                f"only {n_usable_blocks} usable block(s) of length {block_length} fit "
                f"in {n} observations (< {AutocorrelationGate.MIN_USABLE_BLOCKS} "
                "required): no legal resampling plan exists. NOT_VALIDATABLE, no "
                "p-value reported."
            ),
        )

    @staticmethod
    def evaluate(series: "ReturnSeries", significance_level: float = 0.05) -> AutocorrLadderDecision:
        """Run the pre-flight ladder on `series` (RS6: MUST be IN_MARKET_BARS)."""
        from src.core.return_series import ReturnSeriesKind  # lazy: see module docstring note

        try:
            ensure_autocorr_tokens_registered()
        except ImportError:
            # Best-effort: a missed token registration only causes an extra cache MISS (see algo_registry).
            pass

        if series.kind is not ReturnSeriesKind.IN_MARKET_BARS:
            raise ValueError(f"AutocorrelationGate.evaluate requires IN_MARKET_BARS (RS6): got {series.kind}")

        data = np.asarray(series.values, dtype=np.float64)
        n = len(data)

        if n < AutocorrelationGate.MIN_TESTABLE_LENGTH:
            return AutocorrelationGate._too_short_decision(n, significance_level)

        lag = AutocorrelationGate.prespecified_lag(n)
        lb = AutocorrelationDetector.ljung_box_test(data, max_lag=lag)
        # `ljung_box_test` reports the statistic and p-value AT `max_lag` under
        # `statistic`/`p_value`; `min_p_value`/`max_statistic` are the selected-over-lags
        # pair the ladder used to decide on, and 4b.6b is exactly the removal of
        # that selection.
        lb_p = lb.p_value
        lb_stat = lb.statistic
        is_significant = lb_p < significance_level

        if not is_significant:
            return AutocorrelationGate._proceed_decision(lb_stat, lb_p, lag, n, significance_level)

        return AutocorrelationGate._significant_decision(data, lb_stat, lb_p, lag, significance_level)
