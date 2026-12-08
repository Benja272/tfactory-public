"""Typed results of the autocorrelation and financial time-series diagnostics."""

from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd


@dataclass(frozen=True)
class FinancialAutocorrMetrics:
    """Financial-mode extras computed from the autocorrelation function.

    Each field is None when the ACF is too short to compute it.
    """

    long_range_autocorr: Optional[float]
    market_pattern: Optional[str]
    short_term_persistence: Optional[float]


@dataclass(frozen=True)
class AutocorrelationResult:
    """First-order autocorrelation, significant lags and the ACF itself."""

    first_order_acf: float
    max_significant_lag: int
    num_significant_lags: int
    acf_values: List[float]
    financial: Optional[FinancialAutocorrMetrics]


@dataclass(frozen=True)
class ArchEffectsResult:
    """Engle ARCH LM test outcome; `reason` is set when the test could not be run."""

    has_arch_effects: bool
    arch_statistic: float
    arch_p_value: float
    volatility_clustering_strength: Optional[float]
    reason: Optional[str]


@dataclass(frozen=True)
class LeverageEffectsResult:
    """Asymmetric-volatility test outcome; `reason` is set when the test could not be run."""

    has_leverage_effects: bool
    leverage_ratio: float
    asymmetry_p_value: float
    pos_vol_impact: Optional[float]
    neg_vol_impact: Optional[float]
    reason: Optional[str]


@dataclass(frozen=True, eq=False)
class LjungBoxResult:
    """Ljung-Box summary.

    `statistic` and `p_value` (the values at `max_lag`) are set unless `return_df` was requested,
    in which case `dataframe` carries the full per-lag table.
    """

    min_p_value: float
    max_statistic: float
    statistic: Optional[float]
    p_value: Optional[float]
    dataframe: Optional[pd.DataFrame]


@dataclass(frozen=True)
class RegimeAutocorrelation:
    """First-order ACF summary of one regime."""

    first_order_acf: float
    significant_lags: int
    sample_size: int


@dataclass(frozen=True)
class RegimeDependenceResult:
    """Heterogeneity of the autocorrelation structure across regimes."""

    # Keyed by regime label ("regime_<label>"), a data value.
    regime_autocorrelations: Dict[str, RegimeAutocorrelation]
    heterogeneity_measure: float
    is_regime_dependent: bool


@dataclass(frozen=True)
class FinancialRiskIndicators:
    """Boolean and categorical risk flags derived from the comprehensive analysis."""

    volatility_clustering: bool
    asymmetric_volatility: bool
    temporal_dependence: bool
    market_pattern: str
    bootstrap_complexity: str


@dataclass(frozen=True)
class FinancialComprehensiveAnalysis:
    """All financial diagnostics of one return series."""

    autocorrelation: AutocorrelationResult
    arch_effects: ArchEffectsResult
    leverage_effects: LeverageEffectsResult
    recommended_bootstrap_method: str
    regime_dependence: Optional[RegimeDependenceResult]
    risk_indicators: FinancialRiskIndicators


@dataclass(frozen=True)
class SeriesAnalysis:
    """General time-series properties and the bootstrap method they imply.

    When the series is too short for the diagnostics, only `series_length`,
    `method_recommendation` ("simple") and `reason` are set.
    """

    series_length: int
    method_recommendation: str
    reason: Optional[str]
    mean: Optional[float]
    std: Optional[float]
    first_order_acf: Optional[float]
    num_significant_lags: Optional[int]
    ljung_box_p_value: Optional[float]
    ljung_box_statistic: Optional[float]
    optimal_block_length: Optional[int]
    adf_statistic: Optional[float]
    adf_p_value: Optional[float]
    is_stationary: Optional[bool]
