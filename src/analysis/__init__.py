"""
Analysis Module - HMM-Based Regime Detection

Hidden Markov Model regime detection for financial markets with statistical validation.

Core Components:
- RegimeDetector: Main HMM-based regime detection class
- FeatureEngineer: OHLCV feature engineering for HMM input
- TransitionAnalyzer: HMM transition analysis and persistence testing

Usage:
    from src.analysis import RegimeDetector, FeatureConfig

    # Basic HMM regime detection
    detector = RegimeDetector()
    result = detector.detect_regimes(data)

    # Custom feature configuration
    feature_config = FeatureConfig(volatility_window=30, momentum_window=14)
    detector = RegimeDetector(feature_config=feature_config)
    result = detector.detect_regimes(data)
"""

# Import for convenience functions
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

# Cross-timeframe analysis
from src.analysis.cross_timeframe import (
    AlignmentResult,
    CrossTimeframeAnalyzer,
    LeadLagResult,
    TransitionTimingResult,
    quick_alignment_analysis,
    quick_lead_lag_analysis,
)

# Feature engineering
from src.analysis.features import FeatureConfig, FeatureEngineer

# Walk-forward macro regime detection (macro feature matrix input)
from src.analysis.macro_regime import (
    DEFAULT_FEATURES,
    DEFAULT_START,
    EXPECTED_MATRIX_COLUMNS,
    GLOBAL_CHANGE_FEATURES,
    GLOBAL_EQUITY_FEATURES,
    GLOBAL_EQUITY_START,
    GLOBAL_FEATURES,
    GLOBAL_FEATURES_START,
    GLOBAL_START,
    MacroRegimeResult,
    MacroRegimeWalkForward,
    RefitRecord,
    RegimeStateProfile,
    WalkForwardConfig,
    WalkForwardEvent,
    global_config,
    load_macro_matrix,
    select_features,
)

# Transition analysis
from src.analysis.persistence_analysis import TransitionAnalysisResult, TransitionAnalyzer

# Core regime detection
from src.analysis.regime_detection import RegimeAnalysisResult, RegimeConfig, RegimeDetector

# Seasonality analysis
from src.analysis.seasonality_analysis import (
    SeasonalityAnalyzer,
    SeasonalityTestResult,
    SeasonalPattern,
    SeasonalQuantiles,
)

# Statistical validation
from src.analysis.statistical_validation import (
    ConfidenceIntervals,
    GatingStatistic,
    PersistenceTestResult,
    PIIClamp,
    PIISmoothing,
    PIISource,
    RegimeValidationResult,
    RegimeValidator,
    SojournNullResult,
    SojournVerdict,
    clamp_p_ii,
    select_gating_value,
)
from src.preprocessing import OHLCData


@dataclass(frozen=True)
class SignificanceAvailability:
    """Whether a seasonality significance test is available for one timeframe."""

    available: bool
    reason: str


@dataclass(frozen=True)
class SeasonalitySignificance:
    """Availability of the weekly and monthly seasonality significance tests."""

    weekly: SignificanceAvailability
    monthly: SignificanceAvailability


@dataclass(frozen=True)
class ComprehensiveRegimeAnalysis:
    """Combined output of :func:`analyze_regime_comprehensive`.

    A component that was not requested leaves its result and its error ``None``. A
    requested component whose statistical routine rejected the input (``ValueError`` or
    ``numpy.linalg.LinAlgError``) leaves its result ``None`` and records the message in the
    matching ``*_error`` field; any other exception propagates.
    """

    regime_result: RegimeAnalysisResult
    asset_symbol: str
    timeframe: str
    analysis_timestamp: pd.Timestamp
    transition_analysis: Optional[TransitionAnalysisResult] = None
    transition_analysis_error: Optional[str] = None
    seasonality_analysis: Optional[Dict[str, Dict[str, SeasonalPattern]]] = None
    seasonality_significance: Optional[SeasonalitySignificance] = None
    seasonality_analysis_error: Optional[str] = None
    statistical_validation: Optional[RegimeValidationResult] = None
    validation_error: Optional[str] = None


# Convenience functions for integrated workflows
def analyze_regime_comprehensive(
    regime_result: RegimeAnalysisResult,
    ohlc_data: OHLCData,
    include_seasonality: bool = True,
    include_validation: bool = True,
    include_transitions: bool = True,
    significance_level: float = 0.05,
) -> ComprehensiveRegimeAnalysis:
    """
    Comprehensive regime analysis combining all analysis components.

    Args:
        regime_result: Results from RegimeDetector.detect_regimes()
        ohlc_data: Original OHLC data used for regime detection
        include_seasonality: Whether to perform seasonality analysis
        include_validation: Whether to perform statistical validation
        include_transitions: Whether to perform transition analysis
        significance_level: Alpha level for statistical tests

    Returns:
        ComprehensiveRegimeAnalysis with the result or error message of each component
    """
    transition_analysis: Optional[TransitionAnalysisResult] = None
    transition_analysis_error: Optional[str] = None
    seasonality_analysis: Optional[Dict[str, Dict[str, SeasonalPattern]]] = None
    seasonality_significance: Optional[SeasonalitySignificance] = None
    seasonality_analysis_error: Optional[str] = None
    statistical_validation: Optional[RegimeValidationResult] = None
    validation_error: Optional[str] = None

    # Transition analysis (always included as it's fundamental)
    if include_transitions:
        try:
            transition_analyzer = TransitionAnalyzer(significance_level)
            transition_analysis = transition_analyzer.analyze_transitions(
                regime_result.fitted_model,
                regime_result.hidden_states,
                regime_result.state_labels,
                regime_result.asset_symbol,
                regime_result.timeframe,
            )
        except (ValueError, np.linalg.LinAlgError) as e:
            # Intended fallback (documented by the integration tests): short or degenerate
            # series are reported through the error field instead of aborting the other components.
            transition_analysis_error = str(e)

    # Seasonality analysis
    if include_seasonality:
        try:
            seasonality_analyzer = SeasonalityAnalyzer(significance_level=significance_level)
            seasonality_analysis = seasonality_analyzer.analyze_regime_seasonality(
                regime_result, ohlc_data, ["weekly", "monthly"]
            )

            # Note: Seasonality significance testing methods were removed due to statistical issues
            # Basic pattern analysis is still available through seasonality_analysis
            unavailable = SignificanceAvailability(
                available=False, reason="Significance testing removed due to independence violations"
            )
            seasonality_significance = SeasonalitySignificance(weekly=unavailable, monthly=unavailable)
        except (ValueError, np.linalg.LinAlgError) as e:
            # Same intended per-component fallback as the transition analysis above.
            seasonality_analysis_error = str(e)

    # Statistical validation
    if include_validation:
        try:
            validator = RegimeValidator(alpha=significance_level)
            statistical_validation = validator.validate_regime_result(regime_result, ohlc_data)
        except (ValueError, np.linalg.LinAlgError) as e:
            # Same intended per-component fallback as the transition analysis above.
            validation_error = str(e)

    return ComprehensiveRegimeAnalysis(
        regime_result=regime_result,
        asset_symbol=regime_result.asset_symbol,
        timeframe=regime_result.timeframe,
        analysis_timestamp=pd.Timestamp.now(),
        transition_analysis=transition_analysis,
        transition_analysis_error=transition_analysis_error,
        seasonality_analysis=seasonality_analysis,
        seasonality_significance=seasonality_significance,
        seasonality_analysis_error=seasonality_analysis_error,
        statistical_validation=statistical_validation,
        validation_error=validation_error,
    )


def quick_regime_analysis(regime_result: RegimeAnalysisResult, ohlc_data: OHLCData) -> str:
    """
    Quick text summary of regime analysis for immediate insights.

    Args:
        regime_result: Results from RegimeDetector.detect_regimes()
        ohlc_data: Original OHLC data used for regime detection

    Returns:
        Human-readable summary string
    """
    analysis = analyze_regime_comprehensive(regime_result, ohlc_data, include_seasonality=True, include_validation=True)

    summary_lines = [
        f"🔍 Regime Analysis Summary - {analysis.asset_symbol}",
        "=" * 50,
        f"Current State: {regime_result.current_state_label} (State {regime_result.current_state})",
        f"Total States Detected: {regime_result.selected_n_states}",
        f"Analysis Period: {regime_result.analysis_period[0]} to {regime_result.analysis_period[1]}",
        "",
    ]

    # Add transition analysis
    trans = analysis.transition_analysis
    if trans is not None:
        summary_lines.extend(
            [
                "📊 Transition Analysis:",
                f"   Current Duration: {trans.current_duration} periods",
                f"   Expected Duration: {trans.expected_duration:.1f} periods",
                f"   Persistence Percentile: {trans.persistence_percentile:.1f}%",
                f"   Unusual Persistence: {'Yes' if trans.persistence_is_unusual else 'No'} (p={trans.persistence_p_value:.3f})",
                "",
            ]
        )

    # Add seasonality insights. Significance testing is permanently unavailable
    # (see analyze_regime_comprehensive), so only the disabled notice can be reported.
    if analysis.seasonality_significance is not None:
        summary_lines.extend(
            [
                "📅 Seasonality Analysis:",
                "   Significance testing disabled (statistical independence issues)",
                "   Basic pattern analysis available in seasonality_analysis section",
                "",
            ]
        )

    # Add seasonality pattern summary if available
    if analysis.seasonality_analysis:
        summary_lines.extend(
            [
                "📊 Seasonal Patterns Detected:",
                f"   Available patterns: {list(analysis.seasonality_analysis.keys())}",
                "",
            ]
        )

    # Add validation results
    validation = analysis.statistical_validation
    if validation is not None:
        summary_lines.extend(
            [
                "🎯 Statistical Validation:",
                f"   Risk Level: {validation.risk_level}",
                f"   Significant Indicators: {len(validation.significant_indicators)}",
                "",
            ]
        )

        if validation.risk_factors:
            summary_lines.extend(["⚠️ Risk Factors:", *[f"   • {factor}" for factor in validation.risk_factors[:3]], ""])

    # Add recommendations
    summary_lines.extend(
        [
            "💡 Key Insights:",
            "   • Use transition analysis for regime change timing",
            "   • Consider seasonality in strategy parameter selection",
            "   • Monitor risk factors for position sizing adjustments",
        ]
    )

    return "\n".join(summary_lines)


# Version and metadata
__version__ = "8.0.0"
__phase__ = "Phase 8: HMM Regime Detection"

# Main exports
__all__ = [
    # Core classes
    "RegimeDetector",
    "RegimeAnalysisResult",
    "RegimeConfig",
    # Walk-forward macro regime detection
    "MacroRegimeWalkForward",
    "MacroRegimeResult",
    "WalkForwardConfig",
    "WalkForwardEvent",
    "RefitRecord",
    "RegimeStateProfile",
    "load_macro_matrix",
    "select_features",
    "global_config",
    "DEFAULT_FEATURES",
    "DEFAULT_START",
    "EXPECTED_MATRIX_COLUMNS",
    "GLOBAL_CHANGE_FEATURES",
    "GLOBAL_EQUITY_FEATURES",
    "GLOBAL_EQUITY_START",
    "GLOBAL_FEATURES",
    "GLOBAL_FEATURES_START",
    "GLOBAL_START",
    # Feature engineering classes
    "FeatureEngineer",
    "FeatureConfig",
    # Transition analysis classes
    "TransitionAnalyzer",
    "TransitionAnalysisResult",
    # Cross-timeframe analysis classes
    "CrossTimeframeAnalyzer",
    "AlignmentResult",
    "LeadLagResult",
    "TransitionTimingResult",
    "quick_alignment_analysis",
    "quick_lead_lag_analysis",
    # Seasonality analysis classes
    "SeasonalityAnalyzer",
    "SeasonalPattern",
    "SeasonalityTestResult",
    "SeasonalQuantiles",
    # Statistical validation classes
    "RegimeValidator",
    "PersistenceTestResult",
    "RegimeValidationResult",
    "ConfidenceIntervals",
    # Closed-form geometric sojourn null (DG13) — typed result surface
    "SojournNullResult",
    "SojournVerdict",
    "GatingStatistic",
    "PIISource",
    "PIISmoothing",
    "PIIClamp",
    "clamp_p_ii",
    "select_gating_value",
    # Convenience functions
    "analyze_regime_comprehensive",
    "ComprehensiveRegimeAnalysis",
    "SeasonalitySignificance",
    "SignificanceAvailability",
    "quick_regime_analysis",
    # Module metadata
    "__version__",
    "__phase__",
]
