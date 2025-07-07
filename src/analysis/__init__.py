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

# Core regime detection
from .regime_detection import (
    RegimeDetector,
    RegimeAnalysisResult,
    RegimeConfig
)

# Feature engineering
from .features import (
    FeatureEngineer,
    FeatureConfig
)

# Transition analysis
from .persistence_analysis import (
    TransitionAnalyzer,
    TransitionAnalysisResult
)

# Version and metadata
__version__ = "8.0.0"
__phase__ = "Phase 8: HMM Regime Detection"

# Main exports
__all__ = [
    # Core classes
    "RegimeDetector",
    "RegimeAnalysisResult", 
    "RegimeConfig",
    
    # Feature engineering classes
    "FeatureEngineer",
    "FeatureConfig",
    
    # Transition analysis classes
    "TransitionAnalyzer",
    "TransitionAnalysisResult",
    
    # Module metadata
    "__version__",
    "__phase__"
] 