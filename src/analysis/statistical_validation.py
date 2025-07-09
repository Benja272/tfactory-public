"""
Statistical Validation Module - Phase 7.2

Statistical validation for regime persistence analysis using Phase 6 simulation framework.
Leverages existing BootstrapEngine, AutocorrelationDetector, and MultipleTestingController.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass

# Import OHLCData from preprocessing
from src.core.preprocessing import OHLCData
# Use Phase 6 simulation module components instead of reimplementing
from src.simulation import (
    BootstrapEngine, 
    MultipleTestingController,
    AutocorrelationDetector
)
from src.simulation.statistical_tests import StatisticalTests

# Import RegimeAnalysisResult for direct integration
from .regime_detection import RegimeAnalysisResult


@dataclass
class PersistenceTestResult:
    """Results from persistence significance testing"""
    current_duration: int
    historical_durations: List[int]
    p_value: float
    is_significant: bool
    confidence_interval: Tuple[float, float]
    effect_size: float
    statistical_power: float
    method_used: str
    bootstrap_distribution: np.ndarray
    percentile_rank: float


@dataclass
class ConfidenceIntervals:
    """Confidence intervals for normal regime durations"""
    indicator: str
    regime_state: str
    confidence_level: float
    lower_bound: float
    upper_bound: float
    median_duration: float
    historical_count: int


@dataclass
class RegimeValidationResult:
    """Complete regime validation results"""
    asset_symbol: str
    analysis_timestamp: pd.Timestamp
    
    # Per-indicator validation results
    persistence_tests: Dict[str, Dict[str, PersistenceTestResult]]  # indicator -> state -> result
    confidence_intervals: Dict[str, Dict[str, ConfidenceIntervals]]  # indicator -> state -> CI
    
    # Overall risk assessment
    risk_level: str  # 'LOW', 'MEDIUM', 'HIGH'
    significant_indicators: List[str]
    risk_factors: List[str]


class RegimeValidator:
    """
    Statistical validation for regime persistence using Phase 6 simulation framework.
    
    Leverages existing BootstrapEngine for resampling, AutocorrelationDetector for method selection,
    and MultipleTestingController for multiple testing correction.
    """
    
    def __init__(
        self,
        bootstrap_engine: Optional[BootstrapEngine] = None,
        n_bootstrap: int = 5000,
        alpha: float = 0.05,
        confidence_levels: Optional[List[float]] = None
    ):
        """
        Initialize regime validator using Phase 6 simulation components.
        
        Args:
            bootstrap_engine: Phase 6 bootstrap engine (creates default if None)
            n_bootstrap: Number of bootstrap samples
            alpha: Significance level for tests
            confidence_levels: Confidence levels for intervals
        """
        # Use existing Phase 6 components
        self.bootstrap_engine = bootstrap_engine or BootstrapEngine(
            use_gpu=True,
            autocorr_threshold=0.1
        )
        self.autocorr_detector = AutocorrelationDetector()
        self.statistical_tests = StatisticalTests()
        
        self.n_bootstrap = n_bootstrap
        self.alpha = alpha
        self.confidence_levels = confidence_levels or [0.90, 0.95, 0.99]
        
        # Initialize multiple testing controller for cross-indicator validation
        self.multiple_testing = MultipleTestingController(alpha=alpha, method='auto')
    
    def _detect_autocorrelation(self, data: np.ndarray, max_lag: int = 5) -> Tuple[bool, float]:
        """
        Detect autocorrelation in data series.
        
        Args:
            data: Time series data
            max_lag: Maximum lag to test
            
        Returns:
            Tuple of (has_autocorr, max_autocorr_value)
        """
        if len(data) < max_lag + 3:
            return False, 0.0
            
        # Calculate autocorrelation at different lags
        autocorrs = []
        for lag in range(1, min(max_lag + 1, len(data) // 3)):
            if lag >= len(data):
                break
            corr = np.corrcoef(data[:-lag], data[lag:])[0, 1]
            if not np.isnan(corr):
                autocorrs.append(abs(corr))
        
        if not autocorrs:
            return False, 0.0
            
        max_autocorr = max(autocorrs)
        # Consider significant if any autocorr > 0.2 (rule of thumb)
        has_autocorr = max_autocorr > 0.2
        
        return has_autocorr, max_autocorr
    
    def test_current_persistence(
        self,
        current_duration: int,
        historical_durations: List[int],
        regime_type: str = "regime"
    ) -> PersistenceTestResult:
        """
        Test if current regime persistence is statistically unusual.
        
        Args:
            current_duration: Current regime duration in bars
            historical_durations: Historical regime durations for comparison
            regime_type: Type of regime for context
            
        Returns:
            PersistenceTestResult with statistical test results
        """
        if len(historical_durations) < 10:
            raise ValueError(f"Need at least 10 historical durations for testing, got {len(historical_durations)}")
        
        historical_array = np.array(historical_durations, dtype=float)
        
        # Detect autocorrelation in historical durations
        has_autocorr, max_autocorr = self._detect_autocorrelation(historical_array)
        
        # Test if current duration comes from same distribution as historical
        # H0: Current duration is from same distribution as historical
        # H1: Current duration is unusually long (one-tailed test)
        
        # Use bootstrap to test if current duration is unusually high
        test_statistic = (current_duration - np.mean(historical_array)) / np.std(historical_array)
        
        # Choose bootstrap method based on autocorrelation
        if has_autocorr:
            # Use block bootstrap to preserve temporal structure
            # Block size = roughly sqrt(n) or based on autocorr structure
            block_size = max(3, int(np.sqrt(len(historical_array))))
            bootstrap_method = 'block'
            method_used = f'block_bootstrap(autocorr={max_autocorr:.3f},block_size={block_size})'
        else:
            # Use standard i.i.d. bootstrap
            bootstrap_method = 'auto'
            method_used = f'iid_bootstrap(autocorr={max_autocorr:.3f})'
        
        # Bootstrap test: sample from historical distribution and compare
        bootstrap_samples = self.bootstrap_engine.resample(
            historical_array, 
            self.n_bootstrap, 
            method=bootstrap_method
        )
        
        # Calculate maximum duration in each bootstrap sample
        bootstrap_max_durations = np.max(bootstrap_samples, axis=1)
        
        # P-value: fraction of bootstrap maxes >= current duration
        p_value = np.mean(bootstrap_max_durations >= current_duration)
        
        # Confidence interval for maximum expected duration
        ci_lower, ci_upper = np.percentile(bootstrap_max_durations, 
                                          [100 * self.alpha/2, 100 * (1 - self.alpha/2)])
        
        # Effect size: how many standard deviations above mean
        effect_size = (current_duration - np.mean(historical_array)) / np.std(historical_array)
        
        # Statistical power estimation
        power_result = self._estimate_persistence_power(historical_array, current_duration)
        
        # Percentile rank of current duration - calculate manually
        percentile_rank = (np.sum(np.array(historical_durations) <= current_duration) / len(historical_durations)) * 100
        
        return PersistenceTestResult(
            current_duration=current_duration,
            historical_durations=historical_durations,
            p_value=p_value,
            is_significant=(p_value < self.alpha),
            confidence_interval=(ci_lower, ci_upper),
            effect_size=float(effect_size),
            statistical_power=float(power_result['power']),
            method_used=str(method_used),
            bootstrap_distribution=bootstrap_max_durations,
            percentile_rank=percentile_rank
        )
    
    def bootstrap_normal_ranges(
        self,
        regime_history: Dict[str, List[int]],
        confidence_levels: Optional[List[float]] = None
    ) -> Dict[str, ConfidenceIntervals]:
        """
        Bootstrap confidence intervals for normal regime durations.
        
        Args:
            regime_history: Dict mapping regime states to duration lists
            confidence_levels: Confidence levels to calculate
            
        Returns:
            Dict mapping regime states to confidence intervals
        """
        if confidence_levels is None:
            confidence_levels = self.confidence_levels
        
        confidence_intervals = {}
        
        for regime_state, durations in regime_history.items():
            if len(durations) < 5:
                continue  # Skip if insufficient data
            
            durations_array = np.array(durations, dtype=float)
            
            # Bootstrap sampling for confidence intervals
            bootstrap_samples = self.bootstrap_engine.resample(
                durations_array,
                self.n_bootstrap,
                method='auto'
            )
            
            # Calculate median for each bootstrap sample
            bootstrap_medians = np.median(bootstrap_samples, axis=1)
            
            # Use highest confidence level for intervals
            highest_confidence = max(confidence_levels)
            alpha_ci = 1 - highest_confidence
            
            ci_lower, ci_upper = np.percentile(
                bootstrap_medians,
                [100 * alpha_ci/2, 100 * (1 - alpha_ci/2)]
            )
            
            confidence_intervals[regime_state] = ConfidenceIntervals(
                indicator="regime",  # Will be set by caller
                regime_state=regime_state,
                confidence_level=highest_confidence,
                lower_bound=ci_lower,
                upper_bound=ci_upper,
                median_duration=float(np.median(durations_array)),
                historical_count=len(durations)
            )
        
        return confidence_intervals
    
    def validate_multiple_indicators(
        self,
        current_regimes: Dict[str, Dict[str, int]],  # indicator -> state -> duration
        historical_regimes: Dict[str, Dict[str, List[int]]]  # indicator -> state -> durations
    ) -> RegimeValidationResult:
        """
        Validate regime persistence across multiple indicators with multiple testing correction.
        
        Args:
            current_regimes: Current regime durations per indicator and state
            historical_regimes: Historical regime durations per indicator and state
            
        Returns:
            RegimeValidationResult with comprehensive validation
        """
        persistence_tests = {}
        confidence_intervals = {}
        p_values = []
        test_descriptions = []
        
        # Test each indicator/state combination
        for indicator, states in current_regimes.items():
            if indicator not in historical_regimes:
                continue
                
            persistence_tests[indicator] = {}
            confidence_intervals[indicator] = {}
            
            for state, current_duration in states.items():
                if state not in historical_regimes[indicator]:
                    continue
                
                historical_durations = historical_regimes[indicator][state]
                
                if len(historical_durations) < 10:
                    continue  # Skip if insufficient historical data
                
                # Test current persistence
                test_result = self.test_current_persistence(
                    current_duration,
                    historical_durations,
                    f"{indicator}_{state}"
                )
                
                persistence_tests[indicator][state] = test_result
                p_values.append(test_result.p_value)
                test_descriptions.append(f"{indicator}_{state}")
                
                # Bootstrap confidence intervals
                ci_result = self.bootstrap_normal_ranges({state: historical_durations})
                if state in ci_result:
                    ci = ci_result[state]
                    ci.indicator = indicator  # Set correct indicator
                    confidence_intervals[indicator][state] = ci
        
        # Apply multiple testing correction if we have multiple tests
        if len(p_values) > 1:
            # Collect test statistics and bootstrap distributions for Romano-Wolf
            test_statistics = []
            bootstrap_distributions = []
            
            for indicator, states in persistence_tests.items():
                for state, test_result in states.items():
                    # Test statistic: standardized difference from historical mean
                    historical_array = np.array(test_result.historical_durations)
                    test_stat = (test_result.current_duration - np.mean(historical_array)) / np.std(historical_array)
                    test_statistics.append(test_stat)
                    
                    # Bootstrap distribution: we already have this!
                    bootstrap_distributions.append(test_result.bootstrap_distribution)
            
            # Convert to proper format for Romano-Wolf
            test_statistics = np.array(test_statistics)
            bootstrap_distributions = np.array(bootstrap_distributions).T  # Shape: (n_bootstrap, n_tests)
            
            # Use Romano-Wolf with proper data
            mt_result = self.multiple_testing.control_error_rate(
                test_statistics=test_statistics,
                bootstrap_null_distributions=bootstrap_distributions,
                hypothesis_descriptions=test_descriptions,
                alternative='greater'  # Testing for unusually long durations
            )
            
            significant_indicators = [
                desc.split('_')[0] for desc, rejected in 
                zip(test_descriptions, mt_result.rejected_hypotheses) if rejected
            ]
        else:
            significant_indicators = [
                desc.split('_')[0] for desc, p_val in 
                zip(test_descriptions, p_values) if p_val < self.alpha
            ]
        
        # Assess overall risk level
        risk_level, risk_factors = self._assess_risk_level(persistence_tests, significant_indicators)
        
        return RegimeValidationResult(
            asset_symbol="UNKNOWN",  # Will be set by caller
            analysis_timestamp=pd.Timestamp.now(),
            persistence_tests=persistence_tests,
            confidence_intervals=confidence_intervals,
            risk_level=risk_level,
            significant_indicators=list(set(significant_indicators)),
            risk_factors=risk_factors
        )
    
    def _estimate_persistence_power(
        self, 
        historical_durations: np.ndarray, 
        current_duration: int
    ) -> Dict[str, Union[float, str]]:
        """Estimate statistical power for persistence test"""
        
        # Simple power estimation based on effect size
        effect_size = (current_duration - np.mean(historical_durations)) / np.std(historical_durations)
        
        # Power estimation using normal approximation
        # This is simplified - could use more sophisticated methods
        if abs(effect_size) < 0.2:
            power = 0.2  # Low power for small effects
        elif abs(effect_size) < 0.5:
            power = 0.5  # Medium power for medium effects  
        elif abs(effect_size) < 0.8:
            power = 0.8  # High power for large effects
        else:
            power = 0.95  # Very high power for very large effects
            
        return {
            'power': power,
            'method_used': 'bootstrap_persistence_test',
            'effect_size': float(effect_size)
        }
    
    def _assess_risk_level(
        self,
        persistence_tests: Dict[str, Dict[str, PersistenceTestResult]],
        significant_indicators: List[str]
    ) -> Tuple[str, List[str]]:
        """Assess overall risk level based on test results"""
        
        risk_factors = []
        
        # Count significant tests
        total_significant = len(significant_indicators)
        total_tests = sum(len(states) for states in persistence_tests.values())
        
        if total_tests == 0:
            return 'LOW', ['Insufficient data for assessment']
        
        # Check for high percentile ranks (unusual persistence)
        high_percentile_count = 0
        for indicator_tests in persistence_tests.values():
            for test_result in indicator_tests.values():
                if test_result.percentile_rank > 95:
                    high_percentile_count += 1
                    risk_factors.append(f"Very high persistence percentile: {test_result.percentile_rank:.1f}%")
                elif test_result.percentile_rank > 90:
                    risk_factors.append(f"High persistence percentile: {test_result.percentile_rank:.1f}%")
        
        # Determine risk level
        significance_ratio = total_significant / total_tests if total_tests > 0 else 0
        
        if significance_ratio >= 0.5 or high_percentile_count >= 2:
            risk_level = 'HIGH'
            risk_factors.append('Multiple indicators showing unusual persistence')
        elif significance_ratio >= 0.25 or high_percentile_count >= 1:
            risk_level = 'MEDIUM'
            risk_factors.append('Some indicators showing unusual persistence')
        else:
            risk_level = 'LOW'
        
        if total_significant > 0:
            risk_factors.append(f'{total_significant}/{total_tests} indicators statistically significant')
        
        return risk_level, risk_factors
    
    def validate_regime_result(
        self,
        regime_result: RegimeAnalysisResult,
        ohlc_data: OHLCData
    ) -> RegimeValidationResult:
        """
        Validate regime persistence directly from RegimeAnalysisResult.
        
        Args:
            regime_result: Results from RegimeDetector.detect_regimes()
            ohlc_data: Original OHLC data used for regime detection
            
        Returns:
            RegimeValidationResult with comprehensive validation
        """
        # Convert RegimeAnalysisResult to format expected by validation
        current_regimes, historical_regimes = self._convert_regime_result_for_validation(
            regime_result, ohlc_data
        )
        
        # Run validation
        validation_result = self.validate_multiple_indicators(current_regimes, historical_regimes)
        
        # Set proper metadata
        validation_result.asset_symbol = regime_result.asset_symbol
        
        return validation_result
    
    def test_current_regime_persistence(
        self,
        regime_result: RegimeAnalysisResult,
        ohlc_data: OHLCData,
        test_state: Optional[int] = None
    ) -> PersistenceTestResult:
        """
        Test current regime persistence directly from RegimeAnalysisResult.
        
        Args:
            regime_result: Results from RegimeDetector.detect_regimes()
            ohlc_data: Original OHLC data used for regime detection
            test_state: Specific state to test (default: current state)
            
        Returns:
            PersistenceTestResult for the specified or current state
        """
        if test_state is None:
            test_state = regime_result.current_state
        
        # Extract current and historical durations for the state
        current_duration, historical_durations = self._extract_state_durations(
            regime_result, test_state
        )
        
        if len(historical_durations) < 10:
            raise ValueError(f"Insufficient historical data for state {test_state}: "
                           f"need at least 10 durations, got {len(historical_durations)}")
        
        # Run persistence test
        state_label = regime_result.state_labels.get(test_state, f"state_{test_state}")
        return self.test_current_persistence(
            current_duration, 
            historical_durations, 
            f"regime_{state_label}"
        )
    
    def _convert_regime_result_for_validation(
        self,
        regime_result: RegimeAnalysisResult,
        ohlc_data: OHLCData
    ) -> Tuple[Dict[str, Dict[str, int]], Dict[str, Dict[str, List[int]]]]:
        """
        Convert RegimeAnalysisResult to format expected by validation methods.
        
        Args:
            regime_result: HMM regime analysis results
            ohlc_data: Original OHLC data
            
        Returns:
            Tuple of (current_regimes, historical_regimes) in expected format
        """
        # Extract all regime episodes
        regime_episodes = self._extract_regime_episodes(regime_result.hidden_states)
        
        # Current regimes (last episode for each state)
        current_regimes = {"regime": {}}
        
        # Historical regimes (all previous episodes for each state)
        historical_regimes = {"regime": {}}
        
        # Group episodes by state
        for state in regime_result.state_labels.keys():
            state_label = regime_result.state_labels[state]
            state_episodes = [ep for ep in regime_episodes if ep['state'] == state]
            
            if state_episodes:
                # Current duration is the last episode if it's ongoing
                last_episode = state_episodes[-1]
                if last_episode['end_idx'] == len(regime_result.hidden_states) - 1:
                    # Last episode is still ongoing
                    current_regimes["regime"][state_label] = last_episode['duration']
                    # Historical episodes exclude the current one
                    historical_durations = [ep['duration'] for ep in state_episodes[:-1]]
                else:
                    # No current episode for this state
                    historical_durations = [ep['duration'] for ep in state_episodes]
                
                if historical_durations:
                    historical_regimes["regime"][state_label] = historical_durations
        
        return current_regimes, historical_regimes
    
    def _extract_state_durations(
        self,
        regime_result: RegimeAnalysisResult,
        target_state: int
    ) -> Tuple[int, List[int]]:
        """
        Extract current and historical durations for a specific state.
        
        Args:
            regime_result: HMM regime analysis results
            target_state: State to extract durations for
            
        Returns:
            Tuple of (current_duration, historical_durations)
        """
        regime_episodes = self._extract_regime_episodes(regime_result.hidden_states)
        
        # Find episodes for target state
        state_episodes = [ep for ep in regime_episodes if ep['state'] == target_state]
        
        if not state_episodes:
            raise ValueError(f"No episodes found for state {target_state}")
        
        # Check if last episode is current (still ongoing)
        last_episode = state_episodes[-1]
        if last_episode['end_idx'] == len(regime_result.hidden_states) - 1:
            # Last episode is current
            current_duration = last_episode['duration']
            historical_durations = [ep['duration'] for ep in state_episodes[:-1]]
        else:
            # No current episode, use last as current
            current_duration = last_episode['duration']
            historical_durations = [ep['duration'] for ep in state_episodes[:-1]]
        
        return current_duration, historical_durations
    
    def _extract_regime_episodes(self, hidden_states: np.ndarray) -> List[Dict[str, int]]:
        """
        Extract all regime episodes from hidden state sequence.
        
        Args:
            hidden_states: Array of hidden states
            
        Returns:
            List of episode dictionaries with state, start_idx, end_idx, duration
        """
        episodes = []
        
        if len(hidden_states) == 0:
            return episodes
        
        current_state = int(hidden_states[0])
        start_idx = 0
        
        for i in range(1, len(hidden_states)):
            if int(hidden_states[i]) != current_state:
                # End of current episode
                episodes.append({
                    'state': current_state,
                    'start_idx': start_idx,
                    'end_idx': i - 1,
                    'duration': i - start_idx
                })
                
                # Start new episode
                current_state = int(hidden_states[i])
                start_idx = i
        
        # Add final episode
        episodes.append({
            'state': current_state,
            'start_idx': start_idx,
            'end_idx': len(hidden_states) - 1,
            'duration': len(hidden_states) - start_idx
        })
        
        return episodes 