"""
Persistence Analysis Module - HMM Adaptation

Transition probability analysis and regime persistence for HMM-based regime detection.
Enhanced version with empirical bootstrap testing using existing bootstrap engine.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from scipy import stats
from hmmlearn import hmm

from src.simulation.statistical_tests import StatisticalTests
from src.simulation import MultipleTestingController
from src.simulation.bootstrap_engine import BootstrapEngine


@dataclass
class TransitionAnalysisResult:
    """Results from HMM transition analysis"""
    asset_symbol: str
    timeframe: str
    analysis_period: Tuple[str, str]
    
    # Transition matrix analysis
    transition_matrix: np.ndarray
    stationary_distribution: np.ndarray
    expected_sojourn_times: Dict[int, float]
    
    # Current regime persistence
    current_state: int
    current_state_label: str
    current_duration: int
    expected_duration: float
    persistence_percentile: float
    
    # Enhanced statistical tests (empirical bootstrap)
    persistence_is_unusual: bool
    persistence_p_value: float
    empirical_duration_distribution: np.ndarray
    historical_durations_count: int
    bootstrap_method_used: str


class TransitionAnalyzer:
    """
    Enhanced transition analyzer for HMM regime persistence with empirical bootstrap testing.
    
    Analyzes HMM transition matrices and tests if current regime persistence
    is statistically unusual using empirical bootstrap methods that account
    for temporal dependence in financial time series via the bootstrap engine.
    """
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize transition analyzer.
        
        Args:
            significance_level: Alpha level for statistical tests
        """
        self.significance_level = significance_level
        self.statistical_tests = StatisticalTests()
        self.bootstrap_engine = BootstrapEngine(use_gpu=False)  # Use CPU for duration analysis
    
    def analyze_transitions(
        self,
        fitted_model: hmm.GaussianHMM,
        hidden_states: np.ndarray,
        state_labels: Dict[int, str],
        asset_symbol: str = "UNKNOWN",
        timeframe: str = "daily"
    ) -> TransitionAnalysisResult:
        """
        Analyze HMM transitions and test regime persistence using empirical methods.
        
        Args:
            fitted_model: Fitted HMM model
            hidden_states: Predicted state sequence
            state_labels: State label mapping
            asset_symbol: Asset symbol for context
            timeframe: Timeframe for context
            
        Returns:
            TransitionAnalysisResult with empirical bootstrap analysis
        """
        # Get transition matrix
        transition_matrix = fitted_model.transmat_
        
        # Calculate stationary distribution
        stationary_distribution = self._calculate_stationary_distribution(transition_matrix)
        
        # Calculate expected sojourn times
        expected_sojourn_times = self._calculate_expected_sojourn_times(transition_matrix)
        
        # Analyze current regime persistence
        current_state = int(hidden_states[-1])
        current_state_label = state_labels[current_state]
        current_duration = self._calculate_current_duration(hidden_states, current_state)
        expected_duration = expected_sojourn_times[current_state]
        
        # Enhanced empirical persistence testing using bootstrap engine
        (persistence_percentile, persistence_p_value, persistence_is_unusual, 
         empirical_distribution, historical_count, method_used) = self._test_persistence_empirical(
            hidden_states, current_state, current_duration
        )
        
        # Create analysis period
        analysis_period = ("unknown", "unknown")  # Would need dates from original data
        
        return TransitionAnalysisResult(
            asset_symbol=asset_symbol,
            timeframe=timeframe,
            analysis_period=analysis_period,
            transition_matrix=transition_matrix,
            stationary_distribution=stationary_distribution,
            expected_sojourn_times=expected_sojourn_times,
            current_state=current_state,
            current_state_label=current_state_label,
            current_duration=current_duration,
            expected_duration=expected_duration,
            persistence_percentile=persistence_percentile,
            persistence_is_unusual=persistence_is_unusual,
            persistence_p_value=persistence_p_value,
            empirical_duration_distribution=empirical_distribution,
            historical_durations_count=historical_count,
            bootstrap_method_used=method_used
        )
    
    def _calculate_stationary_distribution(self, transition_matrix: np.ndarray) -> np.ndarray:
        """Calculate stationary distribution of transition matrix"""
        try:
            # Solve (P^T - I) * pi = 0 with constraint sum(pi) = 1
            n_states = transition_matrix.shape[0]
            A = transition_matrix.T - np.eye(n_states)
            A = np.vstack([A, np.ones(n_states)])
            b = np.zeros(n_states + 1)
            b[-1] = 1
            
            # Use least squares to solve the overdetermined system
            stationary, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
            
            # Ensure probabilities are non-negative and sum to 1
            stationary = np.abs(stationary)
            stationary = stationary / stationary.sum()
            
            return stationary
            
        except Exception:
            # Fallback to uniform distribution if calculation fails
            n_states = transition_matrix.shape[0]
            return np.full(n_states, 1.0 / n_states)
    
    def _calculate_expected_sojourn_times(self, transition_matrix: np.ndarray) -> Dict[int, float]:
        """Calculate expected sojourn time for each state"""
        expected_times = {}
        
        for state in range(transition_matrix.shape[0]):
            # Expected sojourn time = 1 / (1 - self_transition_probability)
            self_prob = transition_matrix[state, state]
            
            if self_prob < 1.0:
                expected_time = 1.0 / (1.0 - self_prob)
            else:
                expected_time = np.inf  # Absorbing state
            
            expected_times[state] = float(expected_time)
        
        return expected_times
    
    def _calculate_current_duration(self, hidden_states: np.ndarray, current_state: int) -> int:
        """Calculate how long we've been in the current state"""
        if len(hidden_states) == 0:
            return 0
        
        duration = 1
        for i in range(len(hidden_states) - 2, -1, -1):
            if hidden_states[i] == current_state:
                duration += 1
            else:
                break
        
        return duration
    
    def _extract_historical_durations(self, hidden_states: np.ndarray, target_state: int) -> List[int]:
        """
        Extract all historical durations for a specific state from the sequence.
        
        Args:
            hidden_states: Complete state sequence
            target_state: State to analyze durations for
            
        Returns:
            List of historical durations for the target state
        """
        durations = []
        current_duration = 0
        current_state = None
        
        for state in hidden_states:
            if state == target_state:
                if current_state == target_state:
                    current_duration += 1
                else:
                    current_duration = 1
                    current_state = target_state
            else:
                if current_state == target_state and current_duration > 0:
                    durations.append(current_duration)
                current_state = state
                current_duration = 0
        
        # Don't include the final ongoing duration if we're still in the target state
        # This avoids look-ahead bias in the testing
        
        return durations
    
    def _test_persistence_empirical(
        self, 
        hidden_states: np.ndarray,
        current_state: int, 
        current_duration: int
    ) -> Tuple[float, float, bool, np.ndarray, int, str]:
        """
        Test if current persistence is statistically unusual using empirical bootstrap
        via the existing bootstrap engine.
        
        This method addresses the temporal dependence violations by:
        1. Using historical durations instead of theoretical geometric distribution
        2. Applying bootstrap engine's auto-method selection (simple vs block)
        3. Creating empirical null distribution from actual data
        
        Args:
            hidden_states: Complete state sequence for extracting historical patterns
            current_state: Current state being analyzed
            current_duration: Observed duration in current state
            
        Returns:
            Tuple of (percentile, p_value, is_unusual, empirical_distribution, 
                     historical_count, method_used)
        """
        # Extract historical durations for this state
        historical_durations = self._extract_historical_durations(hidden_states, current_state)
        
        if len(historical_durations) < 3:
            # Insufficient historical data - use conservative approach
            return 0.5, 1.0, False, np.array([current_duration]), len(historical_durations), "insufficient_data"
        
        # Convert to numpy array for bootstrap engine
        durations_array = np.array(historical_durations, dtype=float)
        
        # Determine bootstrap sample size based on available data
        if len(historical_durations) >= 10:
            n_bootstrap = min(2000, len(historical_durations) * 100)
        else:
            n_bootstrap = 1000
        
        # Use bootstrap engine with auto-method selection
        # The engine will automatically choose between simple and block bootstrap
        # based on autocorrelation detection
        bootstrap_samples_2d = self.bootstrap_engine.resample(
            durations_array, 
            n_bootstrap=n_bootstrap, 
            method='auto'  # Let engine decide based on autocorrelation
        )
        
        # Extract one duration from each bootstrap sample
        # (since we're testing individual durations, not series means)
        bootstrap_samples = np.array([
            np.random.choice(sample) for sample in bootstrap_samples_2d
        ])
        
        # Determine which method was used
        autocorr = self.bootstrap_engine.detect_autocorrelation(durations_array)
        if abs(autocorr) >= self.bootstrap_engine.autocorr_threshold:
            method_used = "block_bootstrap"
        else:
            method_used = "simple_bootstrap"
        
        # Calculate empirical percentile
        percentile = float(np.mean(bootstrap_samples <= current_duration))
        
        # Two-tailed p-value: test if duration is unusually long or short
        if current_duration >= np.median(bootstrap_samples):
            # Test for unusually long duration (upper tail)
            p_value_upper = np.mean(bootstrap_samples >= current_duration)
            p_value = float(p_value_upper)
        else:
            # Test for unusually short duration (lower tail) 
            p_value_lower = np.mean(bootstrap_samples <= current_duration)
            p_value = float(p_value_lower)
        
        # Two-tailed test
        p_value = 2 * min(p_value, 1.0 - p_value)
        p_value = min(p_value, 1.0)  # Cap at 1.0
        
        is_unusual = p_value < self.significance_level
        
        return (float(percentile), float(p_value), is_unusual, 
                bootstrap_samples, len(historical_durations), method_used) 