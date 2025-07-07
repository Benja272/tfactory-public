"""
Persistence Analysis Module - HMM Adaptation

Transition probability analysis and regime persistence for HMM-based regime detection.
Simplified version focused on HMM state transitions and sojourn times.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from scipy import stats
from hmmlearn import hmm

from src.simulation.statistical_tests import StatisticalTests
from src.simulation import MultipleTestingController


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
    
    # Statistical tests
    persistence_is_unusual: bool
    persistence_p_value: float


class TransitionAnalyzer:
    """
    Simplified transition analyzer for HMM regime persistence.
    
    Analyzes HMM transition matrices and tests if current regime persistence
    is statistically unusual based on expected sojourn times.
    """
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize transition analyzer.
        
        Args:
            significance_level: Alpha level for statistical tests
        """
        self.significance_level = significance_level
        self.statistical_tests = StatisticalTests()
    
    def analyze_transitions(
        self,
        fitted_model: hmm.GaussianHMM,
        hidden_states: np.ndarray,
        state_labels: Dict[int, str],
        asset_symbol: str = "UNKNOWN",
        timeframe: str = "daily"
    ) -> TransitionAnalysisResult:
        """
        Analyze HMM transitions and test regime persistence.
        
        Args:
            fitted_model: Fitted HMM model
            hidden_states: Predicted state sequence
            state_labels: State label mapping
            asset_symbol: Asset symbol for context
            timeframe: Timeframe for context
            
        Returns:
            TransitionAnalysisResult with analysis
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
        
        # Test if current persistence is unusual
        persistence_percentile, persistence_p_value, persistence_is_unusual = self._test_persistence_significance(
            current_duration, expected_duration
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
            persistence_p_value=persistence_p_value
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
    
    def _test_persistence_significance(
        self, 
        current_duration: int, 
        expected_duration: float
    ) -> Tuple[float, float, bool]:
        """
        Test if current persistence is statistically unusual.
        
        Uses geometric distribution (discrete analog of exponential)
        since sojourn times in HMM follow geometric distribution.
        
        Args:
            current_duration: Observed duration in current state
            expected_duration: Expected duration from transition matrix
            
        Returns:
            Tuple of (percentile, p_value, is_unusual)
        """
        if np.isinf(expected_duration) or expected_duration <= 1.0:
            return 0.5, 1.0, False
        
        # For geometric distribution with mean = expected_duration:
        # p = 1 / expected_duration (probability of leaving state)
        p_leave = 1.0 / expected_duration
        
        # P(duration >= current_duration) = (1 - p_leave)^(current_duration - 1)
        # This is the survival function of geometric distribution
        survival_prob = (1 - p_leave) ** (current_duration - 1)
        
        # Percentile in the distribution
        percentile = 1.0 - survival_prob
        
        # P-value for two-tailed test (is duration unusually long or short?)
        # For geometric distribution, test against expected value
        if current_duration > expected_duration:
            p_value = survival_prob  # Upper tail
        else:
            p_value = 1.0 - survival_prob  # Lower tail
        
        # Two-tailed test
        p_value = 2 * min(p_value, 1 - p_value)
        
        is_unusual = p_value < self.significance_level
        
        return float(percentile), float(p_value), is_unusual 