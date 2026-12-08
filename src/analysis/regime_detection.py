"""
Regime Detection Module

HMM-based regime detection for financial markets.
Uses Hidden Markov Models to identify market regimes (bearish, neutral, bullish).
"""

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler

from src.analysis.features import FeatureConfig, FeatureEngineer
from src.logger_instance import validation_logger
from src.preprocessing import OHLCData


@dataclass(frozen=True)
class RegimeStateStatistics:
    """Summary statistics of one regime state."""

    periods: float
    percentage: float
    avg_duration: float


@dataclass
class RegimeAnalysisResult:
    """HMM regime analysis results"""

    asset_symbol: str
    timeframe: str
    analysis_period: Tuple[str, str]

    # HMM Results
    fitted_model: hmm.GaussianHMM
    hidden_states: np.ndarray
    state_labels: Dict[int, str]
    current_state: int
    current_state_label: str

    # Model Selection
    model_selection_results: Dict[int, Dict[str, float]]
    selected_n_states: int

    # Features used
    feature_names: List[str]
    features_scaled: bool

    # Timestamps for visualization
    timestamps: Optional[pd.DatetimeIndex] = None

    def to_series(self) -> pd.Series:
        """Convert regime states to pandas Series with timestamps."""
        if self.timestamps is not None:
            # Map state numbers to labels
            state_labels = [self.state_labels[state] for state in self.hidden_states]
            return pd.Series(state_labels, index=self.timestamps, name="regime_state")
        else:
            # Fallback to integer index
            state_labels = [self.state_labels[state] for state in self.hidden_states]
            return pd.Series(state_labels, name="regime_state")

    def get_regime_statistics(self) -> Dict[str, RegimeStateStatistics]:
        """Get summary statistics per regime state."""
        if self.timestamps is None:
            return {}

        regime_series = self.to_series()
        stats: Dict[str, RegimeStateStatistics] = {}

        for state_label in self.state_labels.values():
            state_mask = regime_series == state_label
            state_count = state_mask.sum()
            total_periods = len(regime_series)

            stats[state_label] = RegimeStateStatistics(
                periods=float(state_count),
                percentage=float(state_count / total_periods * 100),
                avg_duration=float(self._calculate_avg_duration(state_mask)),
            )

        return stats

    def get_transition_matrix(self) -> pd.DataFrame:
        """Get regime transition probability matrix for heatmap visualization."""
        state_names = list(self.state_labels.values())
        n_states = len(state_names)

        # Initialize transition count matrix
        transitions = np.zeros((n_states, n_states))

        # Count transitions
        for i in range(len(self.hidden_states) - 1):
            current_state = self.hidden_states[i]
            next_state = self.hidden_states[i + 1]
            transitions[current_state, next_state] += 1

        # Convert to probabilities
        row_sums = transitions.sum(axis=1, keepdims=True)
        # Avoid division by zero
        transition_probs = np.divide(transitions, row_sums, out=np.zeros_like(transitions), where=row_sums != 0)

        return pd.DataFrame(transition_probs, index=state_names, columns=state_names)

    def _calculate_avg_duration(self, state_mask: pd.Series) -> float:
        """Calculate average duration of consecutive periods in state."""
        if state_mask.sum() == 0:
            return 0.0

        # Find consecutive runs
        state_changes = state_mask != state_mask.shift(1)
        run_ids = state_changes.cumsum()

        # Get duration of runs where state is True
        runs_in_state = state_mask.groupby(run_ids).agg(["sum", "count"])
        valid_runs = runs_in_state[runs_in_state["sum"] > 0]["count"]

        return valid_runs.mean() if len(valid_runs) > 0 else 0.0


@dataclass
class RegimeConfig:
    """Configuration for regime detection"""

    n_states_range: Tuple[int, int] = (2, 4)
    n_iter: int = 200
    random_state: int = 42
    covariance_type: str = "full"
    scale_features: bool = True


class RegimeDetector:
    """
    HMM-based regime detector for financial markets.

    Uses Hidden Markov Models to identify market regimes from OHLCV features.
    Automatically selects optimal number of states using BIC/AIC criteria.
    Caches fitted models to avoid refitting on same data.
    """

    def __init__(self, feature_config: Optional[FeatureConfig] = None, regime_config: Optional[RegimeConfig] = None):
        """
        Initialize regime detector.

        Args:
            feature_config: Configuration for feature engineering
            regime_config: Configuration for HMM parameters
        """
        self.feature_config = feature_config or FeatureConfig()
        self.regime_config = regime_config or RegimeConfig()

        # Initialize components
        self.feature_engineer = FeatureEngineer(self.feature_config)
        self.scaler = StandardScaler() if self.regime_config.scale_features else None

        # Model caching (Option B: don't refit if same dataset)
        self._fitted_model: Optional[hmm.GaussianHMM] = None
        self._last_data_hash: Optional[str] = None
        self._last_features: Optional[np.ndarray] = None
        self._last_scaler: Optional[StandardScaler] = None

    def detect_regimes(self, data: Union[pd.DataFrame, OHLCData]) -> RegimeAnalysisResult:
        """
        Detect market regimes using HMM.

        Args:
            data: OHLC data (DataFrame or OHLCData object)

        Returns:
            RegimeAnalysisResult with HMM analysis
        """
        # Handle OHLCData input
        if isinstance(data, OHLCData):
            df = data.to_price_space().data
            symbol = data.symbol
            timeframe = data.timeframe
        else:
            df = data
            symbol = "UNKNOWN"
            timeframe = "daily"

        # Extract features
        features = self.feature_engineer.extract_features(df)

        # Validate features
        self.feature_engineer.validate_features(features)

        # Check if we can use cached model (Option B)
        data_hash = self._calculate_data_hash(features)
        if self._fitted_model is not None and data_hash == self._last_data_hash:
            # Use cached model
            fitted_model = self._fitted_model
            features_for_prediction = self._last_features
            scaler = self._last_scaler
        else:
            # Fit new model
            fitted_model, features_for_prediction, scaler = self._fit_best_model(features)

            # Cache the results
            self._fitted_model = fitted_model
            self._last_data_hash = data_hash
            self._last_features = features_for_prediction
            self._last_scaler = scaler

        # Predict hidden states
        hidden_states = fitted_model.predict(features_for_prediction)

        # Label states based on mean returns (Option 1: Return-Centered Labeling)
        # features_for_prediction cannot be None at this point
        assert features_for_prediction is not None
        state_labels = self._label_states_by_returns(fitted_model, features_for_prediction, hidden_states)

        # Get current state
        current_state = int(hidden_states[-1])
        current_state_label = state_labels[current_state]

        # Create analysis period
        analysis_period = (str(features.index[0].date()), str(features.index[-1].date()))

        # Get model selection results
        model_selection_results = self._get_model_selection_results(features)

        return RegimeAnalysisResult(
            asset_symbol=symbol,
            timeframe=timeframe,
            analysis_period=analysis_period,
            fitted_model=fitted_model,
            hidden_states=hidden_states,
            state_labels=state_labels,
            current_state=current_state,
            current_state_label=current_state_label,
            model_selection_results=model_selection_results,
            selected_n_states=fitted_model.n_components,
            feature_names=list(features.columns),
            features_scaled=self.regime_config.scale_features,
            timestamps=features.index,  # Store timestamps for visualization
        )

    def _calculate_data_hash(self, features: pd.DataFrame) -> str:
        """Calculate hash of feature data for caching"""
        return hashlib.md5(features.values.tobytes()).hexdigest()

    def _fit_best_model(self, features: pd.DataFrame) -> Tuple[hmm.GaussianHMM, np.ndarray, Optional[StandardScaler]]:
        """
        Fit HMM models with different numbers of states and select best using BIC.

        Args:
            features: Feature DataFrame

        Returns:
            Tuple of (best_model, prepared_features, scaler)
        """
        # Prepare features for HMM
        features_array = features.values

        # Scale features if configured
        scaler = None
        if self.regime_config.scale_features:
            scaler = StandardScaler()
            features_array = scaler.fit_transform(features_array)

        # Test different numbers of states
        min_states, max_states = self.regime_config.n_states_range
        best_model = None
        best_bic = np.inf

        for n_states in range(min_states, max_states + 1):
            try:
                # Initialize HMM model
                model = hmm.GaussianHMM(
                    n_components=n_states,
                    covariance_type=self.regime_config.covariance_type,
                    n_iter=self.regime_config.n_iter,
                    random_state=self.regime_config.random_state,
                    init_params="mc",  # Only initialize means and covariances, not start/transition
                )

                # Initialize transition matrix to favor self-transitions
                trans = 0.8 * np.eye(n_states) + 0.2 / (n_states - 1) * (
                    np.ones((n_states, n_states)) - np.eye(n_states)
                )
                model.startprob_ = np.full(n_states, 1.0 / n_states)
                model.transmat_ = trans

                # Fit model
                model.fit(features_array)

                # Calculate BIC
                log_likelihood = model.score(features_array)
                n_params = self._calculate_n_parameters(model)
                bic = -2 * log_likelihood + n_params * np.log(len(features_array))

                # Select best model
                if bic < best_bic:
                    best_bic = bic
                    best_model = model

            except (ValueError, np.linalg.LinAlgError):
                # hmmlearn signals a degenerate fit (singular covariance, invalid start/transition
                # probabilities) with ValueError/LinAlgError. That configuration is skipped on
                # purpose; if every configuration fails, the ValueError below is raised.
                continue

        if best_model is None:
            raise ValueError("Failed to fit any HMM model. Check feature quality and parameters.")

        return best_model, features_array, scaler

    def _calculate_n_parameters(self, model: hmm.GaussianHMM) -> int:
        """Calculate number of parameters in HMM model"""
        n_states = model.n_components
        n_features = model.means_.shape[1]

        # Transition matrix parameters (n_states * (n_states - 1))
        n_trans = n_states * (n_states - 1)

        # Mean parameters (n_states * n_features)
        n_means = n_states * n_features

        # Covariance parameters depend on covariance type
        if model.covariance_type == "full":
            n_covars = n_states * n_features * (n_features + 1) // 2
        elif model.covariance_type == "diag":
            n_covars = n_states * n_features
        elif model.covariance_type == "spherical":
            n_covars = n_states
        else:  # tied
            n_covars = n_features * (n_features + 1) // 2

        return n_trans + n_means + n_covars

    def _label_states_by_returns(
        self, model: hmm.GaussianHMM, features: np.ndarray, hidden_states: np.ndarray
    ) -> Dict[int, str]:
        """
        Label states based on mean returns (Option 1: Return-Centered Labeling).

        Args:
            model: Fitted HMM model
            features: Feature array
            hidden_states: Predicted hidden states

        Returns:
            Dictionary mapping state indices to labels
        """
        n_states = model.n_components

        # Calculate mean return for each state (return is first feature)
        state_returns = []
        for state in range(n_states):
            state_mask = hidden_states == state
            if np.any(state_mask):
                mean_return = features[state_mask, 0].mean()  # Return is first feature
            else:
                mean_return = 0.0  # Default for states with no observations
            state_returns.append(mean_return)

        # Sort states by mean return
        sorted_states = np.argsort(state_returns)

        # Assign labels based on number of states
        if n_states == 2:
            labels = {sorted_states[0]: "bearish", sorted_states[1]: "bullish"}
        elif n_states == 3:
            labels = {sorted_states[0]: "bearish", sorted_states[1]: "neutral", sorted_states[2]: "bullish"}
        elif n_states == 4:
            # For 4 states, use more granular labels
            labels = {
                sorted_states[0]: "bearish",
                sorted_states[1]: "neutral_bearish",
                sorted_states[2]: "neutral_bullish",
                sorted_states[3]: "bullish",
            }
        else:
            # For more than 4 states, use ordinal labels
            labels = {sorted_states[i]: f"state_{i}" for i in range(n_states)}

        return labels

    def _get_model_selection_results(self, features: pd.DataFrame) -> Dict[int, Dict[str, float]]:
        """Get model selection results for different numbers of states"""
        features_array = features.values

        if self.regime_config.scale_features:
            scaler = StandardScaler()
            features_array = scaler.fit_transform(features_array)

        results = {}
        min_states, max_states = self.regime_config.n_states_range

        for n_states in range(min_states, max_states + 1):
            try:
                # Fit model
                model = hmm.GaussianHMM(
                    n_components=n_states,
                    covariance_type=self.regime_config.covariance_type,
                    n_iter=self.regime_config.n_iter,
                    random_state=self.regime_config.random_state,
                    init_params="mc",  # Only initialize means and covariances, not start/transition
                )

                # Initialize transition matrix
                trans = 0.8 * np.eye(n_states) + 0.2 / (n_states - 1) * (
                    np.ones((n_states, n_states)) - np.eye(n_states)
                )
                model.startprob_ = np.full(n_states, 1.0 / n_states)
                model.transmat_ = trans

                model.fit(features_array)

                # Calculate metrics
                log_likelihood = model.score(features_array)
                n_params = self._calculate_n_parameters(model)
                n_samples = len(features_array)

                bic = -2 * log_likelihood + n_params * np.log(n_samples)
                aic = -2 * log_likelihood + 2 * n_params

                results[n_states] = {"log_likelihood": log_likelihood, "bic": bic, "aic": aic, "n_parameters": n_params}

            except (ValueError, np.linalg.LinAlgError):
                # Same degenerate-fit failures as above: the state count is left out of the
                # results on purpose, so callers see which n_states could not be fitted.
                continue

        return results

    def print_state_characteristics(self, result: RegimeAnalysisResult, features: pd.DataFrame) -> None:
        """
        Print detailed characteristics of each regime state.

        Args:
            result: RegimeAnalysisResult from detect_regimes
            features: Original features DataFrame used for analysis
        """
        validation_logger.log_progress(f"\nHMM State Characteristics ({result.selected_n_states} states detected)")
        validation_logger.log_progress("=" * 70)

        model = result.fitted_model
        hidden_states = result.hidden_states
        state_labels = result.state_labels

        # Align features and hidden states
        min_length = min(len(features), len(hidden_states))
        features_aligned = features.iloc[-min_length:]
        states_aligned = hidden_states[-min_length:]

        for state_idx in sorted(state_labels.keys()):
            state_label = state_labels[state_idx]
            state_mask = states_aligned == state_idx

            if not np.any(state_mask):
                validation_logger.log_progress(f"\n{state_label.upper()} (State {state_idx}): No observations")
                continue

            state_features = features_aligned[state_mask]
            n_periods = len(state_features)

            validation_logger.log_progress(f"\n{state_label.upper()} (State {state_idx}):")
            validation_logger.log_progress(
                f"Periods: {n_periods} ({n_periods / len(features_aligned) * 100:.1f}% of data)"
            )

            # Feature statistics
            for i, feature_name in enumerate(features.columns):
                feature_values = state_features.iloc[:, i]
                mean_val = feature_values.mean()
                std_val = feature_values.std()

                validation_logger.log_progress(f"{feature_name.title()}:")
                validation_logger.log_progress(f"Mean: {mean_val:+.6f}, Std: {std_val:.6f}")

                if feature_name == "return":
                    # Convert to annualized terms for returns
                    daily_mean = mean_val
                    daily_std = std_val
                    annualized_return = daily_mean * 252  # Assuming daily data
                    annualized_vol = daily_std * np.sqrt(252)
                    validation_logger.log_progress(
                        f"Annualized: Return: {annualized_return:+.2%}, Volatility: {annualized_vol:.2%}"
                    )

            # Transition probabilities
            validation_logger.log_progress("Transition Probabilities:")
            for j, target_state_idx in enumerate(sorted(state_labels.keys())):
                target_label = state_labels[target_state_idx]
                prob = model.transmat_[state_idx, target_state_idx]
                validation_logger.log_progress(f"→ {target_label}: {prob:.3f}")

            # Expected sojourn time
            self_transition = model.transmat_[state_idx, state_idx]
            if self_transition < 1.0:
                expected_duration = 1.0 / (1.0 - self_transition)
                validation_logger.log_progress(f"⏱ Expected Duration: {expected_duration:.1f} periods")
            else:
                validation_logger.log_progress("⏱ Expected Duration: Infinite (self-transition = 1.0)")

        validation_logger.log_progress("\n" + "=" * 70)
