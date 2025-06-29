"""
Monte Carlo Engine for Trading Strategy Validation

This module provides Monte Carlo permutation testing specifically designed for
trading strategies, handling OHLC bar permutation and strategy re-optimization.
"""

import numpy as np
import pandas as pd
import cupy as cp
from dataclasses import dataclass
from typing import Tuple, Callable, Optional, Union, List, Dict, Any
import warnings

from .bootstrap_engine import BootstrapResult
from .autocorr_detection import AutocorrelationDetector
from .confidence_intervals import ConfidenceIntervals
from .statistical_tests import StatisticalTests

# Type alias for arrays that can be on CPU or GPU
ArrayLike = Union[np.ndarray, cp.ndarray]


@dataclass
class MonteCarloResult:
    """
    Results from Monte Carlo permutation test.
    
    Attributes:
        statistic: Original test statistic (e.g., strategy performance)
        p_value: P-value from permutation test
        confidence_interval: Confidence interval for the statistic
        effect_size: Cohen's d effect size
        statistical_power: Estimated statistical power
        permutation_distribution: Array of permutation statistics
        autocorrelation: Detected autocorrelation in data
        method_used: Permutation method used ('full_shuffle', 'block', 'trend_preserving')
        n_permutations: Number of permutations performed
        failed_permutations: Number of failed permutations
        computation_device: Device used for computation ('cpu' or 'gpu')
    """
    statistic: float
    p_value: float
    confidence_interval: Tuple[float, float]
    effect_size: float
    statistical_power: float
    permutation_distribution: np.ndarray
    autocorrelation: float
    method_used: str
    n_permutations: int = 0
    failed_permutations: int = 0
    computation_device: str = 'cpu'


class MonteCarloEngine:
    """
    Monte Carlo engine for trading strategy permutation testing.
    
    Provides sophisticated permutation testing for trading strategies with:
    - OHLC bar permutation with realistic price movements
    - Multi-market correlation preservation
    - Strategy re-optimization on permuted data
    - GPU acceleration for large-scale testing
    - Integration with simulation module statistical framework
    """
    
    def __init__(self, 
                 use_gpu: bool = True,
                 autocorr_threshold: float = 0.1,
                 confidence_level: float = 0.95,
                 random_state: Optional[int] = None):
        """
        Initialize the Monte Carlo engine.
        
        Args:
            use_gpu: Whether to enable GPU acceleration
            autocorr_threshold: Threshold for switching to block permutation
            confidence_level: Default confidence level for intervals
            random_state: Random seed for reproducibility
        """
        self.use_gpu = use_gpu
        self.autocorr_threshold = autocorr_threshold
        self.confidence_level = confidence_level
        self.random_state = random_state
        
        # Initialize GPU if available
        if self.use_gpu:
            try:
                self.device = cp.cuda.Device()
                self.gpu_available = True
            except:
                self.gpu_available = False
                self.use_gpu = False
        else:
            self.gpu_available = False
        
        # Set random seeds
        if random_state is not None:
            np.random.seed(random_state)
            if self.gpu_available:
                cp.random.seed(random_state)
        
        # Initialize components from simulation module
        self.autocorr_detector = AutocorrelationDetector()
        self.confidence_intervals = ConfidenceIntervals()
        self.statistical_tests = StatisticalTests()
    
    def bar_permutation_test(
        self,
        strategy_func: Callable,
        ohlc_data: Union[pd.DataFrame, List[pd.DataFrame], np.ndarray, List[np.ndarray]],
        n_permutations: int = 1000,
        preserve_trend: bool = False,
        alpha: float = 0.05,
        block_size: Optional[int] = None,
        start_index: int = 0
    ) -> MonteCarloResult:
        """
        Sophisticated bar permutation test for trading strategies.
        
        Args:
            strategy_func: Function that takes OHLC data and returns performance metric
            ohlc_data: OHLC data as DataFrame or list of DataFrames for multiple markets
            n_permutations: Number of permutations for statistical test
            preserve_trend: Whether to use trend-preserving permutation
            alpha: Significance level
            block_size: Block size for trend-preserving permutation (auto if None)
            start_index: Index to start permutation from
            
        Returns:
            MonteCarloResult with comprehensive test results
        """
        # Calculate original strategy performance
        try:
            original_performance = strategy_func(ohlc_data)
            if not np.isfinite(original_performance):
                raise ValueError("Original strategy performance is not finite")
        except Exception as e:
            raise RuntimeError(f"Failed to calculate original strategy performance: {e}") from e
        
        # Detect autocorrelation for method selection
        if isinstance(ohlc_data, pd.DataFrame):
            close_prices = ohlc_data['Close'].values
        elif isinstance(ohlc_data, list) and len(ohlc_data) > 0:
            if isinstance(ohlc_data[0], pd.DataFrame):
                close_prices = ohlc_data[0]['Close'].values
            else:
                close_prices = np.array(ohlc_data[0])[:, 3]  # Close is 4th column
        else:
            close_prices = np.array(ohlc_data)[:, 3]  # Close is 4th column
        
        # Ensure close_prices is numpy array for autocorrelation detection
        close_prices = np.asarray(close_prices)
        autocorr = self.autocorr_detector.detect_autocorrelation(close_prices)['first_order_acf']
        
        # Auto-select permutation method based on autocorrelation
        if not preserve_trend and autocorr > self.autocorr_threshold:
            preserve_trend = True
            warnings.warn(f"High autocorrelation ({autocorr:.3f}) detected, switching to trend-preserving permutation")
        
        # Generate permutation distribution
        permuted_results = []
        failed_permutations = 0
        
        print(f"   Running {n_permutations} Monte Carlo permutations...")
        
        # Use GPU for permutation generation if beneficial
        use_gpu_for_permutation = self._should_use_gpu_for_permutation(n_permutations, len(close_prices))
        
        for i in range(n_permutations):
            if i > 0 and i % 100 == 0:
                print(f"   Progress: {i}/{n_permutations} permutations completed")
            
            try:
                # Generate permuted OHLC data
                permuted_data = self._permute_ohlc_bars(
                    ohlc_data=ohlc_data,
                    preserve_trend=preserve_trend,
                    block_size=block_size,
                    start_index=start_index,
                    seed=self.random_state + i if self.random_state else None,
                    use_gpu=use_gpu_for_permutation
                )
                
                # Calculate performance on permuted data (strategy re-optimization)
                perf = strategy_func(permuted_data)
                
                if np.isfinite(perf):
                    permuted_results.append(perf)
                else:
                    permuted_results.append(0.0)
                    failed_permutations += 1
                    
            except Exception as e:
                permuted_results.append(0.0)
                failed_permutations += 1
                if i < 10:  # Only warn for first few failures
                    warnings.warn(f"Permutation {i} failed: {e}")
                continue
        
        if not permuted_results:
            raise RuntimeError("No valid permutation results generated - all permutations failed")
        
        if failed_permutations > n_permutations * 0.5:
            warnings.warn(f"High permutation failure rate: {failed_permutations}/{n_permutations} failed")
        
        permuted_results = np.array(permuted_results)
        
        # Calculate statistics using simulation module components
        p_value = self._calculate_permutation_p_value(original_performance, permuted_results)
        effect_size = self.statistical_tests.cohens_d(
            np.array([original_performance]), 
            null_mean=float(np.mean(permuted_results))
        )
        
        # Estimate statistical power
        power_result = self.statistical_tests.estimate_power(
            effect_size, sample_size=len(permuted_results)
        )
        statistical_power = power_result['power']
        
        # Confidence interval using advanced methods
        ci_lower, ci_upper = self.confidence_intervals.percentile_interval(
            permuted_results, self.confidence_level
        )
        
        # Determine method used
        if preserve_trend:
            method_used = 'trend_preserving'
        else:
            method_used = 'full_shuffle'
        
        device_used = 'gpu' if use_gpu_for_permutation else 'cpu'
        
        return MonteCarloResult(
            statistic=original_performance,
            p_value=p_value,
            confidence_interval=(ci_lower, ci_upper),
            effect_size=effect_size,
            statistical_power=statistical_power,
            permutation_distribution=permuted_results,
            autocorrelation=autocorr,
            method_used=method_used,
            n_permutations=len(permuted_results),
            failed_permutations=failed_permutations,
            computation_device=device_used
        )
    
    def _should_use_gpu_for_permutation(self, n_permutations: int, data_size: int) -> bool:
        """Determine if GPU should be used for permutation generation."""
        return self.gpu_available and n_permutations >= 500 and data_size >= 100
    
    def _permute_ohlc_bars(
        self,
        ohlc_data: Union[pd.DataFrame, List[pd.DataFrame], np.ndarray, List[np.ndarray]],
        preserve_trend: bool = False,
        block_size: Optional[int] = None,
        start_index: int = 0,
        seed: Optional[int] = None,
        use_gpu: bool = False
    ) -> Union[pd.DataFrame, List[pd.DataFrame], np.ndarray, List[np.ndarray]]:
        """
        Sophisticated OHLC bar permutation with GPU acceleration.
        
        This is an enhanced version of the permute_bars function from tests.py
        with GPU acceleration and simulation module integration.
        """
        if seed is not None:
            np.random.seed(seed)
            if use_gpu and self.gpu_available:
                cp.random.seed(seed)
        
        # Handle DataFrame input
        if isinstance(ohlc_data, pd.DataFrame):
            ohlc_list = [ohlc_data]
            single_market = True
            is_dataframe = True
        elif isinstance(ohlc_data, list):
            if len(ohlc_data) > 0 and isinstance(ohlc_data[0], pd.DataFrame):
                ohlc_list = ohlc_data
                single_market = False
                is_dataframe = True
            else:
                ohlc_list = ohlc_data
                single_market = False
                is_dataframe = False
        else:
            # Assume numpy array
            ohlc_list = [ohlc_data]
            single_market = True
            is_dataframe = False
        
        n_markets = len(ohlc_list)
        
        if is_dataframe:
            # Type cast to ensure we have DataFrame
            first_df = ohlc_list[0]
            if isinstance(first_df, pd.DataFrame):
                time_index = first_df.index
                n_bars = len(first_df)
                required_cols = ['Open', 'High', 'Low', 'Close']
            else:
                raise ValueError("Expected DataFrame but got different type")
        else:
            n_bars = len(ohlc_list[0])
            time_index = None
        
        # Validate start_index
        if start_index >= n_bars - 1:
            raise ValueError("start_index must be less than n_bars - 1")
        
        perm_index = start_index + 1
        perm_n = n_bars - perm_index
        
        if perm_n <= 0:
            raise ValueError("No bars available for permutation after start_index")
        
        # Choose device for computation
        if use_gpu and self.gpu_available:
            device_module = cp
        else:
            device_module = np
        
        # Initialize arrays for relative price movements
        start_bar = device_module.empty((n_markets, 4))
        relative_open = device_module.empty((n_markets, perm_n))
        relative_high = device_module.empty((n_markets, perm_n))
        relative_low = device_module.empty((n_markets, perm_n))
        relative_close = device_module.empty((n_markets, perm_n))
        
        # Process each market
        for mkt_i, market_data in enumerate(ohlc_list):
            if is_dataframe:
                # Type cast to ensure we have DataFrame
                if isinstance(market_data, pd.DataFrame):
                    # Validate required columns
                    missing_cols = [col for col in required_cols if col not in market_data.columns]
                    if missing_cols:
                        raise ValueError(f"Market {mkt_i} missing columns: {missing_cols}")
                    
                    # Convert to log space
                    ohlc_values = market_data[required_cols].values
                else:
                    raise ValueError("Expected DataFrame but got different type")
            else:
                ohlc_values = market_data
            
            # Move to device if using GPU
            if use_gpu and self.gpu_available:
                ohlc_values = cp.asarray(ohlc_values)
            
            try:
                log_bars = device_module.log(ohlc_values)
            except Exception as e:
                raise ValueError(f"Failed to compute log prices for market {mkt_i}: {e}")
            
            # Store start bar
            start_bar[mkt_i] = log_bars[start_index]
            
            # Calculate relative movements
            r_o = log_bars[1:, 0] - log_bars[:-1, 3]  # Gap movements
            r_h = log_bars[:, 1] - log_bars[:, 0]     # Intrabar movements
            r_l = log_bars[:, 2] - log_bars[:, 0]
            r_c = log_bars[:, 3] - log_bars[:, 0]
            
            # Store relative movements
            relative_open[mkt_i] = r_o[perm_index-1:]
            relative_high[mkt_i] = r_h[perm_index:]
            relative_low[mkt_i] = r_l[perm_index:]
            relative_close[mkt_i] = r_c[perm_index:]
        
        # Permutation strategy
        idx = device_module.arange(perm_n)
        
        if preserve_trend:
            # Block permutation to preserve trends
            if block_size is None:
                if use_gpu and self.gpu_available:
                    block_size = max(5, int(cp.sqrt(perm_n).get()))
                else:
                    block_size = max(5, int(np.sqrt(perm_n)))
            
            # GPU-accelerated block permutation
            relative_high, relative_low, relative_close, relative_open = self._block_permutation_gpu(
                relative_high, relative_low, relative_close, relative_open,
                block_size, perm_n, device_module
            )
        else:
            # Full shuffle with separate permutations
            if use_gpu and self.gpu_available:
                perm1 = cp.random.permutation(idx)
                perm2 = cp.random.permutation(idx)
            else:
                perm1 = np.random.permutation(idx)
                perm2 = np.random.permutation(idx)
            
            relative_high = relative_high[:, perm1]
            relative_low = relative_low[:, perm1]
            relative_close = relative_close[:, perm1]
            relative_open = relative_open[:, perm2]
        
        # Reconstruct permuted OHLC data
        permuted_ohlc = []
        
        for mkt_i, market_data in enumerate(ohlc_list):
            perm_bars = device_module.zeros((n_bars, 4))
            
            if is_dataframe:
                if isinstance(market_data, pd.DataFrame):
                    if use_gpu and self.gpu_available:
                        original_log_bars = device_module.log(cp.asarray(market_data[required_cols].values))
                    else:
                        original_log_bars = device_module.log(market_data[required_cols].values)
                else:
                    raise ValueError("Expected DataFrame but got different type")
            else:
                if use_gpu and self.gpu_available:
                    original_log_bars = device_module.log(cp.asarray(market_data))
                else:
                    original_log_bars = device_module.log(market_data)
            
            # Copy original data before permutation index
            perm_bars[:perm_index] = original_log_bars[:perm_index]
            
            # Reconstruct permuted bars
            for i in range(perm_index, n_bars):
                k = i - perm_index
                if k < relative_open.shape[1]:
                    # Reconstruct OHLC relationships
                    perm_bars[i, 0] = perm_bars[i-1, 3] + relative_open[mkt_i, k]  # Open
                    perm_bars[i, 1] = perm_bars[i, 0] + relative_high[mkt_i, k]    # High
                    perm_bars[i, 2] = perm_bars[i, 0] + relative_low[mkt_i, k]     # Low
                    perm_bars[i, 3] = perm_bars[i, 0] + relative_close[mkt_i, k]   # Close
            
            # Convert back from log space
            perm_bars = device_module.exp(perm_bars)
            
            # Move back to CPU for final result
            if use_gpu and self.gpu_available:
                # Convert CuPy array back to NumPy
                perm_bars = cp.asnumpy(perm_bars)
            
            if is_dataframe and isinstance(market_data, pd.DataFrame):
                # Create DataFrame with same structure as input
                perm_df = pd.DataFrame(
                    perm_bars,
                    index=time_index,
                    columns=required_cols
                )
                permuted_ohlc.append(perm_df)
            else:
                permuted_ohlc.append(perm_bars)
        
        # Return in same format as input
        if single_market:
            return permuted_ohlc[0]
        else:
            return permuted_ohlc
    
    def _block_permutation_gpu(
        self,
        relative_high: Union[np.ndarray, cp.ndarray],
        relative_low: Union[np.ndarray, cp.ndarray],
        relative_close: Union[np.ndarray, cp.ndarray],
        relative_open: Union[np.ndarray, cp.ndarray],
        block_size: int,
        perm_n: int,
        device_module
    ) -> Tuple[Union[np.ndarray, cp.ndarray], Union[np.ndarray, cp.ndarray], Union[np.ndarray, cp.ndarray], Union[np.ndarray, cp.ndarray]]:
        """GPU-accelerated block permutation."""
        # Create blocks
        n_blocks = int(np.ceil(perm_n / block_size))
        
        # Generate block permutation indices
        if device_module == cp:
            block_indices = cp.random.permutation(n_blocks)
        else:
            block_indices = np.random.permutation(n_blocks)
        
        # Initialize permuted arrays
        perm_relative_high = device_module.zeros_like(relative_high)
        perm_relative_low = device_module.zeros_like(relative_low)
        perm_relative_close = device_module.zeros_like(relative_close)
        perm_relative_open = device_module.zeros_like(relative_open)
        
        # Reconstruct permuted arrays using vectorized operations
        pos = 0
        for block_idx in block_indices:
            start_idx = int(block_idx) * block_size
            end_idx = min(start_idx + block_size, perm_n)
            block_size_actual = end_idx - start_idx
            
            if pos + block_size_actual <= perm_n:
                perm_relative_high[:, pos:pos+block_size_actual] = relative_high[:, start_idx:end_idx]
                perm_relative_low[:, pos:pos+block_size_actual] = relative_low[:, start_idx:end_idx]
                perm_relative_close[:, pos:pos+block_size_actual] = relative_close[:, start_idx:end_idx]
                perm_relative_open[:, pos:pos+block_size_actual] = relative_open[:, start_idx:end_idx]
                pos += block_size_actual
        
        return perm_relative_high, perm_relative_low, perm_relative_close, perm_relative_open
    
    def _calculate_permutation_p_value(
        self,
        original_statistic: float,
        permuted_statistics: np.ndarray
    ) -> float:
        """Calculate permutation p-value using conservative approach."""
        n_better = np.sum(permuted_statistics >= original_statistic)
        # Conservative p-value following Phipson & Smyth (2010)
        p_value = float((n_better + 1) / (len(permuted_statistics) + 1))
        return p_value
    
    def convert_to_bootstrap_result(self, mc_result: MonteCarloResult) -> BootstrapResult:
        """Convert MonteCarloResult to BootstrapResult for compatibility."""
        return BootstrapResult(
            statistic=mc_result.statistic,
            p_value=mc_result.p_value,
            confidence_interval=mc_result.confidence_interval,
            effect_size=mc_result.effect_size,
            statistical_power=mc_result.statistical_power,
            bootstrap_distribution=mc_result.permutation_distribution,
            autocorrelation=mc_result.autocorrelation,
            method_used=mc_result.method_used,
            sample_size_recommendation=0,  # Not applicable for permutation tests
            computation_device=mc_result.computation_device
        ) 