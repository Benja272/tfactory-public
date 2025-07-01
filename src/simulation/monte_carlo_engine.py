"""
Monte Carlo Engine for Trading Strategy Validation

This module provides Monte Carlo permutation testing specifically designed for
trading strategies, handling OHLC bar permutation and strategy re-optimization.
"""

from typing import List, Optional, Tuple
from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd

# Conditional imports for type checking to avoid circular imports
from ..preprocessing import OHLCData, MultiMarketOHLC

# Try to import CuPy for GPU acceleration
import cupy as cp


# Import simulation module components
from .bootstrap_engine import BootstrapResult
from .autocorr_detection import AutocorrelationDetector
from .confidence_intervals import ConfidenceIntervals
from .statistical_tests import StatisticalTests

# Import at module level to avoid NameError issues
from ..preprocessing import OHLCData, MultiMarketOHLC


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
        if self.use_gpu and cp is not None:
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
            if self.gpu_available and cp is not None:
                cp.random.seed(random_state)
        
        # Initialize components from simulation module
        self.autocorr_detector = AutocorrelationDetector()
        self.confidence_intervals = ConfidenceIntervals()
        self.statistical_tests = StatisticalTests()
    
    def _should_use_gpu_for_permutation(self, n_permutations: int, data_size: int) -> bool:
        """
        Determine if GPU should be used for permutation operations.
        
        Based on performance analysis:
        - Bootstrap operations: GPU is 5x faster
        - Bar permutation operations: GPU is 10-15x slower due to complex OHLC reconstruction
        
        Args:
            n_permutations: Number of permutations
            data_size: Size of data being permuted
            
        Returns:
            True if GPU should be used, False otherwise
        """
        # FORCE CPU for bar permutation based on performance analysis
        # Complex OHLC data structures and reconstruction loops perform poorly on GPU
        return False  # Always use CPU for bar permutation
    
    def _permute_ohlc_bars(
        self,
        multi_market_data: 'MultiMarketOHLC',
        preserve_trend: bool = False,
        block_size: Optional[int] = None,
        start_index: int = 0,
        seed: Optional[int] = None
    ) -> 'MultiMarketOHLC':
        """
        Enhanced OHLC bar permutation using MultiMarketOHLC architecture.
        
        PERFORMANCE OPTIMIZED:
        - Works directly with log space data (no conversion overhead)
        - Simplified API using only MultiMarketOHLC (single markets wrapped)
        - Maintains OHLC relationships efficiently
        - Volume data stays untouched
        - GPU acceleration available for suitable data sizes
        
        Args:
            multi_market_data: MultiMarketOHLC object (already in log space)
            preserve_trend: Whether to use block permutation for trend preservation
            block_size: Block size for trend-preserving permutation (auto if None)
            start_index: Index to start permutation from
            seed: Random seed for reproducibility
            
        Returns:
            Permuted MultiMarketOHLC object
        """
        if seed is not None:
            np.random.seed(seed)
            if self.gpu_available and cp is not None:
                cp.random.seed(seed)
        
        # Extract markets and ensure log space
        markets = [market.to_log_space() for market in multi_market_data.markets]
        n_markets = len(markets)
        n_bars = len(markets[0])
        
        # Validate start_index
        if start_index >= n_bars - 1:
            raise ValueError("start_index must be less than n_bars - 1")
        
        perm_index = start_index + 1
        perm_n = n_bars - perm_index
        
        if perm_n <= 0:
            raise ValueError("No bars available for permutation after start_index")
        
        # Determine if we should use GPU
        use_gpu = (self.use_gpu and self.gpu_available and cp is not None and
                  self._should_use_gpu_for_permutation(1, n_bars * n_markets))
        
        # Extract OHLC data efficiently (already in log space!)
        OHLC_COLS = ['Open', 'High', 'Low', 'Close']
        
        # Calculate relative movements for all markets
        relative_movements = []
        for market in markets:
            log_bars = market.data[OHLC_COLS].values
            
            if use_gpu and cp is not None:
                log_bars = cp.asarray(log_bars)
            
            # Calculate relative movements (efficient vectorized operations)
            # Gap movements: open[i] - close[i-1]

            r_o = log_bars[1:, 0] - log_bars[:-1, 3]
            r_h = log_bars[:, 1] - log_bars[:, 0]
            r_l = log_bars[:, 2] - log_bars[:, 0]
            r_c = log_bars[:, 3] - log_bars[:, 0]
            
            relative_movements.append({
                'open': r_o[perm_index-1:],    # Gap movements
                'high': r_h[perm_index:],      # Intrabar movements
                'low': r_l[perm_index:],
                'close': r_c[perm_index:]
            })
        
        # Generate permutation indices
        if use_gpu and cp is not None:
            idx = cp.arange(perm_n)
        else:
            idx = np.arange(perm_n)
        
        if preserve_trend:
            # Block permutation to preserve local correlations
            if block_size is None:
                block_size = max(5, int(np.sqrt(perm_n)))
            
            # Create block indices
            n_blocks = int(np.ceil(perm_n / block_size))
            if use_gpu and cp is not None:
                block_indices = cp.random.permutation(n_blocks)
            else:
                block_indices = np.random.permutation(n_blocks)
            
            # Generate permuted indices for intrabar and gap movements
            if use_gpu and cp is not None:
                intrabar_perm = cp.zeros(perm_n, dtype=int)
                gap_perm = cp.zeros(perm_n, dtype=int)
            else:
                intrabar_perm = np.zeros(perm_n, dtype=int)
                gap_perm = np.zeros(perm_n, dtype=int)
            
            pos = 0
            for block_idx in block_indices:
                start_idx = block_idx * block_size
                end_idx = min(start_idx + block_size, perm_n)
                block_size_actual = end_idx - start_idx
                
                if pos + block_size_actual <= perm_n:
                    if use_gpu and cp is not None:
                        intrabar_perm[pos:pos+block_size_actual] = cp.arange(start_idx, end_idx)
                        gap_perm[pos:pos+block_size_actual] = cp.arange(start_idx, end_idx)
                    else:
                        intrabar_perm[pos:pos+block_size_actual] = np.arange(start_idx, end_idx)
                        gap_perm[pos:pos+block_size_actual] = np.arange(start_idx, end_idx)
                    pos += block_size_actual
        else:
            # Full shuffle with separate permutations for gaps vs intrabar
            if use_gpu and cp is not None:
                intrabar_perm = cp.random.permutation(idx)
                gap_perm = cp.random.permutation(idx)
            else:
                intrabar_perm = np.random.permutation(idx)
                gap_perm = np.random.permutation(idx)
        
        # Reconstruct permuted OHLC data
        permuted_markets = []
        
        for market_idx, market in enumerate(markets):
            movements = relative_movements[market_idx]
            
            # Start with original data
            permuted_data = market.data.copy()
            log_bars = permuted_data[OHLC_COLS].values
            
            if use_gpu and cp is not None:
                log_bars = cp.asarray(log_bars)
            
            # Apply permuted movements
            for i in range(perm_index, n_bars):
                k = i - perm_index
                if k < len(movements['open']):
                    # Reconstruct bar using permuted movements
                    log_bars[i, 0] = log_bars[i-1, 3] + movements['open'][gap_perm[k]]     # Open
                    log_bars[i, 1] = log_bars[i, 0] + movements['high'][intrabar_perm[k]]  # High
                    log_bars[i, 2] = log_bars[i, 0] + movements['low'][intrabar_perm[k]]   # Low
                    log_bars[i, 3] = log_bars[i, 0] + movements['close'][intrabar_perm[k]] # Close
            
            # Convert back to CPU if needed
            if use_gpu and cp is not None:
                log_bars = cp.asnumpy(log_bars)
            
            # Update the DataFrame with permuted log values
            permuted_data[OHLC_COLS] = log_bars
            
            # Create new OHLCData object (still in log space)
            permuted_market = OHLCData(
                data=permuted_data,
                symbol=market.symbol,
                timeframe=market.timeframe,
                is_log_space=True  # Explicitly maintain log space
            )
            
            permuted_markets.append(permuted_market)
        
        return MultiMarketOHLC(permuted_markets)
    
    def _generate_batch_permutations(
        self,
        multi_market_data: 'MultiMarketOHLC',
        n_permutations: int,
        preserve_trend: bool = False,
        block_size: Optional[int] = None,
        start_index: int = 0,
        seed: Optional[int] = None
    ) -> List['MultiMarketOHLC']:
        """
        Generate multiple permutations at once for better performance.
        
        This is significantly faster than calling _permute_ohlc_bars multiple times
        because it:
        - Calculates relative movements once
        - Generates all permutation indices at once
        - Vectorizes the reconstruction process
        - Avoids repeated setup overhead
        - Supports GPU acceleration for suitable workloads
        
        Args:
            multi_market_data: MultiMarketOHLC object
            n_permutations: Number of permutations to generate
            preserve_trend: Whether to use block permutation
            block_size: Block size for trend-preserving permutation
            start_index: Index to start permutation from
            seed: Random seed for reproducibility
            
        Returns:
            List of permuted MultiMarketOHLC objects
        """
        if seed is not None:
            np.random.seed(seed)
            if self.gpu_available and cp is not None:
                cp.random.seed(seed)
        
        # Extract markets and ensure log space
        markets = [market.to_log_space() for market in multi_market_data.markets]
        n_markets = len(markets)
        n_bars = len(markets[0])
        
        # Validate parameters
        if start_index >= n_bars - 1:
            raise ValueError("start_index must be less than n_bars - 1")
        
        perm_index = start_index + 1
        perm_n = n_bars - perm_index
        
        if perm_n <= 0:
            raise ValueError("No bars available for permutation after start_index")
        
        # Determine if we should use GPU for batch operations
        use_gpu = (self.use_gpu and self.gpu_available and cp is not None and
                  self._should_use_gpu_for_permutation(n_permutations, n_bars * n_markets))
        
        # Extract OHLC data and calculate relative movements (once for all permutations)
        OHLC_COLS = ['Open', 'High', 'Low', 'Close']
        
        all_relative_movements = []
        for market in markets:
            log_bars = market.data[OHLC_COLS].values
            
            if use_gpu and cp is not None:
                log_bars = cp.asarray(log_bars)
            
            # Calculate relative movements
            if use_gpu and cp is not None:
                r_o = log_bars[1:, 0] - log_bars[:-1, 3]  # Gap movements
                r_h = log_bars[:, 1] - log_bars[:, 0]     # Intrabar movements
                r_l = log_bars[:, 2] - log_bars[:, 0]
                r_c = log_bars[:, 3] - log_bars[:, 0]
            else:
                r_o = log_bars[1:, 0] - log_bars[:-1, 3]
                r_h = log_bars[:, 1] - log_bars[:, 0]
                r_l = log_bars[:, 2] - log_bars[:, 0]
                r_c = log_bars[:, 3] - log_bars[:, 0]
            
            all_relative_movements.append({
                'open': r_o[perm_index-1:],
                'high': r_h[perm_index:],
                'low': r_l[perm_index:],
                'close': r_c[perm_index:]
            })
        
        # Generate all permutation indices at once
        print(f"   Generating {n_permutations} permutation index sets...")
        
        all_permutations = []
        if use_gpu and cp is not None:
            idx = cp.arange(perm_n)
        else:
            idx = np.arange(perm_n)
        
        if preserve_trend:
            if block_size is None:
                block_size = max(5, int(np.sqrt(perm_n)))
            
            n_blocks = int(np.ceil(perm_n / block_size))
            
            for perm_i in range(n_permutations):
                # Generate block permutation
                if use_gpu and cp is not None:
                    block_indices = cp.random.permutation(n_blocks)
                    intrabar_perm = cp.zeros(perm_n, dtype=int)
                    gap_perm = cp.zeros(perm_n, dtype=int)
                else:
                    block_indices = np.random.permutation(n_blocks)
                    intrabar_perm = np.zeros(perm_n, dtype=int)
                    gap_perm = np.zeros(perm_n, dtype=int)
                
                pos = 0
                for block_idx in block_indices:
                    start_idx = block_idx * block_size
                    end_idx = min(start_idx + block_size, perm_n)
                    block_size_actual = end_idx - start_idx
                    
                    if pos + block_size_actual <= perm_n:
                        if use_gpu and cp is not None:
                            intrabar_perm[pos:pos+block_size_actual] = cp.arange(start_idx, end_idx)
                            gap_perm[pos:pos+block_size_actual] = cp.arange(start_idx, end_idx)
                        else:
                            intrabar_perm[pos:pos+block_size_actual] = np.arange(start_idx, end_idx)
                            gap_perm[pos:pos+block_size_actual] = np.arange(start_idx, end_idx)
                        pos += block_size_actual
                
                all_permutations.append((intrabar_perm, gap_perm))
        else:
            # Generate all random permutations at once
            for perm_i in range(n_permutations):
                if use_gpu and cp is not None:
                    intrabar_perm = cp.random.permutation(idx)
                    gap_perm = cp.random.permutation(idx)
                else:
                    intrabar_perm = np.random.permutation(idx)
                    gap_perm = np.random.permutation(idx)
                all_permutations.append((intrabar_perm, gap_perm))
        
        # Reconstruct all permuted datasets
        print(f"   Reconstructing {n_permutations} permuted datasets...")
        
        batch_results = []
        
        for perm_i, (intrabar_perm, gap_perm) in enumerate(all_permutations):
            if perm_i > 0 and perm_i % 100 == 0:
                print(f"   Batch progress: {perm_i}/{n_permutations} permutations reconstructed")
            
            permuted_markets = []
            
            for market_idx, market in enumerate(markets):
                movements = all_relative_movements[market_idx]
                
                # Start with original data
                permuted_data = market.data.copy()
                log_bars = permuted_data[OHLC_COLS].values
                
                if use_gpu and cp is not None:
                    log_bars = cp.asarray(log_bars)
                
                # Apply permuted movements efficiently
                for i in range(perm_index, n_bars):
                    k = i - perm_index
                    if k < len(movements['open']):
                        log_bars[i, 0] = log_bars[i-1, 3] + movements['open'][gap_perm[k]]
                        log_bars[i, 1] = log_bars[i, 0] + movements['high'][intrabar_perm[k]]
                        log_bars[i, 2] = log_bars[i, 0] + movements['low'][intrabar_perm[k]]
                        log_bars[i, 3] = log_bars[i, 0] + movements['close'][intrabar_perm[k]]
                
                # Convert back to CPU if needed
                if use_gpu and cp is not None:
                    log_bars = cp.asnumpy(log_bars)
                
                # Update DataFrame
                permuted_data[OHLC_COLS] = log_bars
                
                # Create new OHLCData object
                permuted_market = OHLCData(
                    data=permuted_data,
                    symbol=market.symbol,
                    timeframe=market.timeframe,
                    is_log_space=True
                )
                
                permuted_markets.append(permuted_market)
            
            # Create result as MultiMarketOHLC
            batch_results.append(MultiMarketOHLC(permuted_markets))
        
        return batch_results
    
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