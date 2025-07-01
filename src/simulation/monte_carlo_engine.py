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
from ..preprocessing import OHLCData

# Try to import CuPy for GPU acceleration
try:
    import cupy as cp
except ImportError:
    cp = None

# Import simulation module components
from .bootstrap_engine import BootstrapResult
from .autocorr_detection import AutocorrelationDetector
from .confidence_intervals import ConfidenceIntervals
from .statistical_tests import StatisticalTests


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
    Simplified Monte Carlo engine for trading strategy permutation testing.
    
    Provides efficient OHLC bar permutation with:
    - Direct OHLCData integration for optimal performance
    - GPU-accelerated batch permutation generation
    - Simplified API without complex MultiMarketOHLC overhead
    - Efficient relative movement calculation reuse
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
        
        Args:
            n_permutations: Number of permutations
            data_size: Size of data being permuted
            
        Returns:
            True if GPU should be used, False otherwise
        """
        # GPU is now efficient for batch operations with the new architecture
        return (self.gpu_available and cp is not None and 
                n_permutations >= 100 and data_size >= 100)
    
    def generate_permutation_batch(
        self,
        ohlc_data: 'OHLCData',
        n_permutations: int,
        preserve_trend: bool = False,
        block_size: Optional[int] = None,
        start_index: int = 0,
        seed: Optional[int] = None
    ) -> List['OHLCData']:
        """
        Generate multiple OHLC permutations efficiently using batch operations.
        
        NEW SIMPLIFIED APPROACH:
        1. Calculate relative movements once using OHLCData.compute_relative_movements()
        2. Generate all permutation indices at once (GPU friendly!)
        3. Apply all permutations in vectorized batch operations
        4. Return list of permuted OHLCData objects
        
        Args:
            ohlc_data: OHLCData object to permute
            n_permutations: Number of permutations to generate
            preserve_trend: Whether to use block permutation for trend preservation
            block_size: Block size for trend-preserving permutation (auto if None)
            start_index: Index to start permutation from
            seed: Random seed for reproducibility
            
        Returns:
            List of permuted OHLCData objects
        """
        if seed is not None:
            np.random.seed(seed)
            if self.gpu_available and cp is not None:
                cp.random.seed(seed)
        
        # Step 1: Calculate relative movements once (MAJOR OPTIMIZATION!)
        movements = ohlc_data.compute_relative_movements(start_index=start_index)
        n_movements = len(movements['high'])
        
        if n_movements == 0:
            raise ValueError("No movements available for permutation")
        
        print(f"   Calculated relative movements once: {n_movements} bars to permute")
        
        # Step 2: Determine if we should use GPU for batch operations
        use_gpu = self._should_use_gpu_for_permutation(n_permutations, n_movements)
        device_name = 'gpu' if use_gpu else 'cpu'
        print(f"   Using {device_name} for batch permutation generation")
        
        # Step 3: Generate all permutation indices at once (VECTORIZED!)
        if preserve_trend:
            if block_size is None:
                block_size = max(5, int(np.sqrt(n_movements)))
            
            all_indices = self._generate_block_permutation_indices(
                n_movements, n_permutations, block_size, use_gpu
            )
        else:
            all_indices = self._generate_random_permutation_indices(
                n_movements, n_permutations, use_gpu
            )
        
        print(f"   Generated {n_permutations} permutation index sets")
        
        # Step 4: Apply all permutations in batch (VECTORIZED RECONSTRUCTION!)
        return self._apply_permutation_batch(
            ohlc_data, movements, all_indices, start_index, use_gpu
        )
    
    def _generate_random_permutation_indices(
        self, 
        n_movements: int, 
        n_permutations: int, 
        use_gpu: bool
    ) -> np.ndarray:
        """Generate random permutation indices for all permutations at once."""
        if use_gpu and cp is not None:
            # GPU: Generate all permutations simultaneously
            indices = cp.random.rand(n_permutations, n_movements).argsort(axis=1)
            return cp.asnumpy(indices)
        else:
            # CPU: Generate all permutations
            indices = np.zeros((n_permutations, n_movements), dtype=int)
            for i in range(n_permutations):
                indices[i] = np.random.permutation(n_movements)
            return indices
    
    def _generate_block_permutation_indices(
        self, 
        n_movements: int, 
        n_permutations: int, 
        block_size: int, 
        use_gpu: bool
    ) -> np.ndarray:
        """Generate block permutation indices for trend preservation."""
        n_blocks = int(np.ceil(n_movements / block_size))
        indices = np.zeros((n_permutations, n_movements), dtype=int)
        
        for perm_i in range(n_permutations):
            if use_gpu and cp is not None:
                block_order = cp.random.permutation(n_blocks)
                block_order = cp.asnumpy(block_order)
            else:
                block_order = np.random.permutation(n_blocks)
            
            # Reconstruct indices from block order
            pos = 0
            for block_idx in block_order:
                start_idx = block_idx * block_size
                end_idx = min(start_idx + block_size, n_movements)
                block_length = end_idx - start_idx
                
                if pos + block_length <= n_movements:
                    indices[perm_i, pos:pos+block_length] = np.arange(start_idx, end_idx)
                    pos += block_length
        
        return indices
    
    def _apply_permutation_batch(
        self,
        ohlc_data: 'OHLCData',
        movements: dict,
        all_indices: np.ndarray,
        start_index: int,
        use_gpu: bool
    ) -> List['OHLCData']:
        """Apply all permutations in an efficient batch operation."""
        n_permutations = len(all_indices)
        n_bars = len(ohlc_data)
        perm_index = start_index + 1
        
        print(f"   Applying {n_permutations} permutations in batch...")
        
        # Get original OHLC data in log space for reconstruction
        if not ohlc_data.is_log_space:
            log_data = ohlc_data.to_log_space()
        else:
            log_data = ohlc_data
        
        original_bars = log_data.data[log_data._OHLC_COLS].values
        
        # Move to GPU if beneficial
        if use_gpu and cp is not None:
            original_bars = cp.asarray(original_bars)
            movements_gpu = {k: cp.asarray(v) for k, v in movements.items()}
            all_indices_gpu = cp.asarray(all_indices)
        else:
            movements_gpu = movements
            all_indices_gpu = all_indices
        
        permuted_datasets = []
        
        # Process in batches to manage memory
        batch_size = min(100, n_permutations)
        for batch_start in range(0, n_permutations, batch_size):
            batch_end = min(batch_start + batch_size, n_permutations)
            batch_indices = all_indices_gpu[batch_start:batch_end]
            
            # Vectorized reconstruction for this batch
            for i, perm_indices in enumerate(batch_indices):
                # Create new bars array
                if use_gpu and cp is not None:
                    new_bars = original_bars.copy()
                else:
                    new_bars = original_bars.copy()
                
                # Apply permuted movements vectorized
                for bar_idx in range(perm_index, n_bars):
                    movement_idx = bar_idx - perm_index
                    if movement_idx < len(perm_indices):
                        perm_movement_idx = perm_indices[movement_idx]
                        
                        # Reconstruct bar using permuted movements
                        new_bars[bar_idx, 0] = new_bars[bar_idx-1, 3] + movements_gpu['gap'][perm_movement_idx]  # Open
                        new_bars[bar_idx, 1] = new_bars[bar_idx, 0] + movements_gpu['high'][perm_movement_idx]   # High
                        new_bars[bar_idx, 2] = new_bars[bar_idx, 0] + movements_gpu['low'][perm_movement_idx]    # Low
                        new_bars[bar_idx, 3] = new_bars[bar_idx, 0] + movements_gpu['close'][perm_movement_idx]  # Close
                
                # Convert back to CPU if needed
                if use_gpu and cp is not None:
                    new_bars = cp.asnumpy(new_bars)
                
                # Create new DataFrame with permuted data
                new_data = log_data.data.copy()
                new_data[log_data._OHLC_COLS] = new_bars
                
                # Create new OHLCData object (in log space)
                permuted_ohlc = OHLCData(
                    data=new_data,
                    symbol=ohlc_data.symbol,
                    timeframe=ohlc_data.timeframe,
                    is_log_space=True
                )
                
                permuted_datasets.append(permuted_ohlc)
            
            if batch_end % 50 == 0:
                print(f"   Batch progress: {batch_end}/{n_permutations} permutations completed")
        
        return permuted_datasets
    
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