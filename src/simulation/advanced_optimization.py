"""
Advanced Optimization for Large-Scale Multiple Testing

This module implements performance optimization techniques for handling
large hypothesis sets efficiently in multiple testing procedures with
GPU acceleration and SciPy integration.
"""

import numpy as np
import cupy as cp
import scipy.stats as stats
from typing import List, Tuple, Optional, Dict, Any, Callable, Iterator, Union
from dataclasses import dataclass
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp
import time


@dataclass
class OptimizationConfig:
    """Configuration for optimization strategies."""
    use_gpu: bool = True
    use_parallel: bool = True
    max_workers: Optional[int] = None
    chunk_size: int = 1000
    memory_limit_gb: float = 8.0
    random_state: Optional[int] = None


@dataclass
class PerformanceMetrics:
    """Performance tracking for optimization methods."""
    computation_time: float
    memory_usage_mb: float
    method_used: str
    device_used: str
    throughput_hypotheses_per_second: float


class GPUAcceleration:
    """
    GPU acceleration for large-scale bootstrap computations using CuPy.
    """
    
    def __init__(self, random_state: Optional[int] = None):
        """Initialize GPU acceleration."""
        self.device = cp.cuda.Device()
        if random_state is not None:
            cp.random.seed(random_state)
    
    def gpu_bootstrap_resampling(
        self,
        data: np.ndarray,
        n_bootstrap: int,
        statistic_func: Callable,
        batch_size: int = 1000
    ) -> np.ndarray:
        """
        Perform GPU-accelerated bootstrap resampling.
        
        Args:
            data: Input data matrix (n_samples x n_hypotheses)
            n_bootstrap: Number of bootstrap samples
            statistic_func: Function to compute test statistic
            batch_size: Batch size for GPU processing
            
        Returns:
            Bootstrap distribution matrix (n_bootstrap x n_hypotheses)
        """
        n_samples, n_hypotheses = data.shape
        
        # Move data to GPU
        gpu_data = cp.asarray(data)
        
        # Process in batches to manage GPU memory
        bootstrap_results = []
        
        for batch_start in range(0, n_bootstrap, batch_size):
            batch_end = min(batch_start + batch_size, n_bootstrap)
            batch_size_actual = batch_end - batch_start
            
            # Generate bootstrap indices on GPU
            bootstrap_indices = cp.random.choice(
                n_samples, size=(batch_size_actual, n_samples), replace=True
            )
            
            # Compute bootstrap statistics
            batch_results = cp.zeros((batch_size_actual, n_hypotheses))
            
            for b in range(batch_size_actual):
                bootstrap_sample = gpu_data[bootstrap_indices[b]]
                for h in range(n_hypotheses):
                    batch_results[b, h] = self._gpu_statistic(
                        bootstrap_sample[:, h], statistic_func
                    )
            
            bootstrap_results.append(batch_results.get())  # Move back to CPU
        
        return np.vstack(bootstrap_results)
    
    def _gpu_statistic(self, gpu_sample: cp.ndarray, statistic_func: Callable) -> float:
        """Compute statistic on GPU."""
        # Common statistics implemented on GPU
        if statistic_func.__name__ == 'mean':
            return float(cp.mean(gpu_sample))
        elif statistic_func.__name__ == 'std':
            return float(cp.std(gpu_sample, ddof=1))
        elif statistic_func.__name__ == 't_statistic':
            mean_val = cp.mean(gpu_sample)
            std_val = cp.std(gpu_sample, ddof=1)
            if std_val > 0:
                return float(mean_val / (std_val / cp.sqrt(len(gpu_sample))))
            return 0.0
        else:
            # Fallback to CPU for custom functions
            return statistic_func(gpu_sample.get())
    
    def gpu_critical_values(
        self,
        bootstrap_distributions: np.ndarray,
        alpha: float,
        alternative: str = 'two-sided'
    ) -> np.ndarray:
        """
        Compute critical values on GPU.
        
        Args:
            bootstrap_distributions: Bootstrap distributions (B x S)
            alpha: Significance level
            alternative: Type of test
            
        Returns:
            Critical values for each hypothesis
        """
        gpu_distributions = cp.asarray(bootstrap_distributions)
        
        if alternative == 'two-sided':
            gpu_distributions = cp.abs(gpu_distributions)
            quantile = 1 - alpha
        elif alternative == 'greater':
            quantile = 1 - alpha
        else:  # 'less'
            quantile = alpha
        
        # Compute quantiles on GPU
        critical_values = cp.quantile(gpu_distributions, quantile, axis=0)
        
        return critical_values.get()


class ParallelBootstrapEngine:
    """
    Parallel bootstrap computation engine for large-scale multiple testing.
    """
    
    def __init__(self, config: OptimizationConfig):
        """Initialize parallel bootstrap engine."""
        self.config = config
        self.max_workers = config.max_workers or max(1, mp.cpu_count() - 1)
        self.gpu_engine = GPUAcceleration(config.random_state) if config.use_gpu else None
        
        if config.random_state is not None:
            np.random.seed(config.random_state)
    
    def parallel_bootstrap_resampling(
        self,
        data: np.ndarray,
        n_bootstrap: int,
        statistic_func: Optional[Callable[[np.ndarray], float]] = None
    ) -> np.ndarray:
        """
        Perform parallel bootstrap resampling.
        
        Args:
            data: Input data matrix (n_samples x n_hypotheses)
            n_bootstrap: Number of bootstrap samples
            statistic_func: Function to compute test statistic
            
        Returns:
            Bootstrap distribution matrix (n_bootstrap x n_hypotheses)
        """
        start_time = time.time()
        n_samples, n_hypotheses = data.shape
        
        # Use GPU if available and beneficial
        if (self.config.use_gpu and self.gpu_engine and 
            n_hypotheses * n_bootstrap > 10000):
            
            if statistic_func is None:
                def default_t_stat(x: np.ndarray) -> float:
                    if len(x) == 0:
                        return 0.0
                    mean_val = np.mean(x)
                    std_val = np.std(x, ddof=1)
                    if std_val > 0:
                        return float(mean_val / (std_val / np.sqrt(len(x))))
                    return 0.0
                statistic_func = default_t_stat
            
            result = self.gpu_engine.gpu_bootstrap_resampling(
                data, n_bootstrap, statistic_func
            )
            device_used = 'gpu'
        elif self.config.use_parallel and n_hypotheses > 100:
            # Use parallel CPU processing
            result = self._parallel_cpu_bootstrap(data, n_bootstrap, statistic_func)
            device_used = 'cpu_parallel'
        else:
            # Sequential processing for small problems
            result = self._sequential_bootstrap(data, n_bootstrap, statistic_func)
            device_used = 'cpu_sequential'
        
        computation_time = time.time() - start_time
        throughput = (n_hypotheses * n_bootstrap) / computation_time
        
        # Store performance metrics
        self.last_metrics = PerformanceMetrics(
            computation_time=computation_time,
            memory_usage_mb=result.nbytes / (1024**2),
            method_used='bootstrap_resampling',
            device_used=device_used,
            throughput_hypotheses_per_second=throughput
        )
        
        return result
    
    def _parallel_cpu_bootstrap(
        self,
        data: np.ndarray,
        n_bootstrap: int,
        statistic_func: Optional[Callable[[np.ndarray], float]]
    ) -> np.ndarray:
        """Parallel CPU bootstrap implementation."""
        n_samples, n_hypotheses = data.shape
        
        # Determine chunk size
        chunk_size = max(1, n_hypotheses // (self.max_workers * 2))
        chunks = [range(i, min(i + chunk_size, n_hypotheses)) 
                 for i in range(0, n_hypotheses, chunk_size)]
        
        # Prepare worker arguments
        worker_args = [
            (data[:, chunk], n_bootstrap, statistic_func, 
             self.config.random_state + i if self.config.random_state else None)
            for i, chunk in enumerate(chunks)
        ]
        
        # Execute in parallel
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            chunk_results = list(executor.map(_bootstrap_worker, worker_args))
        
        return np.concatenate(chunk_results, axis=1)
    
    def _sequential_bootstrap(
        self,
        data: np.ndarray,
        n_bootstrap: int,
        statistic_func: Optional[Callable[[np.ndarray], float]]
    ) -> np.ndarray:
        """Sequential bootstrap implementation."""
        if statistic_func is None:
            def default_t_stat(x: np.ndarray) -> float:
                t_stat = stats.ttest_1samp(x, 0.0)
                return float(t_stat.__getattribute__('statistic'))
            statistic_func = default_t_stat
        
        n_samples, n_hypotheses = data.shape
        bootstrap_results = np.zeros((n_bootstrap, n_hypotheses))
        
        for b in range(n_bootstrap):
            bootstrap_indices = np.random.choice(n_samples, size=n_samples, replace=True)
            bootstrap_sample = data[bootstrap_indices]
            
            for h in range(n_hypotheses):
                bootstrap_results[b, h] = statistic_func(bootstrap_sample[:, h])
        
        return bootstrap_results


class MemoryEfficientCache:
    """
    Memory-efficient caching system for bootstrap results.
    """
    
    def __init__(self, max_cache_size_mb: float = 1000.0):
        """Initialize memory-efficient cache."""
        self.max_cache_size_mb = max_cache_size_mb
        self.cache: Dict[str, np.ndarray] = {}
        self.access_times: Dict[str, float] = {}
        self.current_size_mb = 0.0
    
    def get(self, key: str) -> Optional[np.ndarray]:
        """Get cached result if available."""
        if key in self.cache:
            self.access_times[key] = time.time()
            return self.cache[key]
        return None
    
    def put(self, key: str, data: np.ndarray) -> bool:
        """Store data in cache with LRU eviction."""
        data_size_mb = data.nbytes / (1024**2)
        
        if data_size_mb > self.max_cache_size_mb:
            return False
        
        # Make room if necessary
        while (self.current_size_mb + data_size_mb > self.max_cache_size_mb and 
               len(self.cache) > 0):
            self._evict_lru()
        
        # Store data
        self.cache[key] = data.copy()
        self.access_times[key] = time.time()
        self.current_size_mb += data_size_mb
        
        return True
    
    def _evict_lru(self):
        """Evict least recently used item."""
        if not self.access_times:
            return
        
        lru_key = min(self.access_times.keys(), key=lambda k: self.access_times[k])
        
        if lru_key in self.cache:
            data_size_mb = self.cache[lru_key].nbytes / (1024**2)
            self.current_size_mb -= data_size_mb
            del self.cache[lru_key]
        
        del self.access_times[lru_key]
    
    def clear(self):
        """Clear all cached data."""
        self.cache.clear()
        self.access_times.clear()
        self.current_size_mb = 0.0


def _bootstrap_worker(args: Tuple) -> np.ndarray:
    """Worker function for parallel bootstrap computation."""
    data_chunk, n_bootstrap, statistic_func, random_state = args
    
    if random_state is not None:
        np.random.seed(random_state)
    
    if statistic_func is None:
        def default_t_stat(x: np.ndarray) -> float:
            t_stat = stats.ttest_1samp(x, 0.0)
            return float(t_stat.__getattribute__('statistic'))
        statistic_func = default_t_stat
    
    n_samples, n_hypotheses_chunk = data_chunk.shape
    bootstrap_results = np.zeros((n_bootstrap, n_hypotheses_chunk))
    
    for b in range(n_bootstrap):
        bootstrap_indices = np.random.choice(n_samples, size=n_samples, replace=True)
        bootstrap_sample = data_chunk[bootstrap_indices]
        
        for h in range(n_hypotheses_chunk):
            bootstrap_results[b, h] = statistic_func(bootstrap_sample[:, h])
    
    return bootstrap_results


def estimate_computational_complexity(
    n_hypotheses: int,
    n_bootstrap: int,
    method: str = 'romano_wolf'
) -> Dict[str, float]:
    """
    Estimate computational complexity for different methods.
    
    Args:
        n_hypotheses: Number of hypotheses
        n_bootstrap: Number of bootstrap samples
        method: Testing method
        
    Returns:
        Dictionary with complexity estimates
    """
    # Base computational cost (operations)
    base_cost = n_hypotheses * n_bootstrap
    
    if method == 'romano_wolf':
        # Romano-Wolf requires sorting and step-down procedure
        complexity_factor = 1.5
        memory_factor = 2.0  # Stores bootstrap distributions
    elif method == 'fdr_bh':
        # FDR is more efficient
        complexity_factor = 0.8
        memory_factor = 1.0
    else:
        complexity_factor = 1.0
        memory_factor = 1.0
    
    estimated_time_seconds = (base_cost * complexity_factor) / 1e6  # Rough estimate
    estimated_memory_mb = (n_hypotheses * n_bootstrap * 8 * memory_factor) / (1024**2)
    
    return {
        'estimated_time_seconds': estimated_time_seconds,
        'estimated_memory_mb': estimated_memory_mb,
        'complexity_factor': complexity_factor,
        'base_operations': base_cost
    }


def auto_optimize_config(
    n_hypotheses: int,
    n_bootstrap: int,
    available_memory_gb: float = 8.0
) -> OptimizationConfig:
    """
    Automatically determine optimal configuration.
    
    Args:
        n_hypotheses: Number of hypotheses
        n_bootstrap: Number of bootstrap samples
        available_memory_gb: Available memory in GB
        
    Returns:
        Optimized configuration
    """
    # Estimate memory requirements
    estimated_memory_gb = (n_hypotheses * n_bootstrap * 8) / (1024**3)
    
    # Determine if GPU acceleration is beneficial
    use_gpu = (n_hypotheses * n_bootstrap > 10000 and 
               estimated_memory_gb < available_memory_gb * 0.8)
    
    # Determine if parallel processing is beneficial
    use_parallel = n_hypotheses > 100
    
    # Set chunk size based on memory constraints
    max_chunk_size = int(available_memory_gb * 1024**3 / (n_bootstrap * 8))
    chunk_size = min(1000, max_chunk_size, n_hypotheses)
    
    return OptimizationConfig(
        use_gpu=use_gpu,
        use_parallel=use_parallel,
        chunk_size=chunk_size,
        memory_limit_gb=available_memory_gb,
        max_workers=mp.cpu_count() - 1
    ) 