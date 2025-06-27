"""
Advanced Optimization for Large-Scale Multiple Testing

This module implements performance optimization techniques for handling
large hypothesis sets efficiently in multiple testing procedures.

Features:
1. Parallel processing for bootstrap computations
2. Memory-efficient streaming algorithms
3. Approximate methods for extremely large hypothesis sets
4. Cache-aware implementations
5. GPU acceleration (when available)
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Callable, Iterator
from dataclasses import dataclass
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp
from functools import partial
import time
import gc


@dataclass
class OptimizationConfig:
    """Configuration for optimization strategies."""
    use_parallel: bool = True
    max_workers: Optional[int] = None
    chunk_size: int = 1000
    memory_limit_gb: float = 8.0
    use_approximation: bool = False
    approximation_threshold: int = 10000
    cache_size: int = 1000
    enable_gpu: bool = False
    random_state: Optional[int] = None


@dataclass
class PerformanceMetrics:
    """Performance tracking for optimization methods."""
    computation_time: float
    memory_usage_mb: float
    cache_hit_rate: float
    approximation_error: Optional[float]
    method_used: str
    scaling_factor: float  # Time/memory scaling with hypothesis count


class ParallelBootstrapEngine:
    """
    Parallel bootstrap computation engine for large-scale multiple testing.
    
    Uses multiprocessing and chunking strategies to efficiently handle
    bootstrap computations for thousands of hypotheses.
    """
    
    def __init__(self, config: OptimizationConfig):
        """Initialize parallel bootstrap engine."""
        self.config = config
        self.max_workers = config.max_workers or max(1, mp.cpu_count() - 1)
        
        # Set up random state for reproducibility across workers
        if config.random_state is not None:
            np.random.seed(config.random_state)
    
    def parallel_bootstrap_resampling(
        self,
        data: np.ndarray,
        n_bootstrap: int,
        statistic_func: Callable,
        correlation_matrix: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Perform parallel bootstrap resampling for multiple hypotheses.
        
        Args:
            data: Input data matrix (n_samples x n_hypotheses)
            n_bootstrap: Number of bootstrap samples
            statistic_func: Function to compute test statistic
            correlation_matrix: Optional correlation structure
            
        Returns:
            Bootstrap distribution matrix (n_bootstrap x n_hypotheses)
        """
        start_time = time.time()
        n_samples, n_hypotheses = data.shape
        
        # Check if approximation should be used
        if (self.config.use_approximation and 
            n_hypotheses > self.config.approximation_threshold):
            return self._approximate_bootstrap_resampling(
                data, n_bootstrap, statistic_func, correlation_matrix
            )
        
        # Determine optimal chunking strategy
        chunk_size = self._determine_chunk_size(n_hypotheses, n_bootstrap)
        chunks = self._create_chunks(range(n_hypotheses), chunk_size)
        
        # Prepare arguments for parallel processing
        worker_args = [
            (data[:, chunk], n_bootstrap, statistic_func, correlation_matrix, 
             self.config.random_state + i if self.config.random_state else None)
            for i, chunk in enumerate(chunks)
        ]
        
        if self.config.use_parallel and len(chunks) > 1:
            # Parallel execution
            with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
                chunk_results = list(executor.map(
                    _bootstrap_worker_function, worker_args
                ))
        else:
            # Sequential execution for small problems
            chunk_results = [_bootstrap_worker_function(args) for args in worker_args]
        
        # Combine results
        bootstrap_matrix = np.concatenate(chunk_results, axis=1)
        
        computation_time = time.time() - start_time
        self._update_performance_metrics(computation_time, n_hypotheses, n_bootstrap)
        
        return bootstrap_matrix
    
    def _determine_chunk_size(self, n_hypotheses: int, n_bootstrap: int) -> int:
        """Determine optimal chunk size based on memory constraints."""
        # Estimate memory per chunk (in MB)
        bytes_per_float = 8  # float64
        memory_per_chunk = self.config.chunk_size * n_bootstrap * bytes_per_float / (1024**2)
        
        # Adjust chunk size if it exceeds memory limit
        max_chunk_size = int(
            self.config.memory_limit_gb * 1024 * 1024 * 1024 / 
            (n_bootstrap * bytes_per_float)
        )
        
        return min(self.config.chunk_size, max_chunk_size, n_hypotheses)
    
    def _create_chunks(self, items: range, chunk_size: int) -> List[List[int]]:
        """Create chunks for parallel processing."""
        return [list(items[i:i + chunk_size]) for i in range(0, len(items), chunk_size)]
    
    def _approximate_bootstrap_resampling(
        self,
        data: np.ndarray,
        n_bootstrap: int,
        statistic_func: Callable,
        correlation_matrix: Optional[np.ndarray]
    ) -> np.ndarray:
        """Use approximation methods for very large hypothesis sets."""
        n_samples, n_hypotheses = data.shape
        
        # Use random sampling of hypotheses for approximation
        sample_size = min(self.config.approximation_threshold, n_hypotheses)
        sampled_indices = np.random.choice(
            n_hypotheses, size=sample_size, replace=False
        )
        
        # Compute bootstrap for sampled hypotheses
        sampled_data = data[:, sampled_indices]
        sampled_bootstrap = self.parallel_bootstrap_resampling(
            sampled_data, n_bootstrap, statistic_func, None
        )
        
        # Extrapolate to full hypothesis set using covariance structure
        full_bootstrap = self._extrapolate_bootstrap_results(
            sampled_bootstrap, sampled_indices, n_hypotheses, correlation_matrix
        )
        
        return full_bootstrap
    
    def _extrapolate_bootstrap_results(
        self,
        sampled_bootstrap: np.ndarray,
        sampled_indices: np.ndarray,
        n_hypotheses: int,
        correlation_matrix: Optional[np.ndarray]
    ) -> np.ndarray:
        """Extrapolate bootstrap results to unsampled hypotheses."""
        n_bootstrap = sampled_bootstrap.shape[0]
        full_bootstrap = np.zeros((n_bootstrap, n_hypotheses))
        
        # Copy sampled results
        full_bootstrap[:, sampled_indices] = sampled_bootstrap
        
        # For unsampled hypotheses, use correlation-based interpolation
        unsampled_indices = np.setdiff1d(np.arange(n_hypotheses), sampled_indices)
        
        if correlation_matrix is not None and len(unsampled_indices) > 0:
            for idx in unsampled_indices:
                # Find most correlated sampled hypothesis
                correlations = correlation_matrix[idx, sampled_indices]
                best_match_idx = sampled_indices[np.argmax(np.abs(correlations))]
                
                # Use correlation-weighted interpolation
                correlation_weight = correlations[np.argmax(np.abs(correlations))]
                noise_factor = np.sqrt(1 - correlation_weight**2)
                
                full_bootstrap[:, idx] = (
                    correlation_weight * full_bootstrap[:, best_match_idx] +
                    noise_factor * np.random.normal(0, 1, n_bootstrap)
                )
        else:
            # Fallback: use random sampling from observed distribution
            for idx in unsampled_indices:
                random_source = np.random.choice(sampled_indices)
                full_bootstrap[:, idx] = full_bootstrap[:, random_source]
        
        return full_bootstrap
    
    def _update_performance_metrics(
        self, 
        computation_time: float, 
        n_hypotheses: int, 
        n_bootstrap: int
    ):
        """Update performance tracking metrics."""
        # This would store metrics for analysis and optimization tuning
        pass


class StreamingMultipleTesting:
    """
    Streaming algorithms for online multiple testing scenarios.
    
    Handles hypothesis testing in streaming fashion where p-values
    arrive sequentially and decisions must be made online.
    """
    
    def __init__(self, config: OptimizationConfig):
        """Initialize streaming multiple testing engine."""
        self.config = config
        self.processed_count = 0
        self.rejected_count = 0
        self.running_fdr_estimate = 0.0
        
        # Online statistics
        self.alpha_spent = 0.0
        self.wealth_process = 1.0  # For alpha-investing
        self.pi0_estimate = 0.5
        
        # Circular buffer for recent p-values (memory efficiency)
        self.recent_p_values = np.zeros(config.cache_size)
        self.buffer_position = 0
    
    def online_fdr_control(
        self,
        p_value_stream: Iterator[float],
        alpha: float = 0.05,
        method: str = 'alpha_investing'
    ) -> Iterator[Tuple[bool, Dict[str, float]]]:
        """
        Perform online FDR control for streaming p-values.
        
        Args:
            p_value_stream: Iterator yielding p-values
            alpha: Target FDR level
            method: 'alpha_investing', 'lord', or 'addis'
            
        Yields:
            Tuple of (reject_decision, statistics_dict)
        """
        for p_value in p_value_stream:
            # Update running statistics
            self._update_running_statistics(p_value)
            
            # Make rejection decision based on method
            if method == 'alpha_investing':
                reject, stats = self._alpha_investing_decision(p_value, alpha)
            elif method == 'lord':
                reject, stats = self._lord_decision(p_value, alpha)
            elif method == 'addis':
                reject, stats = self._addis_decision(p_value, alpha)
            else:
                raise ValueError(f"Unknown streaming method: {method}")
            
            # Update counters
            self.processed_count += 1
            if reject:
                self.rejected_count += 1
            
            # Update FDR estimate
            self._update_fdr_estimate()
            
            stats.update({
                'processed_count': self.processed_count,
                'rejected_count': self.rejected_count,
                'current_fdr_estimate': self.running_fdr_estimate,
                'alpha_spent': self.alpha_spent
            })
            
            yield reject, stats
    
    def _update_running_statistics(self, p_value: float):
        """Update running statistics with new p-value."""
        # Add to circular buffer
        self.recent_p_values[self.buffer_position] = p_value
        self.buffer_position = (self.buffer_position + 1) % self.config.cache_size
        
        # Update pi0 estimate using recent p-values
        if self.processed_count >= 20:  # Minimum sample size
            recent_size = min(self.processed_count, self.config.cache_size)
            recent_values = self.recent_p_values[:recent_size]
            self.pi0_estimate = self._estimate_pi0_online(recent_values)
    
    def _estimate_pi0_online(self, recent_p_values: np.ndarray) -> float:
        """Online estimation of proportion of null hypotheses."""
        # Simple Storey's method adaptation for streaming
        lambda_threshold = 0.5
        proportion_above = np.mean(recent_p_values > lambda_threshold)
        pi0_estimate = proportion_above / (1 - lambda_threshold)
        return min(1.0, float(pi0_estimate))
    
    def _alpha_investing_decision(
        self, 
        p_value: float, 
        alpha: float
    ) -> Tuple[bool, Dict[str, float]]:
        """Alpha-investing procedure for online FDR control."""
        # Alpha-investing: start with budget, earn on rejections
        if self.processed_count == 0:
            alpha_i = alpha / 2  # Initial investment
        else:
            # Earn alpha/2 for each previous rejection
            alpha_i = alpha / (2 * max(1, self.processed_count))
        
        # Decision rule
        reject = p_value <= alpha_i
        
        if reject:
            self.wealth_process += alpha / 2
            self.alpha_spent += alpha_i
        else:
            self.alpha_spent += alpha_i
        
        stats = {
            'alpha_threshold': alpha_i,
            'wealth_process': self.wealth_process,
            'method': 'alpha_investing'
        }
        
        return reject, stats
    
    def _lord_decision(
        self, 
        p_value: float, 
        alpha: float
    ) -> Tuple[bool, Dict[str, float]]:
        """LORD procedure for online FDR control."""
        # LORD (Levels based On Recent Discovery)
        if self.processed_count == 0:
            alpha_i = alpha * 0.5  # Conservative start
        else:
            # Base threshold on recent discoveries
            recent_discoveries = max(1, self.rejected_count)
            alpha_i = alpha * recent_discoveries / (2 * self.processed_count)
        
        reject = p_value <= alpha_i
        
        stats = {
            'alpha_threshold': alpha_i,
            'recent_discoveries': self.rejected_count,
            'method': 'lord'
        }
        
        return reject, stats
    
    def _addis_decision(
        self, 
        p_value: float, 
        alpha: float
    ) -> Tuple[bool, Dict[str, float]]:
        """ADDIS procedure for online FDR control."""
        # ADDIS (ADaptive DIscarding of conservative nulls Sequentially)
        # Adaptive threshold based on estimated pi0
        adaptive_alpha = alpha * self.pi0_estimate
        
        # Time-uniform threshold
        if self.processed_count > 0:
            alpha_i = adaptive_alpha / self.processed_count
        else:
            alpha_i = adaptive_alpha
        
        reject = p_value <= alpha_i
        
        stats = {
            'alpha_threshold': alpha_i,
            'adaptive_alpha': adaptive_alpha,
            'pi0_estimate': self.pi0_estimate,
            'method': 'addis'
        }
        
        return reject, stats
    
    def _update_fdr_estimate(self):
        """Update running FDR estimate."""
        if self.rejected_count > 0:
            # Simple FDR estimate: expected false discoveries / total discoveries
            expected_false_discoveries = self.alpha_spent
            self.running_fdr_estimate = expected_false_discoveries / self.rejected_count
        else:
            self.running_fdr_estimate = 0.0


class MemoryEfficientCache:
    """
    Memory-efficient caching system for bootstrap results and critical values.
    
    Uses LRU eviction and compression to handle large-scale computations
    within memory constraints.
    """
    
    def __init__(self, max_cache_size_mb: float = 1000.0):
        """Initialize memory-efficient cache."""
        self.max_cache_size_mb = max_cache_size_mb
        self.cache: Dict[str, Tuple[np.ndarray, float]] = {}  # (data, timestamp)
        self.access_times: Dict[str, float] = {}
        self.current_size_mb = 0.0
    
    def get(self, key: str) -> Optional[np.ndarray]:
        """Get cached result if available."""
        if key in self.cache:
            data, _ = self.cache[key]
            self.access_times[key] = time.time()
            return data
        return None
    
    def put(self, key: str, data: np.ndarray) -> bool:
        """Store data in cache with LRU eviction."""
        # Estimate data size
        data_size_mb = data.nbytes / (1024**2)
        
        # Check if data fits
        if data_size_mb > self.max_cache_size_mb:
            return False  # Too large to cache
        
        # Make room if necessary
        while (self.current_size_mb + data_size_mb > self.max_cache_size_mb and 
               len(self.cache) > 0):
            self._evict_lru()
        
        # Store data
        current_time = time.time()
        self.cache[key] = (data.copy(), current_time)
        self.access_times[key] = current_time
        self.current_size_mb += data_size_mb
        
        return True
    
    def _evict_lru(self):
        """Evict least recently used item."""
        if not self.access_times:
            return
        
        # Find least recently used key
        lru_key = min(self.access_times.keys(), key=lambda k: self.access_times[k])
        
        # Remove from cache
        if lru_key in self.cache:
            data, _ = self.cache[lru_key]
            data_size_mb = data.nbytes / (1024**2)
            self.current_size_mb -= data_size_mb
            del self.cache[lru_key]
        
        del self.access_times[lru_key]
    
    def clear(self):
        """Clear all cached data."""
        self.cache.clear()
        self.access_times.clear()
        self.current_size_mb = 0.0
        gc.collect()  # Force garbage collection


def _bootstrap_worker_function(args: Tuple) -> np.ndarray:
    """Worker function for parallel bootstrap computation."""
    data_chunk, n_bootstrap, statistic_func, correlation_matrix, random_state = args
    
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples, n_hypotheses_chunk = data_chunk.shape
    bootstrap_results = np.zeros((n_bootstrap, n_hypotheses_chunk))
    
    for b in range(n_bootstrap):
        # Bootstrap resample
        bootstrap_indices = np.random.choice(n_samples, size=n_samples, replace=True)
        bootstrap_sample = data_chunk[bootstrap_indices]
        
        # Compute test statistics for this bootstrap sample
        for h in range(n_hypotheses_chunk):
            bootstrap_results[b, h] = statistic_func(bootstrap_sample[:, h])
    
    return bootstrap_results


class GPUAcceleration:
    """
    GPU acceleration for large-scale bootstrap computations.
    
    Uses CuPy (when available) for GPU-accelerated numpy operations
    in bootstrap resampling and critical value computation.
    """
    
    def __init__(self):
        """Initialize GPU acceleration if available."""
        self.gpu_available = False
        self.cp = None
        
        try:
            import cupy as cp  # type: ignore
            self.cp = cp
            self.gpu_available = True
        except ImportError:
            warnings.warn(
                "CuPy not available, falling back to CPU computation",
                UserWarning
            )
    
    def gpu_bootstrap_resampling(
        self,
        data: np.ndarray,
        n_bootstrap: int,
        batch_size: int = 1000
    ) -> np.ndarray:
        """Perform bootstrap resampling on GPU."""
        if not self.gpu_available or self.cp is None:
            raise RuntimeError("GPU acceleration not available")
        
        n_samples, n_hypotheses = data.shape
        
        # Transfer data to GPU
        gpu_data = self.cp.asarray(data)
        
        # Compute bootstrap in batches to manage GPU memory
        all_results = []
        
        for batch_start in range(0, n_bootstrap, batch_size):
            batch_end = min(batch_start + batch_size, n_bootstrap)
            batch_size_actual = batch_end - batch_start
            
            # Generate bootstrap indices on GPU
            bootstrap_indices = self.cp.random.choice(
                n_samples, size=(batch_size_actual, n_samples), replace=True
            )
            
            # Perform bootstrap resampling
            batch_results = []
            for b in range(batch_size_actual):
                resampled_data = gpu_data[bootstrap_indices[b]]
                # Compute test statistics (example: mean)
                batch_results.append(self.cp.mean(resampled_data, axis=0))
            
            # Transfer batch results back to CPU
            batch_results_cpu = self.cp.asnumpy(self.cp.stack(batch_results))
            all_results.append(batch_results_cpu)
        
        return np.concatenate(all_results, axis=0)
    
    def is_available(self) -> bool:
        """Check if GPU acceleration is available."""
        return self.gpu_available


# Performance optimization utilities
def estimate_computational_complexity(
    n_hypotheses: int,
    n_bootstrap: int,
    method: str = 'romano_wolf'
) -> Dict[str, float]:
    """Estimate computational complexity for different methods."""
    base_complexity = {
        'romano_wolf': n_hypotheses * n_bootstrap,
        'westfall_young': n_hypotheses**2 * n_bootstrap,
        'adaptive_fdr': n_hypotheses * np.log(n_hypotheses),
        'bayesian': n_hypotheses * 1000  # MCMC iterations
    }
    
    # Estimate runtime in seconds (rough approximation)
    operations_per_second = 1e6  # Typical CPU performance
    estimated_runtime = base_complexity.get(method, n_hypotheses) / operations_per_second
    
    # Estimate memory usage in MB
    bytes_per_float = 8
    estimated_memory = (
        n_hypotheses * n_bootstrap * bytes_per_float / (1024**2)
    )
    
    return {
        'estimated_runtime_seconds': estimated_runtime,
        'estimated_memory_mb': estimated_memory,
        'complexity_score': base_complexity.get(method, n_hypotheses),
        'recommended_parallel': n_hypotheses > 1000,
        'recommended_approximation': n_hypotheses > 10000
    }


def auto_optimize_config(
    n_hypotheses: int,
    n_bootstrap: int,
    available_memory_gb: float = 8.0
) -> OptimizationConfig:
    """Automatically configure optimization settings based on problem size."""
    config = OptimizationConfig()
    
    # Determine if parallel processing is beneficial
    config.use_parallel = n_hypotheses > 100
    
    # Set chunk size based on memory constraints
    bytes_per_hypothesis = n_bootstrap * 8  # float64
    max_hypotheses_per_chunk = int(
        available_memory_gb * 1024**3 / (4 * bytes_per_hypothesis)  # Keep some margin
    )
    config.chunk_size = min(1000, max_hypotheses_per_chunk, n_hypotheses)
    
    # Enable approximation for very large problems
    config.use_approximation = n_hypotheses > 10000
    config.approximation_threshold = min(5000, n_hypotheses // 2)
    
    # Set memory limit
    config.memory_limit_gb = available_memory_gb * 0.8  # Conservative usage
    
    return config 