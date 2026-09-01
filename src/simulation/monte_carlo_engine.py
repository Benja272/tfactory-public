"""
Monte Carlo Engine for Trading Strategy Validation

This module provides Monte Carlo permutation testing specifically designed for
trading strategies, handling OHLC bar permutation and strategy re-optimization.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from ..logger_instance import validation_logger
from ..preprocessing import OHLCData
from .autocorr_detection import AutocorrelationDetector, AutocorrLadderDecision, AutocorrTier

# Import simulation module components
from .bootstrap_engine import BootstrapResult
from .confidence_intervals import ConfidenceIntervals
from .gpu_backend import cp, gpu_device_available
from .statistical_tests import StatisticalTests

# D3 cache-token registration (Judgment Day P3 round 1+2, Judge B CRITICAL).
# See the matching note in `autocorr_detection.py` for the full,
# empirically-proven explanation: a single `try/except ImportError` fails
# deterministically once on a "simulation-first" order and is never retried
# (Python doesn't re-run an already-imported module's code) — an IMMEDIATE
# retry inside the except succeeds instead, because the failing attempt's own
# nested execution already left `..core.cache.algo_registry` importable
# before failing later at `.tester`. Also called from `src/core/tester.py`'s
# module scope (manifest extension granted) as a secondary reinforcement.


def ensure_gap_permutation_token_registered() -> None:
    """Idempotently register this module's P3 cache token (`gap_permutation`).
    Retries once immediately on `ImportError` — see the module note above.

    Bumped v1 -> v2 (P9, WS.P3-W3): `preserve_trend`'s default block length
    now routes through `AutocorrelationDetector.optimal_block_length` (DG9)
    instead of the ad-hoc `max(5, sqrt(n_movements))` heuristic. A cached
    `preserve_trend=True` null generated with the old heuristic used a
    different, generally SMALLER block size for the same input, so it is not
    interchangeable with output produced under this change.
    """
    try:
        from ..core.cache.algo_registry import register_algo_token
    except ImportError:
        from ..core.cache.algo_registry import register_algo_token  # retry: see module note

    register_algo_token("gap_permutation", "v2")


# NOTE (import-cycle fix, 2026-08-25): the module-scope call to ensure_gap_permutation_token_registered()
# moved to src/simulation/__init__.py (after every submodule has loaded). Calling it here
# imported src.core mid-module, and src/core/tester.py re-entered the still-partial
# src.simulation package — the swallowed ImportError left orphaned src.core.* entries in
# sys.modules and later imports of src.visualization failed with KeyError: 'src.core'.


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
        method_used: Permutation method used ('full_shuffle', 'block', 'trend_preserving')
        n_permutations: Number of permutations performed
        failed_permutations: Number of failed permutations
        computation_device: Device used for computation ('cpu' or 'gpu')

    P9/WS.P4a-W1b (2026-09-01): `autocorrelation` was retired. It had no
    producer anywhere in production code — nothing ever constructs a
    `MonteCarloResult` (Layer 4 consumes `generate_permutation_batch`'s
    `List[OHLCData]` directly and records the DG8 ladder decision typed on
    `WindowNullResult` instead). A field with no producer and no consumer is
    not evidence of anything; carrying it forward would only invite a future
    reader to assume it is populated.
    """

    statistic: float
    p_value: float
    confidence_interval: Tuple[float, float]
    effect_size: float
    statistical_power: float
    permutation_distribution: np.ndarray
    method_used: str
    n_permutations: int = 0
    failed_permutations: int = 0
    computation_device: str = "cpu"


class MonteCarloEngine:
    """
    Simplified Monte Carlo engine for trading strategy permutation testing.

    Provides efficient OHLC bar permutation with:
    - Direct OHLCData integration for optimal performance
    - GPU-accelerated batch permutation generation
    - Simplified API without complex MultiMarketOHLC overhead
    - Efficient relative movement calculation reuse
    """

    def __init__(
        self,
        use_gpu: bool = True,
        autocorr_threshold: float = 0.1,
        confidence_level: float = 0.95,
        random_state: Optional[int] = None,
    ):
        """
        Initialize the Monte Carlo engine.

        Args:
            use_gpu: Whether to enable GPU acceleration
            autocorr_threshold: Threshold for switching to block permutation
            confidence_level: Default confidence level for intervals
            random_state: Random seed for reproducibility
        """
        self.autocorr_threshold = autocorr_threshold
        self.confidence_level = confidence_level
        self.random_state = random_state

        # Resolve the actual compute device: GPU only if requested AND cupy + a real
        # CUDA device are present. Otherwise everything runs on CPU (numpy).
        self.gpu_available = use_gpu and gpu_device_available()
        self.use_gpu = self.gpu_available
        if self.gpu_available:
            self.device = cp.cuda.Device()

        # Set random seeds
        if random_state is not None:
            np.random.seed(random_state)
            if self.gpu_available:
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
        return self.gpu_available and n_permutations >= 100 and data_size >= 100

    def generate_permutation_batch(
        self,
        ohlc_data: "OHLCData",
        n_permutations: int,
        preserve_trend: bool = False,
        block_size: Optional[int] = None,
        start_index: int = 0,
        seed: Optional[int] = None,
        autocorr_decision: Optional[AutocorrLadderDecision] = None,
    ) -> List["OHLCData"]:
        """
        Generate multiple OHLC permutations efficiently using batch operations.

        NEW SIMPLIFIED APPROACH:
        1. Calculate relative movements once using OHLCData.compute_relative_movements()
        2. Generate all permutation indices at once (GPU friendly!) — TWO
           INDEPENDENT Fisher-Yates passes: one for the intrabar group
           (high/low/close relative to open), one for gaps (DG10, R#18,
           PRICE_PERMUTE.CPP:329-362). A single shared draw would silently
           couple gap and intrabar structure that Masters' reference algorithm
           keeps independent.
        3. Apply all permutations in vectorized batch operations
        4. Return list of permuted OHLCData objects

        Args:
            ohlc_data: OHLCData object to permute
            n_permutations: Number of permutations to generate
            preserve_trend: Whether to use block permutation for trend preservation
            block_size: Block size for trend-preserving permutation (auto if None)
            start_index: Index to start permutation from
            seed: Random seed for reproducibility
            autocorr_decision: Optional autocorrelation pre-flight ladder result
                (DG8). When its tier is `NOT_VALIDATABLE`, this method refuses to
                run — a test known to be illegal MUST NEVER be run and its
                p-value MUST NEVER be reported. When `ESCALATE_BLOCK`, forces
                `preserve_trend=True` and defaults `block_size` to the ladder's
                Politis-White length unless the caller already supplied one.

        Returns:
            List of permuted OHLCData objects
        """
        try:
            ensure_gap_permutation_token_registered()
        except ImportError:
            pass

        if autocorr_decision is not None:
            if autocorr_decision.tier is AutocorrTier.NOT_VALIDATABLE:
                raise ValueError(f"Autocorrelation pre-flight is NOT_VALIDATABLE (DG8): {autocorr_decision.evidence}")
            if autocorr_decision.tier is AutocorrTier.ESCALATE_BLOCK:
                preserve_trend = True
                if block_size is None:
                    block_size = autocorr_decision.block_length

        if seed is not None:
            np.random.seed(seed)
            if self.gpu_available:
                cp.random.seed(seed)

        # Step 1: Calculate relative movements once (MAJOR OPTIMIZATION!)
        movements = ohlc_data.compute_relative_movements(start_index=start_index)
        n_movements = len(movements["high"])

        if n_movements == 0:
            raise ValueError("No movements available for permutation")

        print(f"   Calculated relative movements once: {n_movements} bars to permute")

        # Step 2: Determine if we should use GPU for batch operations
        use_gpu = self._should_use_gpu_for_permutation(n_permutations, n_movements)
        device_name = "gpu" if use_gpu else "cpu"
        print(f"   Using {device_name} for batch permutation generation")

        # Step 3: Generate TWO INDEPENDENT permutation index sets: intrabar and
        # gap (DG10). Each is its own Fisher-Yates draw — never the same array
        # reused for both.
        if preserve_trend:
            if block_size is None:
                # DG9 (registry item 8, WS.P3-W3): `AutocorrelationDetector.
                # optimal_block_length` is the SINGLE block-length provider for
                # every resampling path — this replaces the ad-hoc
                # `max(5, sqrt(n_movements))` heuristic, which ignored the
                # series' own autocorrelation entirely. The close-relative-to-
                # open movement is the primary reconstructed price series (the
                # gap and intrabar movements are independently shuffled around
                # it), so it is the representative series passed here.
                block_size = AutocorrelationDetector.optimal_block_length(movements["close"])

            intrabar_indices = self._generate_block_permutation_indices(
                n_movements, n_permutations, block_size, use_gpu
            )
            gap_indices = self._generate_block_permutation_indices(n_movements, n_permutations, block_size, use_gpu)
        else:
            intrabar_indices = self._generate_random_permutation_indices(n_movements, n_permutations, use_gpu)
            gap_indices = self._generate_random_permutation_indices(n_movements, n_permutations, use_gpu)

        print(f"   Generated {n_permutations} permutation index sets")

        # Step 4: Apply all permutations in batch (VECTORIZED RECONSTRUCTION!)
        return self._apply_permutation_batch(ohlc_data, movements, intrabar_indices, gap_indices, start_index, use_gpu)

    def _generate_random_permutation_indices(self, n_movements: int, n_permutations: int, use_gpu: bool) -> np.ndarray:
        """Generate random permutation indices for all permutations at once."""
        if use_gpu:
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
        self, n_movements: int, n_permutations: int, block_size: int, use_gpu: bool
    ) -> np.ndarray:
        """Generate block permutation indices for trend preservation."""
        n_blocks = int(np.ceil(n_movements / block_size))
        indices = np.zeros((n_permutations, n_movements), dtype=int)

        for perm_i in range(n_permutations):
            if use_gpu:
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
                    indices[perm_i, pos : pos + block_length] = np.arange(start_idx, end_idx)
                    pos += block_length

        return indices

    def _apply_permutation_batch(
        self,
        ohlc_data: "OHLCData",
        movements: dict,
        intrabar_indices: np.ndarray,
        gap_indices: np.ndarray,
        start_index: int,
        use_gpu: bool,
    ) -> List["OHLCData"]:
        """Apply all permutations in an efficient batch operation.

        `intrabar_indices` (high/low/close relative to open) and `gap_indices`
        are two INDEPENDENT Fisher-Yates draws (DG10, R#18): the gap for a
        given permuted bar comes from a different, independently-permuted
        movement index than its intrabar range does. Close-only strategies
        still see a valid single-price permutation null — the close-relative-
        to-open movement is drawn from its own legitimate permutation,
        unaffected by which gap happens to land on the same bar.
        """
        n_permutations = len(intrabar_indices)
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
        if use_gpu:
            original_bars = cp.asarray(original_bars)
            movements_gpu = {k: cp.asarray(v) for k, v in movements.items()}
            intrabar_indices_gpu = cp.asarray(intrabar_indices)
            gap_indices_gpu = cp.asarray(gap_indices)
        else:
            movements_gpu = movements
            intrabar_indices_gpu = intrabar_indices
            gap_indices_gpu = gap_indices

        permuted_datasets = []

        # Process in batches to manage memory
        batch_size = min(100, n_permutations)
        for batch_start in range(0, n_permutations, batch_size):
            batch_end = min(batch_start + batch_size, n_permutations)
            batch_intrabar = intrabar_indices_gpu[batch_start:batch_end]
            batch_gap = gap_indices_gpu[batch_start:batch_end]

            # Vectorized reconstruction for this batch
            for i, (perm_indices, gap_perm_indices) in enumerate(zip(batch_intrabar, batch_gap)):
                # Create new bars array
                if use_gpu:
                    new_bars = original_bars.copy()
                else:
                    new_bars = original_bars.copy()

                # Apply permuted movements vectorized — gap and intrabar drawn
                # independently, never sharing an index
                for bar_idx in range(perm_index, n_bars):
                    movement_idx = bar_idx - perm_index
                    if movement_idx < len(perm_indices):
                        perm_movement_idx = perm_indices[movement_idx]
                        gap_movement_idx = gap_perm_indices[movement_idx]

                        # Reconstruct bar using permuted movements
                        new_bars[bar_idx, 0] = new_bars[bar_idx - 1, 3] + movements_gpu["gap"][gap_movement_idx]  # Open
                        new_bars[bar_idx, 1] = new_bars[bar_idx, 0] + movements_gpu["high"][perm_movement_idx]  # High
                        new_bars[bar_idx, 2] = new_bars[bar_idx, 0] + movements_gpu["low"][perm_movement_idx]  # Low
                        new_bars[bar_idx, 3] = new_bars[bar_idx, 0] + movements_gpu["close"][perm_movement_idx]  # Close

                # Convert back to CPU if needed
                if use_gpu:
                    new_bars = cp.asnumpy(new_bars)

                # Create new DataFrame with permuted data
                new_data = log_data.data.copy()
                new_data[log_data._OHLC_COLS] = new_bars

                # Create new OHLCData object (in log space)
                permuted_ohlc = OHLCData(
                    data=new_data, symbol=ohlc_data.symbol, timeframe=ohlc_data.timeframe, is_log_space=True
                )

                permuted_datasets.append(permuted_ohlc)

            if batch_end % 100 == 0:  # Less frequent updates
                validation_logger.log_progress(f"Permutation progress: {batch_end}/{n_permutations} completed")

        return permuted_datasets

    def _calculate_permutation_p_value(self, original_statistic: float, permuted_statistics: np.ndarray) -> float:
        """Calculate permutation p-value using conservative approach."""
        n_better = np.sum(permuted_statistics >= original_statistic)
        # Conservative p-value following Phipson & Smyth (2010)
        p_value = float((n_better + 1) / (len(permuted_statistics) + 1))
        return p_value

    def convert_to_bootstrap_result(self, mc_result: MonteCarloResult) -> BootstrapResult:
        """Convert MonteCarloResult to BootstrapResult for compatibility.

        `BootstrapResult.autocorrelation` is a bare `float`. `MonteCarloResult`
        carries no autocorrelation field (retired, P9/WS.P4a-W1b — it had no
        producer), so this conversion always reports `0.0`: there is no typed
        ladder decision on the source object to summarize.
        """
        return BootstrapResult(
            statistic=mc_result.statistic,
            p_value=mc_result.p_value,
            confidence_interval=mc_result.confidence_interval,
            effect_size=mc_result.effect_size,
            statistical_power=mc_result.statistical_power,
            bootstrap_distribution=mc_result.permutation_distribution,
            autocorrelation=0.0,
            method_used=mc_result.method_used,
            sample_size_recommendation=0,  # Not applicable for permutation tests
            computation_device=mc_result.computation_device,
        )
