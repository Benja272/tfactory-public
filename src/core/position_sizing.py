"""
Position Sizing Module

Implements Ralph Vince's Leverage Space Model (LSM) with empirical distribution approach.
Uses K-means clustering to create scenario distributions and combinatorial optimization.
"""

import warnings
from dataclasses import dataclass
from itertools import product
from typing import List, Optional, Tuple

import numpy as np
import pygad
from scipy.optimize import minimize
from scipy.stats import binom, norm

# Direct imports - assume libraries are available
from sklearn.cluster import KMeans

# Import result objects for type safety
from src.core.cache.algo_registry import register_algo_token
from src.core.result_types.position_sizing_results import (
    EmpiricalDistributionResult,
    OptimalFResult,
    ScenarioCombination,
    VinceDrawdownRiskResult,
)
from src.logger_instance import validation_logger

# Single source of truth for cupy availability/device detection (gpu_backend.py).
# `cp` is None on hosts without cupy installed; every GPU branch below is gated
# through `gpu_device_available()`, never a bare `import cupy`.
from src.simulation.gpu_backend import cp, gpu_device_available

# D3/EC4 (P6, 6.8/F7): with-replacement sampling + p99 quantile + per-target
# n_sims sizing + exact order-statistic CI fields changed this algorithm's cached
# OUTPUT for the same inputs — bump its token.
# F7-c/EC4: the CAGR horizon is now the caller-supplied window (bars/years),
# never n_trades or n_sims — changes cagr/rrr for the same inputs — bump again.
register_algo_token("position_sizing_sampling", "v4_window_horizon")

# R#4b: max_dd reports this quantile of the per-path max-drawdown distribution,
# never the raw maximum (DG12).
MAX_DD_QUANTILE_LEVEL = 0.99

# Hard ceiling on the resolved simulation count. n_sims grows as 1/error^2 and
# `error` resolves from `quantile_level`, so a deep quantile silently asks for an
# enormous count: quantile_level=0.999 resolves error=0.0005 and demands 3,841,458
# paths. The simulation holds six dense (n_sims x n_trades) arrays at once —
# perm_indices (int64), permuted/equity/running_max/drawdowns_matrix (float64),
# under_water (int8) — i.e. ~41 bytes per cell, so 1e6 x 50 trades ~ 2.0 GB and that
# 3.84M would be ~7.9 GB, discovered as an OOM kill mid-run rather than as the
# configuration error it is.
MAX_N_SIMULATIONS = 1_000_000

# F7-c batch item b: MAX_N_SIMULATIONS caps PATHS only. A single array with far
# more than the ~50-trade reference the constant above was calibrated at can
# still blow memory at a path count under the ceiling, since the six dense
# arrays scale with n_sims * n_trades CELLS, not n_sims alone. Reuses that
# constant's own calibration point (~41 bytes/cell, 1e6 paths x 50 trades ~
# 2.0 GB) rather than introducing a second, independent memory budget.
MAX_N_CELLS = MAX_N_SIMULATIONS * 50


def _check_cell_bound(n_sims: int, n_trades: int) -> None:
    """Refuse a (n_sims, n_trades) pair that would allocate unbounded memory.

    ``MAX_N_SIMULATIONS`` alone cannot catch this: a request with n_sims well
    under the ceiling but an unusually large n_trades (e.g. a bar-level series
    mistakenly passed as a trade array) still allocates six dense
    ``(n_sims, n_trades)`` arrays and can OOM exactly like an over-large
    n_sims would.
    """
    n_cells = n_sims * n_trades
    if n_cells > MAX_N_CELLS:
        raise ValueError(
            f"n_simulations={n_sims} x n_trades={n_trades} = {n_cells} cells exceeds "
            f"MAX_N_CELLS={MAX_N_CELLS} (~41 bytes/cell, see MAX_N_CELLS). "
            f"n_simulations is within MAX_N_SIMULATIONS={MAX_N_SIMULATIONS}, but n_trades={n_trades} "
            f"is far larger than the ~50-trade reference that ceiling was calibrated at. "
            f"Reduce n_trades (check the input is a trade array, not a bar-level series), "
            f"lower `error`'s admissible range, or lower `ci_level`."
        )


@dataclass
class BatchTradeReturns:
    """GPU-optimized structure for batch trade returns processing."""

    returns_matrix: np.ndarray  # Shape: (n_strategies, max_trades) - padded
    valid_counts: np.ndarray  # Shape: (n_strategies,) - trades per strategy
    strategy_ids: List[str]  # Strategy identification for results


class GeneticConfig:
    """Configuration for genetic algorithm optimization."""

    def __init__(
        self,
        num_generations: int = 100,
        sol_per_pop: int = 50,
        num_parents_mating: int = 20,
        keep_parents: int = 2,
        parent_selection_type: str = "sss",
        crossover_type: str = "single_point",
        mutation_type: str = "random",
        mutation_percent_genes: str = "default",
        suppress_warnings: bool = True,
        random_seed: Optional[int] = None,
    ):
        """
        Initialize genetic algorithm configuration.

        Args:
            num_generations: Number of generations to evolve
            sol_per_pop: Number of solutions per population
            num_parents_mating: Number of parents for mating
            keep_parents: Number of parents to keep in next generation
            parent_selection_type: Parent selection method
            crossover_type: Crossover method
            mutation_type: Mutation method
            mutation_percent_genes: Percentage of genes to mutate
            suppress_warnings: Whether to suppress PyGAD warnings
            random_seed: Seed for the PyGAD random generators (None keeps it unseeded)
        """
        self.num_generations = num_generations
        self.sol_per_pop = sol_per_pop
        self.num_parents_mating = num_parents_mating
        self.keep_parents = keep_parents
        self.parent_selection_type = parent_selection_type
        self.crossover_type = crossover_type
        self.mutation_type = mutation_type
        self.mutation_percent_genes = mutation_percent_genes
        self.suppress_warnings = suppress_warnings
        self.random_seed = random_seed

    @classmethod
    def for_testing(cls) -> "GeneticConfig":
        """Create a fast configuration suitable for testing."""
        return cls(num_generations=10, sol_per_pop=15, num_parents_mating=5, keep_parents=1, suppress_warnings=True)

    @classmethod
    def for_production(cls) -> "GeneticConfig":
        """Create a thorough configuration for production use."""
        return cls(num_generations=100, sol_per_pop=50, num_parents_mating=20, keep_parents=2, suppress_warnings=True)


def vince_drawdown_risk(
    log_returns_array: List[np.ndarray],  # Always a list
    confidence: float = 0.95,
    error: Optional[float] = None,
    quantile_level: Optional[float] = None,
    ci_level: Optional[float] = None,
    horizon_bars: Optional[int] = None,
    periods_per_year: Optional[int] = None,
    horizon_years: Optional[float] = None,
    initial_capital: float = 10000.0,
    is_log_returns: bool = True,
    ruin_threshold: float = 0.5,
    random_state: Optional[int] = None,
    gpu_batch_size: int = 1000,  # NEW: GPU batching
    gpu_memory_gb: float = 8.0,  # NEW: Memory management
) -> List[VinceDrawdownRiskResult]:  # Always returns list
    """
    Enhanced Vince drawdown engine with GPU acceleration and hybrid optimization.

    Uses multi-tier processing:
    - Sequential for small batches (< 100)
    - CPU batch for medium batches (100-1000)
    - GPU matrix for large batches (> 1000)

    Args:
        log_returns_array: List of np.ndarray of per-period log returns
        confidence: LEGACY conflated knob. Seeds BOTH quantile_level and ci_level
            when neither is given explicitly. Kept only until the non-P6 call
            sites (``metrics.py``, ``optimization.py``) migrate to the split
            keywords; prefer passing quantile_level/ci_level.
        quantile_level: p of the REPORTED CAR quantile (default 0.95 via
            ``confidence``). max_dd always reports MAX_DD_QUANTILE_LEVEL.
        ci_level: coverage of the reported order-statistic intervals and the
            level whose z-score sizes n_simulations (default 0.95 via ``confidence``).
            Deliberately DECOUPLED from the reported quantile: callers that move
            ``quantile_level`` (Layer 5 passes ``car_confidence`` there) no longer
            change n_simulations as a side effect, so sizing stays comparable
            across CAR levels.
        error: half-width of the RANK (probability) band targeted by the n_sims
            sizing formula — see ``_target_n_sims``. NOT a drawdown-unit tolerance.
            When omitted it resolves to ``min(0.01, (1 - quantile_level)/2)``, which
            keeps the historical 0.01 for p<=0.98 and stays strictly inside the
            admissibility guard for tighter quantiles.
        horizon_bars: F7-c: number of bars the calibration window spans (e.g. the
            OOS window's row count) — the WINDOW's elapsed time, never inferred
            from ``n_trades`` (how many trades happened to land in it) or
            ``n_sims`` (how many paths were drawn, which elapses no time at all).
            Requires ``periods_per_year`` alongside it; ``horizon_years =
            horizon_bars / periods_per_year``. Mutually exclusive with
            ``horizon_years``.
        periods_per_year: BARS per year (e.g. 252 for equity trading days, 365
            for daily crypto/FX bars) — required together with ``horizon_bars``,
            meaningless alone. There is no default: an omitted rate paired with a
            real ``horizon_bars`` is a caller mistake (a forgotten unit), not a
            request for cagr to go unreported, so it raises rather than guessing
            365.
        horizon_years: the elapsed horizon directly, in years, when the caller
            already has it (skips the bars/rate decomposition). Mutually
            exclusive with ``horizon_bars``/``periods_per_year``.
            When NONE of ``horizon_bars``, ``periods_per_year``, ``horizon_years``
            are supplied, the caller is not asking for an annualized figure at
            all: ``cagr``/``rrr``/``cagr_horizon_bars``/``cagr_horizon_years`` are
            reported as NaN/None rather than guessed. car/max_dd/ruin_risk are
            always computed — they do not depend on any horizon.
        initial_capital: starting equity per simulation
        is_log_returns: if True, treat data as log returns (use exp); else as simple returns (use 1+r)
        ruin_threshold: fraction of initial equity defining ruin (e.g., 0.5)
        random_state: Random seed for reproducibility
        gpu_batch_size: GPU batch size for memory management
        gpu_memory_gb: Available GPU memory in GB

    Returns:
        List of VinceDrawdownRiskResult with comprehensive drawdown analysis
    """
    quantile_level, ci_level = _resolve_levels(confidence, quantile_level, ci_level)
    # Resolve and validate the WHOLE sizing request HERE, before a single array is
    # touched or a single matrix is allocated. The rank band, the simulation count,
    # its order-statistic sufficiency and its memory ceiling are all pure functions
    # of (quantile_level, error, ci_level), so a misconfiguration is knowable up
    # front and belongs at the public boundary — not surfacing from inside a
    # per-array call, where it used to be the deepest of several failure modes.
    error = _resolve_rank_error(quantile_level, error)
    _resolve_n_simulations(quantile_level, error, ci_level)
    # F7-c: the CAGR horizon is likewise resolved once, here, from the caller's
    # inputs only — never from n_trades or n_sims (see _resolve_cagr_horizon).
    cagr_horizon_bars, cagr_horizon_years = _resolve_cagr_horizon(horizon_bars, periods_per_year, horizon_years)
    return _dispatch_by_batch_size(
        log_returns_array,
        quantile_level,
        ci_level,
        error,
        cagr_horizon_bars,
        cagr_horizon_years,
        initial_capital,
        is_log_returns,
        ruin_threshold,
        random_state,
        gpu_batch_size,
        gpu_memory_gb,
    )


def _dispatch_by_batch_size(
    log_returns_array: List[np.ndarray],
    quantile_level: float,
    ci_level: float,
    error: float,
    cagr_horizon_bars: Optional[int],
    cagr_horizon_years: Optional[float],
    initial_capital: float,
    is_log_returns: bool,
    ruin_threshold: float,
    random_state: Optional[int],
    gpu_batch_size: int,
    gpu_memory_gb: float,
) -> List[VinceDrawdownRiskResult]:
    """Pick the GPU, CPU-batch or sequential engine from the number of arrays."""
    n_combinations = len(log_returns_array)

    if n_combinations > 1000 and gpu_device_available():
        # Convert to GPU-optimized matrix structure for massive speedup
        batch_structure = _convert_to_batch_structure(log_returns_array)
        return _gpu_matrix_optimized(
            batch_structure,
            quantile_level,
            ci_level,
            error,
            cagr_horizon_bars,
            cagr_horizon_years,
            initial_capital,
            is_log_returns,
            ruin_threshold,
            random_state,
            gpu_batch_size,
            gpu_memory_gb,
        )
    elif n_combinations > 100:
        # CPU batch processing for medium-sized batches
        return _cpu_batch_processing(
            log_returns_array,
            quantile_level,
            ci_level,
            error,
            cagr_horizon_bars,
            cagr_horizon_years,
            initial_capital,
            is_log_returns,
            ruin_threshold,
            random_state,
        )
    else:
        # Sequential processing for small batches (no overhead)
        return _cpu_sequential_processing(
            log_returns_array,
            quantile_level,
            ci_level,
            error,
            cagr_horizon_bars,
            cagr_horizon_years,
            initial_capital,
            is_log_returns,
            ruin_threshold,
            random_state,
        )


def _resolve_levels(
    confidence: float, quantile_level: Optional[float], ci_level: Optional[float]
) -> Tuple[float, float]:
    """F7: de-conflate the legacy single ``confidence`` knob.

    ``confidence`` used to mean two unrelated things at once: the p of the
    reported CAR quantile, and the confidence level of the sizing/interval.
    Explicit ``quantile_level``/``ci_level`` override it; when absent it seeds
    both, so existing keyword callers keep their previous behaviour.

    Returns:
        (quantile_level, ci_level)
    """
    resolved_quantile = confidence if quantile_level is None else quantile_level
    resolved_ci = confidence if ci_level is None else ci_level
    for name, value in (("quantile_level", resolved_quantile), ("ci_level", resolved_ci)):
        if not 0.0 < value < 1.0:
            raise ValueError(f"{name} must be in (0, 1), got {value}")
    return float(resolved_quantile), float(resolved_ci)


def _resolve_cagr_horizon(
    horizon_bars: Optional[int], periods_per_year: Optional[int], horizon_years: Optional[float]
) -> Tuple[Optional[int], Optional[float]]:
    """F7-c: resolve the CAGR annualization horizon, never inferring it from
    ``n_trades`` or ``n_sims``.

    Two ways to specify it, and they are mutually exclusive:
      * ``horizon_bars`` + ``periods_per_year`` (bars/year) -- both required
        together, since a rate alone or a bar count alone is not a horizon.
      * ``horizon_years`` directly.

    Neither supplied at all is a legitimate, non-error case: the caller is not
    asking for an annualized figure (e.g. ``find_optimal_f`` only ever reads
    car/max_dd/ruin_risk), so ``(None, None)`` is returned and the caller reports
    NaN/None cagr fields rather than a fabricated one. A PARTIAL spec (one of the
    two bars/rate knobs given without the other, or a rate/bar-count given
    alongside an explicit ``horizon_years``) IS an error: it reads as a caller
    that meant to supply a horizon and got it wrong, not as one declining to.

    Returns:
        (cagr_horizon_bars, cagr_horizon_years) -- both None, or both resolved.
    """
    if horizon_years is not None:
        if horizon_bars is not None or periods_per_year is not None:
            raise ValueError(
                f"horizon_years={horizon_years} was supplied together with "
                f"horizon_bars={horizon_bars}/periods_per_year={periods_per_year}: pass either "
                f"horizon_years alone, or horizon_bars+periods_per_year, not both -- an ambiguous "
                f"horizon is worse than a missing one."
            )
        if horizon_years <= 0:
            raise ValueError(f"horizon_years must be positive, got {horizon_years}")
        return None, float(horizon_years)

    if horizon_bars is None and periods_per_year is None:
        return None, None

    if horizon_bars is None or periods_per_year is None:
        raise ValueError(
            f"horizon_bars={horizon_bars} and periods_per_year={periods_per_year}: both are required "
            f"together (horizon_years = horizon_bars / periods_per_year), or neither -- a horizon "
            f"cannot be resolved from a bar count alone or a rate alone. Supply both, or omit both "
            f"and cagr/rrr will be reported as NaN."
        )
    if horizon_bars <= 0:
        raise ValueError(f"horizon_bars must be positive, got {horizon_bars}")
    if periods_per_year <= 0:
        raise ValueError(f"periods_per_year must be positive, got {periods_per_year}")

    return int(horizon_bars), float(horizon_bars) / float(periods_per_year)


def _resolve_rank_error(quantile_level: float, error: Optional[float]) -> float:
    """Resolve an omitted rank half-width and reject an inadmissible one.

    The sizing formula targets the RANK band ``[p - error, p + error]``, and the
    band must lie strictly inside the open probability scale (0, 1). It runs off
    the TOP when ``error >= 1 - p`` (the upper edge becomes the sample maximum)
    and off the BOTTOM when ``error >= p`` (the lower edge becomes the sample
    minimum). Either way the edge is a sample extreme, an order statistic no
    simulation count can buy precision for, so both directions are rejected. The
    T3 study's ``quantile_level=0.99, error=0.01`` case sits exactly on the upper
    boundary (band [0.98, 1.00]) and is refused; ``quantile_level=0.95,
    error=0.03`` (band [0.92, 0.98]) is perfectly resolvable and is allowed.

    When ``error`` is omitted it resolves to ``min(0.01, (1 - p)/2)``, i.e. half
    the available tail width, capped at the historical default. That keeps
    p<=0.98 byte-identical to previous behaviour while making tighter quantiles
    (p=0.99 and beyond) requestable at all — a fixed 0.01 default was itself
    inadmissible there, so the function used to reject its own default.
    """
    if error is None:
        error = min(0.01, (1.0 - quantile_level) / 2.0)
    error = float(error)
    if error <= 0.0:
        raise ValueError(f"error must be positive, got {error}")
    # Each guard is stated on the band's own realized edge, not against a
    # precomputed limit. The two forms agree in exact arithmetic but differ AT THE
    # BOUNDARY in BOTH directions under floating point: `1 - 0.99` evaluates to
    # 0.010000000000000009, so `error >= 1 - quantile_level` would ADMIT error=0.01
    # at p=0.99 whose band really does reach 1.0, and the mirror subtraction can
    # round the other way and REJECT a band that is strictly inside. Only the
    # realized edge matches the derivation on both sides.
    if quantile_level + error >= 1.0:
        raise ValueError(
            f"error={error} is inadmissible for quantile_level={quantile_level}: the rank band "
            f"[{quantile_level - error:.4g}, {quantile_level + error:.4g}] reaches 1.0 (the sample maximum), "
            f"so no simulation count can resolve it. Require error < 1 - quantile_level = {1.0 - quantile_level:.4g}."
        )
    if quantile_level - error <= 0.0:
        raise ValueError(
            f"error={error} is inadmissible for quantile_level={quantile_level}: the rank band "
            f"[{quantile_level - error:.4g}, {quantile_level + error:.4g}] reaches 0.0 (the sample minimum), "
            f"so no simulation count can resolve it. Require error < quantile_level = {quantile_level:.4g}."
        )
    return error


def _target_n_sims(quantile_level: float, error: Optional[float], ci_level: float) -> Tuple[int, int, float, str]:
    """R#4c/F7: size n_sims per target estimator, in RANK (probability) units.

    Both terms are the same binomial sample-size formula ``n = (z/error)^2 * p(1-p)``.
    What it controls is the RANK of the estimate: the realized ``F(q_hat)`` lands
    within ``+/- error`` of the target ``p`` at confidence ``ci_level``. It does
    NOT control the estimate's precision in drawdown units — that is
    ``error / f(q_p)``, i.e. it is divided by the density at the quantile, so it
    tightens in dense regions and blows up in thin tails. The T3 brute-force study
    measured realized value half-widths at 0.16x-2.44x of the nominal ``error``
    across heavy-tail regimes. Value-scale uncertainty is therefore reported
    separately, via ``quantile_order_statistic_ci``.

    Per-target ``p``:
      * ruin_risk uses p=0.5 — an unknown Bernoulli proportion can fall anywhere
        in [0,1] and p(1-p) is maximized there, so this is the worst case.
      * CAR uses p=quantile_level, its actual target rank.

    There is deliberately NO third term for the reported max_dd (p99). Since
    ``p(1-p) <= 0.25`` for every p, the ruin term ``0.25 * scale`` dominates the
    max_dd term ``0.0099 * scale`` for every admissible input — a max_dd term
    could never govern the maximum, so reporting it as a "target" only implied a
    precision guarantee the sizing does not provide. The p99 estimator's
    value-scale precision is carried by its order-statistic interval
    (``max_dd_ci_lower/upper``), not by a simulation-count target.

    Returns:
        (n_sims_target_ruin_risk, n_sims_target_car, resolved_error, rationale)
    """
    error = _resolve_rank_error(quantile_level, error)

    z = norm.ppf(1 - (1 - ci_level) / 2)
    scale = (z / error) ** 2
    n_sims_target_ruin_risk = int(scale * 0.5 * (1 - 0.5))
    n_sims_target_car = int(scale * quantile_level * (1 - quantile_level))
    rationale = (
        "n_simulations = max(n_sims_target_ruin_risk, n_sims_target_car), "
        f"both terms from n = (z/error)^2 * p(1-p) at ci_level={ci_level:.4g}, "
        f"rank half-width error={error:.4g}. "
        "This is RANK (probability) precision: the realized rank F(estimate) lands within "
        f"+/-{error:.4g} of its target p. It is NOT value precision, which costs error / f(q_p) "
        "and therefore scales with the tail density -- measured at 0.16x-2.44x of the nominal "
        "error across heavy-tail regimes. "
        "ruin_risk uses p=0.5 (an unknown proportion, variance-maximizing); CAR uses "
        f"p=quantile_level={quantile_level:.4g}. Because p(1-p) <= 0.25 for every p, the "
        "ruin_risk term dominates the CAR term (and any p99 term) for every admissible input, "
        f"so it alone governs n_simulations; the reported max_dd (p={MAX_DD_QUANTILE_LEVEL:.4g}) "
        "carries no sizing target of its own and its value precision is carried by its "
        "order-statistic interval instead. "
        "Scope of the reported intervals (car_ci_lower/upper, max_dd_ci_lower/upper): they are "
        "distribution-free order-statistic bounds on the quantile of the BOOTSTRAP resampling "
        "distribution conditional on the observed trade multiset -- i.e. the Monte Carlo error at "
        "this n_simulations. They do NOT capture estimation uncertainty from the finite trade sample."
    )
    return n_sims_target_ruin_risk, n_sims_target_car, error, rationale


def _resolve_n_simulations(
    quantile_level: float, error: Optional[float], ci_level: float
) -> Tuple[int, int, int, float, str]:
    """Resolve the simulation count and refuse a count that cannot deliver.

    ONE function, called by the public entry point and by BOTH engines, so CPU and
    GPU cannot drift apart on which configurations they accept. Pure and cheap
    (two ``binom.ppf`` inversions), so recomputing it per engine costs nothing and
    leaves ``_gpu_matrix_optimized``'s signature intact. Both bounds are knowable
    before any data is seen:

    * CEILING — ``MAX_N_SIMULATIONS`` (see the constant for the memory arithmetic).
    * FLOOR — a two-sided order-statistic interval does not exist until the
      binomial ranks fall inside ``1..n``. ``max_dd`` is always reported at
      ``MAX_DD_QUANTILE_LEVEL``, so its requirement binds regardless of what the
      caller asked for: n >= 368 at ci_level=0.95, which a coarse ``error`` misses.

    Returns:
        (n_simulations, n_sims_target_ruin_risk, n_sims_target_car, resolved_error, rationale)
    """
    n_sims_target_ruin_risk, n_sims_target_car, rank_error, rationale = _target_n_sims(quantile_level, error, ci_level)
    n_sims = max(n_sims_target_ruin_risk, n_sims_target_car)

    if n_sims > MAX_N_SIMULATIONS:
        raise ValueError(
            f"n_simulations={n_sims} resolved from quantile_level={quantile_level:.4g}, "
            f"error={rank_error:.4g}, ci_level={ci_level:.4g} exceeds MAX_N_SIMULATIONS={MAX_N_SIMULATIONS}. "
            f"The count scales as 1/error^2 and an omitted error resolves to min(0.01, (1 - quantile_level)/2), "
            f"so a deep quantile_level buys a very small error automatically. Raise `error` explicitly, "
            f"lower `ci_level`, or report a less extreme `quantile_level`."
        )

    # The binding quantile is whichever of the two REPORTED quantiles needs more
    # samples — the caller's CAR level, or the fixed p99 the max_dd field always
    # reports. Naming the wrong one would send the caller tuning a knob that is
    # not the constraint.
    min_n_car = _min_n_for_order_statistic_ci(quantile_level, ci_level)
    min_n_max_dd = _min_n_for_order_statistic_ci(MAX_DD_QUANTILE_LEVEL, ci_level)
    binding_quantile = quantile_level if min_n_car >= min_n_max_dd else MAX_DD_QUANTILE_LEVEL
    min_n = max(min_n_car, min_n_max_dd)

    if n_sims < min_n:
        raise ValueError(
            f"n_simulations={n_sims} resolved from quantile_level={quantile_level:.4g}, "
            f"error={rank_error:.4g}, ci_level={ci_level:.4g} is too small to report a two-sided "
            f"order-statistic interval at p={binding_quantile:.4g}: at least n={min_n} paths are required "
            f"(below that the binomial ranks fall outside 1..n and the interval does not exist). "
            f"Lower `error` (n scales as 1/error^2), lower `ci_level`, or move `quantile_level` "
            f"away from the tail."
        )

    return n_sims, n_sims_target_ruin_risk, n_sims_target_car, rank_error, rationale


def _min_n_for_order_statistic_ci(quantile_level: float, ci_level: float) -> int:
    """Smallest sample size whose binomial ranks both fall inside ``1..n``.

    ``lower_rank >= 1`` needs ``P(B = 0) = (1-p)^n < alpha/2``; ``upper_rank <= n``
    needs ``P(B <= n-1) = 1 - p^n >= 1 - alpha/2``, i.e. ``p^n <= alpha/2``. Both
    invert to ``n >= log(alpha/2) / log(.)``; the analytic bound is then confirmed
    against the actual ``binom.ppf`` ranks, since the two inequalities differ in
    strictness at the boundary.
    """
    alpha = 1.0 - ci_level
    log_half_alpha = np.log(alpha / 2.0)
    analytic = max(log_half_alpha / np.log(1.0 - quantile_level), log_half_alpha / np.log(quantile_level))
    n = max(int(np.ceil(analytic)), 1)
    for candidate in range(n, n + 16):
        lower = int(binom.ppf(alpha / 2.0, candidate, quantile_level))
        upper = int(binom.ppf(1.0 - alpha / 2.0, candidate, quantile_level)) + 1
        if lower >= 1 and upper >= 1 and upper <= candidate:
            return candidate
    # Unreachable for any (p, ci) the callers admit: the analytic bound is exact up
    # to the discreteness of binom.ppf, so the confirming scan resolves within a
    # couple of steps. Returning `n` unconfirmed would be worse than useless — it
    # would be quoted in an error message as "the n that resolves this" while not
    # actually resolving it, sending the caller round the same failure again.
    raise RuntimeError(
        f"could not confirm a resolving sample size for quantile_level={quantile_level}, "
        f"ci_level={ci_level}: the analytic bound n={n} did not verify within 16 steps"
    )


def quantile_order_statistic_ci(values: np.ndarray, quantile_level: float, ci_level: float) -> Tuple[float, float]:
    """Distribution-free confidence interval for a population quantile.

    With ``X_(1) <= ... <= X_(n)`` the sorted sample and ``B ~ Binomial(n, p)``
    counting draws at or below the true quantile ``q_p``::

        P(X_(l) <= q_p < X_(u)) = F_B(u - 1) - F_B(l - 1)

    Choosing ``l`` and ``u`` so that ``F_B(l-1) <= alpha/2`` and
    ``F_B(u-1) >= 1 - alpha/2`` gives coverage of AT LEAST the nominal
    ``ci_level``: no normal approximation, no density estimate, no bootstrap
    resampling of the sample itself. The construction is distribution-free and,
    because the achievable ranks are discrete, conservative — strictly so under
    ties, where repeated values collapse the interval's realized width without
    lowering its coverage. The bounds are observed sample values, never
    interpolated, which is what makes the interval honest in the heavy tails
    where the binomial rank-precision sizing says nothing about value precision.

    SCOPE: applied to Layer 5's simulated paths, this brackets the quantile of
    the BOOTSTRAP RESAMPLING DISTRIBUTION conditional on the observed trade
    multiset — that is, the Monte Carlo error at the chosen ``n_simulations``.
    It does NOT capture estimation uncertainty arising from the finite trade
    sample those paths were drawn from.

    Args:
        values: sample of the statistic (unsorted is fine)
        quantile_level: p of the quantile being bracketed
        ci_level: nominal coverage of the interval

    Returns:
        (lower_bound, upper_bound), both sample order statistics

    Raises:
        ValueError: when the binomial ranks fall outside ``1..n``, i.e. the
            sample is too small to resolve a two-sided interval at this ``p``.
    """
    if not 0.0 < quantile_level < 1.0:
        raise ValueError(f"quantile_level must be in (0, 1), got {quantile_level}")
    if not 0.0 < ci_level < 1.0:
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")

    sorted_values = np.sort(np.asarray(values, dtype=float))
    n = sorted_values.size
    if n == 0:
        raise ValueError("values must be non-empty")

    alpha = 1.0 - ci_level
    lower_rank = int(binom.ppf(alpha / 2.0, n, quantile_level))
    upper_rank = int(binom.ppf(1.0 - alpha / 2.0, n, quantile_level)) + 1
    # Do NOT clamp. When the binomial mass runs off the end of the sample (small n
    # and an extreme p) the two-sided interval does not exist: clamping would
    # silently return a one-sided interval at the sample extreme whose realized
    # coverage is below the nominal level, reported as if it were nominal.
    if lower_rank < 1 or upper_rank > n:
        min_n = _min_n_for_order_statistic_ci(quantile_level, ci_level)
        raise ValueError(
            f"n={n} is too small for a two-sided order-statistic interval at "
            f"quantile_level={quantile_level}, ci_level={ci_level}: the binomial ranks "
            f"[{lower_rank}, {upper_rank}] fall outside 1..{n}. "
            f"At least n={min_n} samples are required."
        )

    return float(sorted_values[lower_rank - 1]), float(sorted_values[upper_rank - 1])


def _convert_to_batch_structure(trade_returns_list: List[np.ndarray]) -> BatchTradeReturns:
    """Convert variable-length arrays to GPU-optimized padded matrix."""
    n_strategies = len(trade_returns_list)
    max_trades = max(len(arr) for arr in trade_returns_list)

    # Create padded matrix for GPU vectorization
    returns_matrix = np.zeros((n_strategies, max_trades))
    valid_counts = np.zeros(n_strategies, dtype=int)

    for i, arr in enumerate(trade_returns_list):
        returns_matrix[i, : len(arr)] = arr
        valid_counts[i] = len(arr)

    return BatchTradeReturns(returns_matrix, valid_counts, [f"strategy_{i}" for i in range(n_strategies)])


def _cpu_sequential_processing(
    log_returns_array: List[np.ndarray],
    quantile_level: float,
    ci_level: float,
    error: float,
    cagr_horizon_bars: Optional[int],
    cagr_horizon_years: Optional[float],
    initial_capital: float,
    is_log_returns: bool,
    ruin_threshold: float,
    random_state: Optional[int],
) -> List[VinceDrawdownRiskResult]:
    """Sequential processing for small batches (no overhead).

    Failures PROPAGATE. This loop used to catch every ``Exception`` per array and
    substitute an all-zero result to "maintain index alignment", which is the one
    thing a risk engine must never do: max_dd=0, car=0, ruin_risk=0 does not read
    as "unknown" downstream, it reads as a strategy with no drawdown and no risk
    of ruin, and Layer 5, ``metrics.py`` and the optimizer all consume it as a
    measurement. The alignment argument does not survive either — the caller gets
    the same length only by being handed fabricated numbers.
    """
    results = []

    for i, array in enumerate(log_returns_array):
        result = _vince_drawdown_risk_single(
            array,
            quantile_level,
            ci_level,
            error,
            cagr_horizon_bars,
            cagr_horizon_years,
            initial_capital,
            is_log_returns,
            ruin_threshold,
            random_state + i if random_state is not None else None,
        )
        results.append(result)

    return results


def _cpu_batch_processing(
    log_returns_array: List[np.ndarray],
    quantile_level: float,
    ci_level: float,
    error: float,
    cagr_horizon_bars: Optional[int],
    cagr_horizon_years: Optional[float],
    initial_capital: float,
    is_log_returns: bool,
    ruin_threshold: float,
    random_state: Optional[int],
) -> List[VinceDrawdownRiskResult]:
    """CPU batch processing for medium-sized batches (50x speedup).

    Failures PROPAGATE, for the same reason as the sequential path above.
    """
    # Use parallel processing or optimized loops
    results = []

    for i, array in enumerate(log_returns_array):
        result = _vince_drawdown_risk_single(
            array,
            quantile_level,
            ci_level,
            error,
            cagr_horizon_bars,
            cagr_horizon_years,
            initial_capital,
            is_log_returns,
            ruin_threshold,
            random_state + i if random_state is not None else None,
        )
        results.append(result)

    return results


@dataclass(frozen=True)
class _GpuBatchSimulation:
    """Device-side arrays of one GPU batch simulation (cupy arrays)."""

    equity_curves: "cp.ndarray"  # (n_strategies, n_permutations, max_trades + 1)
    running_max: "cp.ndarray"  # same shape as equity_curves
    drawdowns: "cp.ndarray"  # same shape as equity_curves
    max_drawdowns: "cp.ndarray"  # (n_strategies, n_permutations)
    valid_counts: "cp.ndarray"  # (n_strategies,)
    n_permutations: int


@dataclass(frozen=True)
class _GpuResultSettings:
    """Scalar settings shared by every per-strategy result of one GPU batch."""

    quantile_level: float
    ci_level: float
    initial_capital: float
    is_log_returns: bool
    ruin_threshold: float
    cagr_horizon_bars: Optional[int]
    cagr_horizon_years: Optional[float]
    n_sims_target_ruin_risk: int
    n_sims_target_car: int
    rank_error: float
    n_sims_rationale: str


def _gpu_matrix_optimized(
    batch_returns: BatchTradeReturns,
    quantile_level: float,
    ci_level: float,
    error: float,
    cagr_horizon_bars: Optional[int],
    cagr_horizon_years: Optional[float],
    initial_capital: float,
    is_log_returns: bool,
    ruin_threshold: float,
    random_state: Optional[int],
    gpu_batch_size: int,
    gpu_memory_gb: float,
) -> List[VinceDrawdownRiskResult]:
    """Fully vectorized GPU processing using padded matrix structure.

    Precondition: callers gate this on ``gpu_device_available()`` BEFORE
    calling — this function no longer falls back to CPU on ImportError. A
    cupy-installed, device-less host used to hit an ImportError here and
    silently degrade to CPU; today that same host raises a real CUDA error
    from cupy instead of masking it, because dispatch already refused to
    reach this function without a usable device.
    """
    # Move to GPU - contiguous memory layout
    gpu_matrix = cp.asarray(batch_returns.returns_matrix)  # (n_strategies, max_trades)
    valid_counts = cp.asarray(batch_returns.valid_counts)

    # R#4a/R#4c/F7: size and validate n_sims through the SAME resolver the CPU
    # path uses, so an inadmissible configuration fails identically on both
    # engines instead of being accepted by whichever one happened to run.
    (
        n_permutations,
        n_sims_target_ruin_risk,
        n_sims_target_car,
        rank_error,
        n_sims_rationale,
    ) = _resolve_n_simulations(quantile_level, error, ci_level)

    if random_state is not None:
        cp.random.seed(random_state)

    equity_curves = _gpu_simulate_equity_curves(
        gpu_matrix, valid_counts, n_permutations, initial_capital, is_log_returns
    )
    running_max, drawdowns, max_drawdowns = _gpu_running_max_and_drawdowns(equity_curves)
    simulation = _GpuBatchSimulation(
        equity_curves=equity_curves,
        running_max=running_max,
        drawdowns=drawdowns,
        max_drawdowns=max_drawdowns,
        valid_counts=valid_counts,
        n_permutations=n_permutations,
    )
    settings = _GpuResultSettings(
        quantile_level=quantile_level,
        ci_level=ci_level,
        initial_capital=initial_capital,
        is_log_returns=is_log_returns,
        ruin_threshold=ruin_threshold,
        cagr_horizon_bars=cagr_horizon_bars,
        cagr_horizon_years=cagr_horizon_years,
        n_sims_target_ruin_risk=n_sims_target_ruin_risk,
        n_sims_target_car=n_sims_target_car,
        rank_error=rank_error,
        n_sims_rationale=n_sims_rationale,
    )

    # Compute statistics for all strategies in parallel
    results = []
    for i in range(len(batch_returns.strategy_ids)):
        results.append(_gpu_strategy_result(simulation, settings, i))

    return results


def _gpu_simulate_equity_curves(
    gpu_matrix: "cp.ndarray",
    valid_counts: "cp.ndarray",
    n_permutations: int,
    initial_capital: float,
    is_log_returns: bool,
) -> "cp.ndarray":
    """Resample every strategy's trades with replacement and build padded equity curves."""
    # Create validity mask for padded values
    max_trades = gpu_matrix.shape[1]
    # F7-c batch item b: n_permutations x max_trades is the shared allocation
    # for the WHOLE batch, so the padded max, not any single strategy's count,
    # is the cell-bound-relevant n_trades here.
    _check_cell_bound(n_permutations, max_trades)
    valid_mask = cp.arange(max_trades)[None, :] < valid_counts[:, None]

    # R#4a (DG12, Vince eq. 5.04/5.05): sample sequences WITH replacement —
    # n^q sequences, Monte-Carlo sampled rather than enumerated. A repeated
    # losing trade must be reachable within one path; a permutation of a
    # fixed multiset (the prior argsort-based draw) can never repeat an
    # outcome and always sums to the same terminal equity.
    perm_indices = _gpu_draw_trade_indices(valid_counts, n_permutations, max_trades)

    # MASSIVE VECTORIZATION: All strategies × all permutations at once
    # Shape: (n_strategies, n_permutations, max_trades)
    all_permuted = gpu_matrix[cp.arange(len(gpu_matrix))[:, None, None], perm_indices]

    # Positions beyond valid_count get a zero return, so the equity stays flat
    # there and leaves the running max, drawdowns and terminal equity untouched.
    all_permuted = cp.where(valid_mask[:, None, :], all_permuted, 0)

    # Vectorized equity curves for ALL strategies and permutations
    if is_log_returns:
        equity_curves = initial_capital * cp.cumprod(cp.exp(all_permuted), axis=2)
    else:
        equity_curves = initial_capital * cp.cumprod(1 + all_permuted, axis=2)

    # Prepend the initial capital as t=0 so a first-trade loss is measured as a
    # drawdown from the starting equity (mirrors the CPU path's eq_with_start).
    # Without this, running_max starts at the first trade and the opening drop is
    # invisible.
    start_column = cp.full((equity_curves.shape[0], equity_curves.shape[1], 1), initial_capital)
    return cp.concatenate([start_column, equity_curves], axis=2)


def _gpu_draw_trade_indices(valid_counts: "cp.ndarray", n_permutations: int, max_trades: int) -> "cp.ndarray":
    """Draw with-replacement trade indices (n_strategies, n_permutations, max_trades).

    Every strategy samples uniformly within ITS OWN ``valid_count`` trades: an
    index drawn from the batch-wide ``max_trades`` would reach a shorter
    strategy's zero padding and replay it as a fake flat trade. Full-length
    strategies keep the single shared draw ``randint(0, max_trades)``, so a
    batch of equal-length strategies consumes the RNG exactly as before; only
    the short ones get a second, per-strategy draw.
    """
    shared = cp.random.randint(0, max_trades, size=(n_permutations, max_trades))
    n_strategies = len(valid_counts)
    indices = cp.broadcast_to(shared, (n_strategies, n_permutations, max_trades)).copy()
    short_rows = cp.flatnonzero(valid_counts < max_trades)
    if short_rows.size > 0:
        short_counts = valid_counts[short_rows][:, None, None]
        uniform = cp.random.random_sample((int(short_rows.size), n_permutations, max_trades))
        # floor(u * n) lies in [0, n - 1] for u in [0, 1); the minimum only guards
        # a float rounding of u * n up to n.
        own = cp.minimum(cp.floor(uniform * short_counts).astype(indices.dtype), short_counts - 1)
        indices[short_rows] = own
    return indices


def _gpu_running_max_and_drawdowns(equity_curves: "cp.ndarray") -> Tuple["cp.ndarray", "cp.ndarray", "cp.ndarray"]:
    """Return (running_max, drawdowns, per-path max drawdowns) for every strategy at once."""
    # Vectorized drawdown calculation across all strategies simultaneously
    # Use efficient scan operation instead of accumulate for running maximum
    n_strategies, n_permutations, max_trades = equity_curves.shape

    # Implement running maximum using cummax-like operation
    # This approach is GPU-optimized and avoids the unsupported accumulate
    running_max = cp.empty_like(equity_curves)
    running_max[:, :, 0] = equity_curves[:, :, 0]

    # Efficient vectorized computation of running maximum
    for t in range(1, max_trades):
        running_max[:, :, t] = cp.maximum(running_max[:, :, t - 1], equity_curves[:, :, t])

    # Calculate drawdowns with proper handling of zero division
    drawdowns = cp.where(running_max > 0, (running_max - equity_curves) / running_max, 0.0)
    max_drawdowns = cp.max(drawdowns, axis=2)  # (n_strategies, n_permutations)
    return running_max, drawdowns, max_drawdowns


def _gpu_strategy_result(
    simulation: _GpuBatchSimulation, settings: _GpuResultSettings, i: int
) -> VinceDrawdownRiskResult:
    """Build the result of strategy ``i`` from the batch simulation arrays."""
    quantile_level = settings.quantile_level
    initial_capital = settings.initial_capital
    cagr_horizon_years = settings.cagr_horizon_years
    n_permutations = simulation.n_permutations
    strategy_drawdowns = simulation.max_drawdowns[i]

    # GPU-accelerated statistics. R#4b: max_dd is the MAX_DD_QUANTILE_LEVEL
    # quantile of the per-path distribution, never the raw maximum.
    max_dd = float(cp.percentile(strategy_drawdowns, MAX_DD_QUANTILE_LEVEL * 100))
    car = float(cp.percentile(strategy_drawdowns, quantile_level * 100))

    # F7: same exact order-statistic bounds as the CPU path. The rank
    # indices are pure scipy/numpy; only the sorted sample lives on GPU.
    host_drawdowns = cp.asnumpy(strategy_drawdowns)
    car_ci_lower, car_ci_upper = quantile_order_statistic_ci(host_drawdowns, quantile_level, settings.ci_level)
    max_dd_ci_lower, max_dd_ci_upper = quantile_order_statistic_ci(
        host_drawdowns, MAX_DD_QUANTILE_LEVEL, settings.ci_level
    )

    # Convert valid count to int for indexing and slicing
    valid_count = int(simulation.valid_counts[i])

    # Calculate ruin risk with validity mask. Column 0 is the prepended
    # initial capital, so the valid trade equity is columns 1..valid_count.
    valid_equity = simulation.equity_curves[i, :, 1 : valid_count + 1]
    min_equity = cp.min(valid_equity, axis=1)
    ruin_count = cp.sum(min_equity < initial_capital * settings.ruin_threshold)
    ruin_risk = float(ruin_count / n_permutations)

    # F7-c: CAGR is annualized over the caller-supplied window horizon,
    # never this strategy's trade count (valid_count) or the path count —
    # neither is a clock. Mirrors the CPU path.
    if cagr_horizon_years is not None:
        start_val, end_val = initial_capital, float(cp.mean(simulation.equity_curves[i, :, -1]))
        cagr = (end_val / start_val) ** (1 / cagr_horizon_years) - 1
    else:
        cagr = float("nan")

    rrr = float(cagr / car) if car > 0 and not np.isnan(cagr) else np.nan

    # Representative (worst) path, as on the CPU path: the permutation with the
    # largest max drawdown, over the prepended start column plus this strategy's
    # valid trade columns (0..valid_count), excluding the batch padding.
    worst_idx = int(cp.argmax(strategy_drawdowns))
    peaks = cp.asnumpy(simulation.running_max[i, worst_idx, : valid_count + 1])
    worst_drawdowns = cp.asnumpy(simulation.drawdowns[i, worst_idx, : valid_count + 1])

    return VinceDrawdownRiskResult(
        peaks=peaks,
        drawdowns=worst_drawdowns,
        max_dd=max_dd,
        car=car,
        rrr=rrr,
        ruin_risk=ruin_risk,
        quantile_level=quantile_level,
        ci_level=settings.ci_level,
        n_simulations=n_permutations,
        initial_capital=initial_capital,
        ruin_threshold=settings.ruin_threshold,
        returns_mode=settings.is_log_returns,
        max_dd_quantile_level=MAX_DD_QUANTILE_LEVEL,
        n_sims_target_ruin_risk=settings.n_sims_target_ruin_risk,
        n_sims_target_car=settings.n_sims_target_car,
        rank_error=settings.rank_error,
        n_sims_rationale=settings.n_sims_rationale,
        car_ci_lower=car_ci_lower,
        car_ci_upper=car_ci_upper,
        max_dd_ci_lower=max_dd_ci_lower,
        max_dd_ci_upper=max_dd_ci_upper,
        cagr=float(cagr),
        cagr_horizon_bars=settings.cagr_horizon_bars,
        cagr_horizon_years=cagr_horizon_years,
    )


def _vince_drawdown_risk_single(
    log_returns_array: np.ndarray,
    quantile_level: float,
    ci_level: float,
    error: float,
    cagr_horizon_bars: Optional[int],
    cagr_horizon_years: Optional[float],
    initial_capital: float,
    is_log_returns: bool,
    ruin_threshold: float,
    random_state: Optional[int],
) -> VinceDrawdownRiskResult:
    """Original single-array implementation for compatibility."""
    # 1) R#4c/F7: size n_sims per target estimator and validate it (see
    # _resolve_n_simulations). The old `n_sims == 0` bail-out is gone: a vanishing
    # ci_level rounds both targets to 0, which is now caught by the sufficiency
    # floor with a message that says which knob to move, instead of returning a
    # zeroed result that reads as a measured risk of nothing.
    (
        n_sims,
        n_sims_target_ruin_risk,
        n_sims_target_car,
        rank_error,
        n_sims_rationale,
    ) = _resolve_n_simulations(quantile_level, error, ci_level)

    n_trades = len(log_returns_array)
    _check_simulable(n_trades, n_sims)

    # 2) Generate equity curves and record minima
    if random_state is not None:
        np.random.seed(random_state)

    equity = _simulate_equity_paths(log_returns_array, n_sims, initial_capital, is_log_returns)
    running_max, drawdowns_matrix, path_max_dds = _path_running_max_and_drawdowns(equity)

    # 3) Aggregate per-path drawdowns across paths (GPU semantics). R#4b:
    # MAX_DD_QUANTILE_LEVEL quantile, never the raw (non-convergent) maximum.
    max_dd = float(np.quantile(path_max_dds, MAX_DD_QUANTILE_LEVEL))

    # 4) CAR quantile over the per-path max drawdown distribution
    car = float(np.quantile(path_max_dds, quantile_level))

    # 4b) F7/verdict C: the binomial sizing above buys RANK precision only, so
    # the VALUE uncertainty of each reported quantile is surfaced exactly, with a
    # distribution-free order-statistic interval over the same path sample.
    car_ci_lower, car_ci_upper = quantile_order_statistic_ci(path_max_dds, quantile_level, ci_level)
    max_dd_ci_lower, max_dd_ci_upper = quantile_order_statistic_ci(path_max_dds, MAX_DD_QUANTILE_LEVEL, ci_level)

    # 5) Representative (worst) path peaks/drawdowns
    worst_idx = int(path_max_dds.argmax())
    peaks = running_max[worst_idx]
    dd = drawdowns_matrix[worst_idx]

    # 6) CAGR over the caller-supplied window horizon (NaN when none was supplied)
    cagr = _window_cagr(equity, initial_capital, cagr_horizon_years)

    # 7) RRR
    rrr = float(cagr / car) if car > 0 and not np.isnan(cagr) else np.nan

    # 8) Ruin risk — minimum trade equity per path (exclude the prepended start col)
    min_equity = equity[:, 1:].min(axis=1)
    ruin_risk = float(np.sum(min_equity < initial_capital * ruin_threshold)) / n_sims

    # 9) Time-under-water (TUW)
    tuw_p50, tuw_p95, tuw_max = _time_under_water_stats(drawdowns_matrix)

    return VinceDrawdownRiskResult(
        peaks=peaks,
        drawdowns=dd,
        max_dd=max_dd,
        car=car,
        rrr=rrr,
        ruin_risk=ruin_risk,
        quantile_level=quantile_level,
        ci_level=ci_level,
        n_simulations=n_sims,
        initial_capital=initial_capital,
        ruin_threshold=ruin_threshold,
        returns_mode=is_log_returns,
        path_max_dds_distribution=path_max_dds.copy(),
        tuw_p50=tuw_p50,
        tuw_p95=tuw_p95,
        tuw_max=tuw_max,
        max_dd_quantile_level=MAX_DD_QUANTILE_LEVEL,
        n_sims_target_ruin_risk=n_sims_target_ruin_risk,
        n_sims_target_car=n_sims_target_car,
        rank_error=rank_error,
        n_sims_rationale=n_sims_rationale,
        car_ci_lower=car_ci_lower,
        car_ci_upper=car_ci_upper,
        max_dd_ci_lower=max_dd_ci_lower,
        max_dd_ci_upper=max_dd_ci_upper,
        cagr=float(cagr),
        cagr_horizon_bars=cagr_horizon_bars,
        cagr_horizon_years=cagr_horizon_years,
    )


def _check_simulable(n_trades: int, n_sims: int) -> None:
    """Reject an empty trade series and an oversized simulation allocation."""
    if n_trades == 0:
        raise ValueError(
            "log_returns_array is empty: a drawdown/ruin distribution cannot be simulated from zero trades. "
            "Filter empty series at the call site rather than reporting max_dd=0/ruin_risk=0 for them."
        )
    # F7-c batch item b: MAX_N_SIMULATIONS caps paths only; this catches an
    # unusually large n_trades at a path count that alone stays under it.
    _check_cell_bound(n_sims, n_trades)


def _window_cagr(equity: np.ndarray, initial_capital: float, cagr_horizon_years: Optional[float]) -> float:
    """Annualized growth of the mean terminal equity over the window horizon."""
    # F7-c: CAGR is annualized over the caller-supplied WINDOW horizon, never
    # n_trades (how many trades this array happens to hold — a property of the
    # trade series, not a clock) or n_sims (how many paths were drawn, which
    # elapses no time at all). A resampled path replays every trade in the
    # array once, but those trades were placed somewhere across the calibration
    # window; the window's bar span is what elapsed. When the caller supplied
    # no horizon at all, cagr/rrr are reported as NaN rather than guessed.
    if cagr_horizon_years is not None:
        start_val, end_val = initial_capital, float(np.mean(equity[:, -1]))
        cagr = (end_val / start_val) ** (1 / cagr_horizon_years) - 1
    else:
        cagr = float("nan")
    return cagr


def _simulate_equity_paths(
    log_returns_array: np.ndarray, n_sims: int, initial_capital: float, is_log_returns: bool
) -> np.ndarray:
    """Resample the trades with replacement; return equity paths (n_sims, n_trades + 1)."""
    n_trades = len(log_returns_array)
    # Per-path drawdown, fully vectorized over simulations: compute drawdown WITHIN
    # each path and never across path boundaries (a concatenated cummax would let one
    # path's peak bleed into the next path, inflating max_dd and car). R#4a (DG12,
    # Vince eq. 5.04/5.05): sample sequences WITH replacement (n^q sequences,
    # Monte-Carlo sampled) — a fixed-multiset permutation can never repeat a losing
    # outcome and, because log returns are additive, always sums to the same
    # terminal equity regardless of order.
    perm_indices = np.random.randint(0, n_trades, size=(n_sims, n_trades))
    permuted = log_returns_array[perm_indices]  # (n_sims, n_trades)
    if is_log_returns:
        equity = initial_capital * np.cumprod(np.exp(permuted), axis=1)
    else:
        equity = initial_capital * np.cumprod(1 + permuted, axis=1)

    # Prepend starting capital so a first-trade loss registers as a drawdown.
    start_col = np.full((n_sims, 1), initial_capital)
    return np.concatenate([start_col, equity], axis=1)  # (n_sims, n_trades + 1)


def _path_running_max_and_drawdowns(equity: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (running_max, drawdowns_matrix, per-path max drawdown) for equity paths."""
    running_max = np.maximum.accumulate(equity, axis=1)
    # Guard division by zero exactly as the GPU path does (running_max can only hit 0
    # with non-positive capital or a -100% simple return).
    drawdowns_matrix = np.where(running_max > 0, (running_max - equity) / running_max, 0.0)
    path_max_dds = drawdowns_matrix.max(axis=1)  # (n_sims,)
    return running_max, drawdowns_matrix, path_max_dds


def _time_under_water_stats(drawdowns_matrix: np.ndarray) -> Tuple[float, float, float]:
    """Return the (p50, p95, max) of the longest consecutive underwater stretch per path."""
    # dd[t] > 0 means equity is below its running peak at bar t.
    # drawdowns_matrix shape: (n_sims, n_trades + 1); column 0 is always 0.0 (start).
    under_water = (drawdowns_matrix > 0).astype(np.int8)  # (n_sims, n_trades + 1)
    path_max_tuws = _compute_max_run_length(under_water)  # (n_sims,)

    tuw_p50 = float(np.percentile(path_max_tuws, 50))
    tuw_p95 = float(np.percentile(path_max_tuws, 95))
    tuw_max = float(np.max(path_max_tuws))
    return tuw_p50, tuw_p95, tuw_max


def _compute_max_run_length(binary_matrix: np.ndarray) -> np.ndarray:
    """Compute the maximum consecutive-True run length for each row of a 2D binary matrix.

    Args:
        binary_matrix: Shape (n_rows, n_cols), dtype int8. 1 = True, 0 = False.

    Returns:
        Array of shape (n_rows,) with the max run length per row.
    """
    n_rows, n_cols = binary_matrix.shape
    max_runs = np.zeros(n_rows, dtype=np.int32)
    current_runs = np.zeros(n_rows, dtype=np.int32)

    for col in range(n_cols):
        col_vals = binary_matrix[:, col]
        current_runs = np.where(col_vals == 1, current_runs + 1, 0)
        max_runs = np.maximum(max_runs, current_runs)

    return max_runs


def create_empirical_distribution(
    log_returns_series: np.ndarray, n_clusters: int = 10, random_state: int = 42
) -> EmpiricalDistributionResult:
    """
    Create empirical distribution using K-means clustering on log returns

    Args:
        log_returns_series: 1D array of log returns for a single system
        n_clusters: Number of clusters for K-means
        random_state: Random state for K-means clustering

    Returns:
        EmpiricalDistributionResult containing clustering information

    Process:
    1. Apply K-means clustering to log returns (the partition, its seed and its probabilities)
    2. Calculate empirical probabilities: P_i = n_i / n_total
    3. Centre each cluster on the ARITHMETIC mean of its trades' simple returns, as Vince's
       scenarios are arithmetic P&L; the centre is stored in log space, log(1 + mean(exp(r) - 1)),
       so that ``compute_joint_hpr`` (log in, simple inside) recovers that arithmetic mean exactly
    4. Return cluster information for scenario generation
    """
    if len(log_returns_series) == 0:
        raise ValueError("Log returns series cannot be empty")

    # Minimum data validation for meaningful clustering
    if len(log_returns_series) < 20:
        raise ValueError(
            f"Empirical distribution requires minimum 20 observations for meaningful clustering, "
            f"got {len(log_returns_series)}. K-means with fewer points produces arbitrary cluster assignments."
        )

    if len(log_returns_series) < 3 * n_clusters:
        warnings.warn(
            f"Creating {n_clusters} clusters from {len(log_returns_series)} observations may produce "
            f"unreliable empirical probabilities. Consider reducing n_clusters or increasing sample size.",
            UserWarning,
            stacklevel=2,
        )

    # Reshape for sklearn
    X = log_returns_series.reshape(-1, 1)

    # Adjust n_clusters if we have fewer data points
    n_clusters_used = min(n_clusters, len(log_returns_series))

    # Apply K-means clustering
    kmeans = KMeans(n_clusters=n_clusters_used, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(X)
    simple_returns = np.expm1(log_returns_series)
    cluster_centers = np.array([np.log1p(np.mean(simple_returns[cluster_labels == k])) for k in range(n_clusters_used)])

    # Calculate empirical probabilities
    unique_labels, counts = np.unique(cluster_labels, return_counts=True)
    probabilities = counts / len(log_returns_series)

    return EmpiricalDistributionResult(
        centers=cluster_centers,
        probabilities=probabilities,
        labels=cluster_labels,
        n_clusters_used=n_clusters_used,
        n_data_points=len(log_returns_series),
        random_state=random_state,
    )


def generate_scenario_combinations(
    distributions: List[EmpiricalDistributionResult], max_combinations: int = 10000
) -> List[ScenarioCombination]:
    """
    Generate all possible scenario combinations across systems

    Args:
        distributions: List of empirical distributions (one per system)
        max_combinations: Maximum number of combinations to generate

    Returns:
        List of ScenarioCombination objects with scenario information
    """
    # Get cluster counts for each system
    cluster_counts = [len(dist.centers) for dist in distributions]
    total_combinations = np.prod(cluster_counts)

    if total_combinations > max_combinations:
        validation_logger.log_progress(f"Warning: {total_combinations} combinations exceed limit of {max_combinations}")
        # Could implement sampling here, for now we'll take all

    combinations = []

    # Generate all combinations using itertools.product
    indices_ranges = [range(count) for count in cluster_counts]

    for combo_indices in product(*indices_ranges):
        scenario_values = []
        joint_probability = 1.0

        for sys_idx, cluster_idx in enumerate(combo_indices):
            # Get centroid value and probability for this cluster
            centroid = distributions[sys_idx].centers[cluster_idx]
            prob = distributions[sys_idx].probabilities[cluster_idx]

            scenario_values.append(centroid)
            joint_probability *= prob

        combinations.append(
            ScenarioCombination(
                scenario_values=np.array(scenario_values),
                joint_probability=joint_probability,
                system_indices=list(combo_indices),
            )
        )

    return combinations


def compute_joint_hpr(
    f_vector: np.ndarray, scenario_log_returns: np.ndarray, largest_log_loss_vector: np.ndarray
) -> float:
    """
    Compute Vince's joint HPR for a multi-system scenario.

    Same input convention as ``metrics.compute_hpr``: scenario values and largest losses arrive
    in LOG space and are converted to SIMPLE returns before the book's linear formula, which is
    defined on arithmetic P&L (*The Mathematics of Money Management*, 1992).

    Args:
        f_vector: Position size fractions for each system (where f=1 means 100% capital)
        scenario_log_returns: Log return values for each system in this scenario
        largest_log_loss_vector: Largest loss of each system as a positive LOG magnitude

    Returns:
        Joint HPR value for this scenario

    Formula:
        s_i = exp(log_return_i) - 1,  L_i = 1 - exp(-largest_log_loss_i)  (biggest simple loss)
        HPR_joint = 1 + ∑ᵢ fᵢ × (s_i / L_i)
    """
    simple_returns = np.expm1(scenario_log_returns)
    largest_simple_losses = -np.expm1(-largest_log_loss_vector)
    return 1.0 + np.sum(f_vector * (simple_returns / largest_simple_losses))


def compute_account_hprs(
    log_returns_matrix: np.ndarray, f_vector: np.ndarray, largest_log_loss_vector: np.ndarray
) -> np.ndarray:
    """
    Per-trade HPR of the sized account: Vince's joint HPR applied to every trade row.

    This is the account the f vector actually trades, so every drawdown/risk check that evaluates
    or constrains an f runs on ``log(compute_account_hprs(...))`` (Vince measures the risk of an f
    on the equity curve built from that f's HPRs), never on ``f * log_return``.

    Args:
        log_returns_matrix: 2D array, rows = trades, columns = systems (log returns)
        f_vector: Position size fractions for each system
        largest_log_loss_vector: Largest loss of each system as a positive LOG magnitude

    Returns:
        1D array of account HPRs, one per trade row: 1 + sum_k f_k * s_tk / L_k with
        s = exp(log_return) - 1 and L_k = 1 - exp(-largest_log_loss_k). Values <= 0 mean ruin.
    """
    simple_returns = np.expm1(log_returns_matrix)
    largest_simple_losses = -np.expm1(-largest_log_loss_vector)
    return 1.0 + (simple_returns / largest_simple_losses) @ f_vector


def compute_empirical_ghpr(
    scenario_combinations: List[ScenarioCombination], f_vector: np.ndarray, largest_log_loss_vector: np.ndarray
) -> float:
    """
    Calculate empirical GHPR using probability-weighted scenarios with log returns

    Args:
        scenario_combinations: List of ScenarioCombination objects with joint probabilities
        f_vector: Position size fractions for each system (where f=1 means 100% capital)
        largest_log_loss_vector: Largest loss of each system as a positive log magnitude

    Returns:
        Empirical GHPR = ∏ₖ HPRₖ^probₖ

    Where:
    - Each HPR is the book HPR of the scenario (log inputs converted to simple, see compute_joint_hpr)
    - Each HPR is raised to its empirical probability P_i
    - Joint probabilities come from K-means clustering
    """
    ghpr = 1.0

    for combo in scenario_combinations:
        # Book HPR of this scenario (log inputs converted to simple inside)
        hpr = compute_joint_hpr(f_vector, combo.scenario_values, largest_log_loss_vector)

        # Weight by empirical probability
        if hpr > 0:
            ghpr *= hpr**combo.joint_probability
        else:
            return 0.0  # Ruin scenario

    return ghpr


def simulate_aggregate_equity(
    f_vector: np.ndarray,
    scenario_combinations: List[ScenarioCombination],
    largest_log_loss_vector: np.ndarray,
    initial_capital: float = 10000,
) -> np.ndarray:
    """
    Simulate aggregate equity curve using empirical scenario probabilities and log returns

    Args:
        f_vector: Position size fractions for each system (where f=1 means 100% capital)
        scenario_combinations: List of ScenarioCombination objects with joint probabilities
        largest_log_loss_vector: Largest loss of each system as a positive log magnitude
        initial_capital: Starting capital

    Returns:
        Simulated equity curve array

    Process:
    1. For each scenario, calculate the book HPR (log inputs converted to simple inside)
    2. Weight each scenario by its empirical probability
    3. Simulate equity progression over time
    """
    n_scenarios = len(scenario_combinations)
    equity_curve = np.zeros(n_scenarios + 1)
    equity_curve[0] = initial_capital

    for i, combo in enumerate(scenario_combinations):
        # Book HPR of this scenario (log inputs converted to simple inside)
        hpr = compute_joint_hpr(f_vector, combo.scenario_values, largest_log_loss_vector)

        # Update equity (weighted by probability for realistic simulation)
        equity_curve[i + 1] = equity_curve[i] * hpr

    return equity_curve


def _portfolio_ghpr_objective(
    f_vector: np.ndarray,
    scenario_combinations: List[ScenarioCombination],
    largest_log_loss_vector: np.ndarray,
    log_returns_matrix: np.ndarray,
    car_confidence: float,
    ruin_threshold: float,
    random_state: int,
    use_car: bool,
    max_dd_threshold: float,
) -> float:
    """
    Objective: maximize empirical GHPR = ∏ₖ HPRₖ^probₖ
    Returns negative value for minimization algorithms

    A candidate f_vector summing above 1.0 is divided by its sum before scoring
    (total allocation capped at 1), so an element can be scored below the lower f_bound.

    No try/except here (F7-c): the sizing configuration was already validated
    once above, so anything raised inside this loop is a genuine error, not an
    admissibility question, and must propagate rather than be scored as a 1e6
    penalty indistinguishable from a real ruin/constraint violation.
    """
    # Normalize f_vector if sum > 1
    f_sum = np.sum(f_vector)
    if f_sum > 1.0:
        f_vector = f_vector / f_sum

    # Calculate empirical GHPR
    ghpr = compute_empirical_ghpr(scenario_combinations, f_vector, largest_log_loss_vector)

    if ghpr <= 0:
        return 1e6  # Large penalty for ruin

    # Same constraint as _build_optimal_f_result: risk <= max_dd_threshold is feasible, above it is penalized.
    risk = _portfolio_account_risk(
        f_vector, largest_log_loss_vector, log_returns_matrix, car_confidence, ruin_threshold, random_state, use_car
    )
    if risk > max_dd_threshold:
        return 1e6

    # Return negative GHPR (for minimization)
    return -(ghpr - 1.0)


def _portfolio_account_risk(
    f_vector: np.ndarray,
    largest_log_loss_vector: np.ndarray,
    log_returns_matrix: np.ndarray,
    car_confidence: float,
    ruin_threshold: float,
    random_state: int,
    use_car: bool,
) -> float:
    """CAR (``use_car``) or MaxDD of the sized account's HPR equity path; 1.0 when a trade ruins it.

    Vince measures the risk of an f on the equity curve built from that f's HPRs, so the path is
    ``log(compute_account_hprs(...))``, never ``f * log_return``.
    """
    account_hprs = compute_account_hprs(log_returns_matrix, f_vector, largest_log_loss_vector)
    if np.any(account_hprs <= 0):
        return 1.0
    [vince_result] = vince_drawdown_risk(
        [np.log(account_hprs)],
        quantile_level=car_confidence,
        is_log_returns=True,
        ruin_threshold=ruin_threshold,
        random_state=random_state,  # Same paths for every f, so the risk is continuous in f
    )
    return float(vince_result.car if use_car else vince_result.max_dd)


# SLSQP meets an active inequality only to about 1e-6, so it targets max_dd_threshold minus this
# margin; the f it returns then passes the exact check of constraint_satisfied and of the GA penalty.
SLSQP_FEASIBILITY_MARGIN = 1e-5


def _risk_headroom(f_vector: np.ndarray, max_dd_threshold: float, *risk_args) -> float:
    """SLSQP inequality ``max_dd_threshold - risk(f) >= 0`` (less the solver margin): the objective's constraint."""
    return max_dd_threshold - SLSQP_FEASIBILITY_MARGIN - _portfolio_account_risk(f_vector, *risk_args)


def _negative_ghpr(
    f_vector: np.ndarray, scenario_combinations: List[ScenarioCombination], largest_log_loss_vector: np.ndarray
) -> float:
    """SLSQP objective: -(GHPR - 1), with the same ruin penalty as _portfolio_ghpr_objective."""
    ghpr = compute_empirical_ghpr(scenario_combinations, f_vector, largest_log_loss_vector)
    return 1e6 if ghpr <= 0 else -(ghpr - 1.0)


def _validate_optimal_f_arguments(n_clusters: int, f_bounds: Tuple[float, float]) -> None:
    """Reject invalid cluster counts and position-size bounds."""
    if n_clusters < 1:
        raise ValueError(f"n_clusters must be at least 1, got {n_clusters}")

    if len(f_bounds) != 2 or f_bounds[0] > f_bounds[1]:
        raise ValueError(f"f_bounds must be a tuple (min_f, max_f) where min_f <= max_f, got {f_bounds}")

    # Ensure f_bounds are non-negative
    if f_bounds[0] < 0 or f_bounds[1] < 0:
        raise ValueError(f"f_bounds values must be non-negative, got {f_bounds}")


def _validate_optimal_f_sample_size(n_trades: int) -> None:
    """Reject empty matrices and samples too small for reliable position sizing."""
    if n_trades == 0:
        raise ValueError("Log returns matrix cannot be empty")

    # Minimum sample size validation for reliable position sizing
    if n_trades < 20:
        raise ValueError(
            f"Position sizing requires minimum 20 trades for statistical reliability, "
            f"got {n_trades}. Fewer trades lead to severe overfitting to noise rather than signal."
        )


def _reject_negative_expectancy(log_returns_matrix: np.ndarray) -> None:
    """Reject systems with no profit potential."""
    for k in range(log_returns_matrix.shape[1]):
        system_log_returns = log_returns_matrix[:, k]
        mean_log_return = np.mean(system_log_returns)
        max_log_return = np.max(system_log_returns)

        # Reject if system has negative mean AND no positive trades
        if mean_log_return <= 0 and max_log_return <= 0:
            raise ValueError(
                f"System {k + 1} has negative expectancy (mean={mean_log_return:.4f}, max={max_log_return:.4f}). No optimization possible."
            )


def _validate_sizing_configuration(car_confidence: float, n_trades: int) -> None:
    """Validate once the sizing configuration derived from ``car_confidence``."""
    # F7-c batch item c: the sizing configuration derived from car_confidence
    # (quantile_level/ci_level/error/n_simulations) is INVARIANT across every
    # candidate f_vector the optimizer tries -- only the DATA (portfolio_log_returns)
    # changes per candidate, never car_confidence, ruin_threshold or random_state.
    # Validating it ONCE here, through the same resolvers vince_drawdown_risk runs
    # at its own entry point, surfaces a bad car_confidence immediately instead of
    # being caught inside the loop and silently downgrading every one of the
    # (possibly thousands of) per-candidate calls to a 1e6 penalty.
    #
    # F7-c fix (b): this must resolve the EXACT (quantile_level, ci_level) pair
    # the loop's vince_drawdown_risk calls resolve at runtime. The loop below
    # (:1388-1394 and :1473-1479) passes only quantile_level=car_confidence and
    # never an explicit confidence/ci_level, so ci_level resolves from vince's
    # own `confidence` default -- NOT from car_confidence itself. Resolving
    # (car_confidence, car_confidence) here instead validates a pair the loop
    # never actually runs, and can falsely reject an admissible car_confidence
    # (e.g. 0.998 resolves to a legal ci=0.95 pair at runtime, but an illegal
    # ci=0.998 pair under the old self-conflated pre-check).
    _quantile_level, _ci_level = _resolve_levels(0.95, car_confidence, None)
    _resolved_error = _resolve_rank_error(_quantile_level, None)
    _resolved_n_sims = _resolve_n_simulations(_quantile_level, _resolved_error, _ci_level)[0]
    # F7-c fix (c): MAX_N_SIMULATIONS alone caps PATHS, not (paths x trades)
    # CELLS -- see _check_cell_bound. n_trades is already known here, so an
    # over-cell configuration must raise upfront too, as promised above.
    _check_cell_bound(_resolved_n_sims, n_trades)


def _optimize_f_genetic(
    n_systems: int,
    f_bounds: Tuple[float, float],
    genetic_config: GeneticConfig,
    objective_args: Tuple,
) -> Tuple[np.ndarray, bool]:
    """Optimize the f vector with the PyGAD genetic algorithm (multi-asset)."""
    # Use genetic algorithm for multi-asset
    validation_logger.log_progress("Using genetic algorithm optimization...")

    # Define parameter bounds
    gene_space = [{"low": f_bounds[0], "high": f_bounds[1]} for _ in range(n_systems)]

    ga_instance = pygad.GA(
        num_generations=genetic_config.num_generations,
        num_parents_mating=genetic_config.num_parents_mating,
        fitness_func=lambda ga_instance, solution, solution_idx: -_portfolio_ghpr_objective(solution, *objective_args),
        sol_per_pop=genetic_config.sol_per_pop,
        num_genes=n_systems,
        gene_space=gene_space,
        parent_selection_type=genetic_config.parent_selection_type,
        keep_parents=genetic_config.keep_parents,
        crossover_type=genetic_config.crossover_type,
        mutation_type=genetic_config.mutation_type,
        mutation_percent_genes=genetic_config.mutation_percent_genes,
        suppress_warnings=genetic_config.suppress_warnings,
        random_seed=genetic_config.random_seed,
    )

    ga_instance.run()
    solution, solution_fitness, _ = ga_instance.best_solution()
    return solution, ga_instance.run_completed


def _optimize_f_scipy(
    n_systems: int,
    f_bounds: Tuple[float, float],
    objective_args: Tuple,
) -> Tuple[np.ndarray, bool]:
    """Optimize the f vector with SciPy SLSQP.

    The drawdown constraint is passed to SLSQP as an inequality on the sized account's risk (the
    same feasible set the GA's penalty in _portfolio_ghpr_objective encodes): a flat penalty gives
    SLSQP no gradient, so an infeasible start would never move.
    """
    # Use scipy optimization
    validation_logger.log_progress("Using scipy optimization...")
    (
        scenario_combinations,
        largest_log_loss_vector,
        log_returns_matrix,
        car_confidence,
        ruin_threshold,
        random_state,
        use_car,
        max_dd_threshold,
    ) = objective_args

    # Initial guess
    x0 = np.ones(n_systems) / n_systems * 0.1

    # Constraints: sum of f <= 1, risk of the sized account <= max_dd_threshold
    constraints = [
        {"type": "ineq", "fun": lambda x: 1.0 - np.sum(x)},  # sum <= 1
        {
            "type": "ineq",
            "fun": _risk_headroom,
            "args": (
                max_dd_threshold,
                largest_log_loss_vector,
                log_returns_matrix,
                car_confidence,
                ruin_threshold,
                random_state,
                use_car,
            ),
        },
    ]
    bounds = [f_bounds for _ in range(n_systems)]

    result = minimize(
        _negative_ghpr,
        x0,
        args=(scenario_combinations, largest_log_loss_vector),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000},
    )

    return result.x, result.success


def _build_optimal_f_result(
    optimal_f_vector: np.ndarray,
    success: bool,
    optimization_method_used: str,
    log_returns_matrix: np.ndarray,
    scenario_combinations: List[ScenarioCombination],
    largest_log_loss_vector: np.ndarray,
    empirical_distributions: List[EmpiricalDistributionResult],
    car_confidence: float,
    ruin_threshold: float,
    random_state: int,
    use_car: bool,
    max_dd_threshold: float,
) -> OptimalFResult:
    """Normalize the solution, evaluate its final constraint, and package the result.

    A raw f vector summing above 1.0 is divided by its sum (total allocation capped at 1),
    so a returned element can fall below the lower f_bounds value: f_bounds bounds the
    search, not the returned allocation.
    """
    n_systems = log_returns_matrix.shape[1]
    # Calculate final metrics
    try:
        # Normalize final solution
        if np.sum(optimal_f_vector) > 1.0:
            optimal_f_vector = optimal_f_vector / np.sum(optimal_f_vector)

        # Calculate final GHPR and equity curve
        final_ghpr = compute_empirical_ghpr(scenario_combinations, optimal_f_vector, largest_log_loss_vector)
        equity_curve = simulate_aggregate_equity(optimal_f_vector, scenario_combinations, largest_log_loss_vector)

        # Final constraint validation on the sized account's HPR equity path (same as the objective)
        account_hprs = compute_account_hprs(log_returns_matrix, optimal_f_vector, largest_log_loss_vector)
        if np.any(account_hprs <= 0):
            raise ValueError("The optimal f vector ruins the account: a trade has HPR <= 0")
        vince_results = vince_drawdown_risk(
            [np.log(account_hprs)],
            quantile_level=car_confidence,
            is_log_returns=True,  # Log returns, not P&L values
            ruin_threshold=ruin_threshold,
            random_state=random_state,  # Use consistent random state
        )
        vince_result = vince_results[0]  # Extract single result
        if use_car:
            final_constraint = vince_result.car
            constraint_type = f"CAR({car_confidence:.0%})"
            final_ruin_risk = vince_result.ruin_risk
        else:
            final_constraint = vince_result.max_dd
            constraint_type = "MaxDD"
            final_ruin_risk = None

        return OptimalFResult(
            optimal_f_vector=optimal_f_vector,
            optimal_ghpr=final_ghpr,
            success=success,
            n_systems=n_systems,
            n_scenarios_total=len(scenario_combinations),
            constraint_satisfied=final_constraint <= max_dd_threshold,
            constraint_value=final_constraint,
            constraint_threshold=max_dd_threshold,
            constraint_type=constraint_type,
            ruin_risk=final_ruin_risk,
            total_return=(equity_curve[-1] / equity_curve[0]) - 1 if len(equity_curve) > 0 else 0.0,
            f_sum=np.sum(optimal_f_vector),
            empirical_distributions=empirical_distributions,
            largest_log_loss_vector=largest_log_loss_vector,
            aggregate_equity_curve=equity_curve,
            optimization_method=optimization_method_used,
            error=None,
        )

    except Exception as e:
        return OptimalFResult(
            optimal_f_vector=optimal_f_vector,
            optimal_ghpr=0.0,
            success=False,
            n_systems=n_systems,
            n_scenarios_total=len(scenario_combinations),
            constraint_satisfied=False,
            constraint_value=0.0,
            constraint_threshold=max_dd_threshold,
            constraint_type="MaxDD",
            ruin_risk=None,
            total_return=0.0,
            f_sum=np.sum(optimal_f_vector),
            empirical_distributions=empirical_distributions,
            largest_log_loss_vector=largest_log_loss_vector,
            aggregate_equity_curve=np.array([]),
            optimization_method=optimization_method_used,
            error=str(e),
        )


def find_optimal_f(
    log_returns_matrix: np.ndarray,
    n_clusters: int = 10,
    max_dd_threshold: float = 0.2,
    f_bounds: Tuple[float, float] = (0.01, 1.0),
    use_car: bool = False,
    car_confidence: float = 0.95,
    ruin_threshold: float = 0.5,
    optimization_method: str = "genetic",
    random_state: int = 42,
    genetic_config: Optional[GeneticConfig] = None,
) -> OptimalFResult:
    """
    Unified position sizing function for single or multi-asset optimization using log returns

    Args:
        log_returns_matrix: 2D array where columns = systems, rows = trades (log returns)
        n_clusters: K-means clusters per system
        max_dd_threshold: Risk constraint (MaxDD or CAR)
        f_bounds: (min_f, max_f) bounds for individual position sizes (max can be 1.0 = 100% capital)
        use_car: Use CAR instead of MaxDD constraint
        car_confidence: Confidence level for CAR calculation
        ruin_threshold: Fraction of initial capital defining ruin
        optimization_method: 'genetic' or 'scipy'
        random_state: Random state for K-means clustering
        genetic_config: Configuration for genetic algorithm (if None, uses default)

    Returns:
        OptimalFResult with optimization results

    Note:
        ``f_bounds`` bounds the search, not the returned allocation. When the raw f
        vector sums above 1.0 it is divided by its sum (total allocation capped at 1),
        so a returned f can fall below the lower ``f_bounds`` value.
    """
    # Set default genetic config if none provided
    if genetic_config is None:
        genetic_config = GeneticConfig.for_production()
    # Input validation
    _validate_optimal_f_arguments(n_clusters, f_bounds)

    # Ensure 2D matrix
    if log_returns_matrix.ndim == 1:
        log_returns_matrix = log_returns_matrix.reshape(-1, 1)

    n_trades, n_systems = log_returns_matrix.shape

    _validate_optimal_f_sample_size(n_trades)

    if n_trades < 50:
        warnings.warn(
            f"Position sizing with {n_trades} trades may overfit to sample characteristics. "
            f"Recommended minimum: 50-100 trades for stable position size estimates.",
            UserWarning,
            stacklevel=2,
        )

    # Check for negative expectancy - reject systems with no profit potential
    _reject_negative_expectancy(log_returns_matrix)

    # Calculate largest log loss vector (largest loss per system)
    largest_log_loss_vector = np.array(
        [
            float(-np.min(log_returns_matrix[:, k])) if np.min(log_returns_matrix[:, k]) < 0 else 1.0
            for k in range(n_systems)
        ]
    )

    # Create empirical distributions for each system
    validation_logger.log_progress(f"Creating empirical distributions with {n_clusters} clusters per system...")

    # Create empirical distributions for each system
    empirical_distributions = []
    for k, log_returns_series in enumerate(log_returns_matrix.T):
        dist = create_empirical_distribution(log_returns_series, n_clusters=n_clusters, random_state=random_state)
        empirical_distributions.append(dist)
        # Only show details for first system to reduce logging
        if k == 0:
            validation_logger.log_progress(f"System {k + 1}: {len(np.nonzero(dist.probabilities)[0])} active clusters")

    # Generate scenario combinations
    validation_logger.log_progress("Generating scenario combinations...")
    scenario_combinations = generate_scenario_combinations(empirical_distributions, max_combinations=10000)
    validation_logger.log_progress(f"Generated {len(scenario_combinations)} scenario combinations")

    _validate_sizing_configuration(car_confidence, n_trades)

    # Positional arguments of _portfolio_ghpr_objective after the f_vector
    objective_args = (
        scenario_combinations,
        largest_log_loss_vector,
        log_returns_matrix,
        car_confidence,
        ruin_threshold,
        random_state,
        use_car,
        max_dd_threshold,
    )

    # Optimization
    if optimization_method == "genetic" and n_systems > 1:
        optimal_f_vector, success = _optimize_f_genetic(n_systems, f_bounds, genetic_config, objective_args)
        optimization_method_used = "Genetic Algorithm (PyGAD)"
    else:
        optimal_f_vector, success = _optimize_f_scipy(n_systems, f_bounds, objective_args)
        optimization_method_used = "SciPy SLSQP"

    return _build_optimal_f_result(
        optimal_f_vector,
        success,
        optimization_method_used,
        log_returns_matrix,
        scenario_combinations,
        largest_log_loss_vector,
        empirical_distributions,
        car_confidence,
        ruin_threshold,
        random_state,
        use_car,
        max_dd_threshold,
    )


# Simple helper functions for backward compatibility (no dict returns)
def kelly_fraction(win_prob: float, avg_win: float, avg_loss: float) -> float:
    """
    Calculate Kelly fraction for position sizing
    """
    if avg_loss <= 0:
        raise ValueError("Average loss must be positive")
    if not 0 <= win_prob <= 1:
        raise ValueError("Win probability must be between 0 and 1")

    b = avg_win / avg_loss
    return (b * win_prob - (1 - win_prob)) / b


def confidence_weighted_f(base_f: float, confidence: float, max_f: float = 1.0) -> float:
    """
    Apply confidence weighting to base position size
    """
    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1")

    weighted_f = base_f * confidence
    return min(weighted_f, max_f)
