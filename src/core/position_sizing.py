"""
Position Sizing Module

Implements Ralph Vince's Leverage Space Model (LSM) with empirical distribution approach.
Uses K-means clustering to create scenario distributions and combinatorial optimization.
"""

from typing import Tuple, Dict, List, Any, Union, Optional
import numpy as np
import pandas as pd
from itertools import product
from scipy.stats import norm

# Direct imports - assume libraries are available
from sklearn.cluster import KMeans
import pygad
from scipy.optimize import minimize
import warnings


# Import result objects for type safety
from .result_types.position_sizing_results import (
    VinceDrawdownRiskResult,
    EmpiricalDistributionResult,
    OptimalFResult,
    ScenarioCombination
)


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
        suppress_warnings: bool = True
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
    
    @classmethod
    def for_testing(cls) -> 'GeneticConfig':
        """Create a fast configuration suitable for testing."""
        return cls(
            num_generations=10,
            sol_per_pop=15,
            num_parents_mating=5,
            keep_parents=1,
            suppress_warnings=True
        )
    
    @classmethod
    def for_production(cls) -> 'GeneticConfig':
        """Create a thorough configuration for production use."""
        return cls(
            num_generations=100,
            sol_per_pop=50,
            num_parents_mating=20,
            keep_parents=2,
            suppress_warnings=True
        )


def vince_drawdown_risk(
    log_returns_array: np.ndarray,
    confidence: float = 0.95,
    error: float = 0.01,
    periods_per_year: int = 365,
    initial_capital: float = 10000.0,
    returns: bool = True,
    ruin_threshold: float = 0.5,
    random_state: Optional[int] = None
) -> VinceDrawdownRiskResult:
    """
    Unified Vince drawdown engine with ruin risk.

    Given a P/L series, this function:
      1) Estimates required Monte Carlo runs for ±error at confidence.
      2) Generates permuted equity curves and tracks each sim's min equity.
      3) Computes drawdown metrics on the stacked series.
      4) Calculates ruin risk: fraction of simulations below threshold.

    Args:
        log_returns_array: np.ndarray of per-period log returns.
        confidence: quantile for CAR (same as percentile constraint).
        error: ±error margin for CAR estimate.
        periods_per_year: bars per year (e.g., 365).
        initial_capital: starting equity per simulation.
        returns: if True, treat pl_series as returns; else as absolute P/L.
        ruin_threshold: fraction of initial equity defining ruin (e.g., 0.5).

    Returns:
        VinceDrawdownRiskResult with comprehensive drawdown analysis
    """
    # 1) Determine number of simulations
    z = norm.ppf(1 - (1 - confidence) / 2)
    p = 0.5
    n_sims = int((z / error) ** 2 * p * (1 - p))
    print(f"Number of simulations needed: {n_sims}")

    # 2) Generate equity curves and record minima
    if random_state is not None:
        np.random.seed(random_state)
    
    all_equity = []
    ruin_count = 0
    for _ in range(n_sims):
        perm = np.random.permutation(log_returns_array)
        if returns:
            eq = initial_capital * np.cumprod(1 + perm)
        else:
            # For log returns, convert to equity curve properly
            eq = initial_capital * np.cumprod(np.exp(perm))
        
        # Include starting capital for proper drawdown calculation
        eq_with_start = np.concatenate([[initial_capital], eq])
        all_equity.append(eq_with_start)
        if np.min(eq) < initial_capital * ruin_threshold:
            ruin_count += 1

    # 3) Stack for drawdown calculation
    big_equity = np.concatenate(all_equity)
    equity = pd.Series(big_equity)

    # 4) Compute drawdowns
    peaks = np.asarray(equity.cummax().values)
    equity_values = np.asarray(equity.values)
    dd = (peaks - equity_values) / peaks
    max_dd = float(dd.max())

    # 5) CAR quantile
    car = float(np.quantile(dd, confidence))

    # 6) CAGR
    num_periods = len(equity)
    years = num_periods / periods_per_year
    start_val, end_val = equity.iloc[0], equity.iloc[-1]
    cagr = (end_val / start_val) ** (1 / years) - 1

    # 7) RRR
    rrr = float(cagr / car) if car > 0 else np.nan

    # 8) Ruin risk
    ruin_risk = ruin_count / n_sims

    return VinceDrawdownRiskResult(
        peaks=peaks,
        drawdowns=dd,
        max_dd=max_dd,
        car=car,
        rrr=rrr,
        ruin_risk=ruin_risk,
        confidence_level=confidence,
        n_simulations=n_sims,
        initial_capital=initial_capital,
        ruin_threshold=ruin_threshold,
        returns_mode=returns
    )


def create_empirical_distribution(
    log_returns_series: np.ndarray,
    n_clusters: int = 10,
    random_state: int = 42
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
    1. Apply K-means clustering to log returns
    2. Calculate empirical probabilities: P_i = n_i / n_total
    3. Return cluster information for scenario generation
    """
    if len(log_returns_series) == 0:
        raise ValueError("Log returns series cannot be empty")
    
    # Minimum data validation for meaningful clustering
    if len(log_returns_series) < 20:
        raise ValueError(f"Empirical distribution requires minimum 20 observations for meaningful clustering, "
                       f"got {len(log_returns_series)}. K-means with fewer points produces arbitrary cluster assignments.")
    
    if len(log_returns_series) < 3 * n_clusters:
        warnings.warn(f"Creating {n_clusters} clusters from {len(log_returns_series)} observations may produce "
                     f"unreliable empirical probabilities. Consider reducing n_clusters or increasing sample size.",
                     UserWarning, stacklevel=2)
    
    # Reshape for sklearn
    X = log_returns_series.reshape(-1, 1)
    
    # Adjust n_clusters if we have fewer data points
    n_clusters_used = min(n_clusters, len(log_returns_series))
    
    # Apply K-means clustering
    kmeans = KMeans(n_clusters=n_clusters_used, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(X)
    cluster_centers = kmeans.cluster_centers_.flatten()
    
    # Calculate empirical probabilities
    unique_labels, counts = np.unique(cluster_labels, return_counts=True)
    probabilities = counts / len(log_returns_series)
    
    return EmpiricalDistributionResult(
        centers=cluster_centers,
        probabilities=probabilities,
        labels=cluster_labels,
        n_clusters_used=n_clusters_used,
        n_data_points=len(log_returns_series),
        random_state=random_state
    )


def generate_scenario_combinations(
    distributions: List[EmpiricalDistributionResult],
    max_combinations: int = 10000
) -> List[ScenarioCombination]:
    """
    Generate all possible scenario combinations across systems
    
    Args:
        distributions: List of empirical distributions (one per system)
        max_combinations: Maximum number of combinations to generate
        
    Returns:
        List of ScenarioCombination objects with scenario information
    """
    n_systems = len(distributions)
    
    # Get cluster counts for each system
    cluster_counts = [len(dist.centers) for dist in distributions]
    total_combinations = np.prod(cluster_counts)
    
    if total_combinations > max_combinations:
        print(f"Warning: {total_combinations} combinations exceed limit of {max_combinations}")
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
        
        combinations.append(ScenarioCombination(
            scenario_values=np.array(scenario_values),
            joint_probability=joint_probability,
            system_indices=list(combo_indices)
        ))
    
    return combinations


def compute_joint_hpr(
    f_vector: np.ndarray,
    scenario_log_returns: np.ndarray,
    largest_log_loss_vector: np.ndarray
) -> float:
    """
    Compute joint HPR for a multi-system scenario using log returns
    
    Args:
        f_vector: Position size fractions for each system (where f=1 means 100% capital)
        scenario_log_returns: Log return values for each system in this scenario
        largest_log_loss_vector: Largest log loss magnitudes for each system
        
    Returns:
        Joint HPR value for this scenario
        
    Formula:
        HPR_joint = 1 + ∑ᵢ fᵢ × (log_return_i / largest_log_loss_i)
    """
    return 1.0 + np.sum(f_vector * (scenario_log_returns / largest_log_loss_vector))


def compute_empirical_ghpr(
    scenario_combinations: List[ScenarioCombination],
    f_vector: np.ndarray,
    largest_log_loss_vector: np.ndarray
) -> float:
    """
    Calculate empirical GHPR using probability-weighted scenarios with log returns
    
    Args:
        scenario_combinations: List of ScenarioCombination objects with joint probabilities
        f_vector: Position size fractions for each system (where f=1 means 100% capital)
        largest_log_loss_vector: Largest log loss magnitudes for each system
        
    Returns:
        Empirical GHPR = ∏ₖ HPRₖ^probₖ
        
    Where:
    - Each HPR is calculated from log returns
    - Each HPR is raised to its empirical probability P_i
    - Joint probabilities come from K-means clustering
    """
    ghpr = 1.0
    
    for combo in scenario_combinations:
        # Calculate joint HPR for this scenario using log returns
        hpr = compute_joint_hpr(f_vector, combo.scenario_values, largest_log_loss_vector)
        
        # Weight by empirical probability
        if hpr > 0:
            ghpr *= (hpr ** combo.joint_probability)
        else:
            return 0.0  # Ruin scenario
    
    return ghpr


def simulate_aggregate_equity(
    f_vector: np.ndarray,
    scenario_combinations: List[ScenarioCombination],
    largest_log_loss_vector: np.ndarray,
    initial_capital: float = 10000
) -> np.ndarray:
    """
    Simulate aggregate equity curve using empirical scenario probabilities and log returns
    
    Args:
        f_vector: Position size fractions for each system (where f=1 means 100% capital)
        scenario_combinations: List of ScenarioCombination objects with joint probabilities
        largest_log_loss_vector: Largest log loss magnitudes for each system
        initial_capital: Starting capital
        
    Returns:
        Simulated equity curve array
        
    Process:
    1. For each scenario, calculate HPR using log returns
    2. Weight each scenario by its empirical probability
    3. Simulate equity progression over time
    """
    n_scenarios = len(scenario_combinations)
    equity_curve = np.zeros(n_scenarios + 1)
    equity_curve[0] = initial_capital
    
    for i, combo in enumerate(scenario_combinations):
        # Calculate HPR for this scenario using log returns
        hpr = compute_joint_hpr(f_vector, combo.scenario_values, largest_log_loss_vector)
        
        # Update equity (weighted by probability for realistic simulation)
        equity_curve[i + 1] = equity_curve[i] * hpr
    
    return equity_curve


def find_optimal_f(
    log_returns_matrix: np.ndarray,
    n_clusters: int = 10,
    max_dd_threshold: float = 0.2,
    f_bounds: Tuple[float, float] = (0.01, 1.0),
    use_car: bool = False,
    car_confidence: float = 0.95,
    ruin_threshold: float = 0.5,
    optimization_method: str = 'genetic',
    random_state: int = 42,
    genetic_config: Optional[GeneticConfig] = None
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
    """
    # Set default genetic config if none provided
    if genetic_config is None:
        genetic_config = GeneticConfig.for_production()
    # Input validation
    if n_clusters < 1:
        raise ValueError(f"n_clusters must be at least 1, got {n_clusters}")

    if len(f_bounds) != 2 or f_bounds[0] > f_bounds[1]:
        raise ValueError(f"f_bounds must be a tuple (min_f, max_f) where min_f <= max_f, got {f_bounds}")
    
    # Ensure f_bounds are non-negative
    if f_bounds[0] < 0 or f_bounds[1] < 0:
        raise ValueError(f"f_bounds values must be non-negative, got {f_bounds}")
    
    # Ensure 2D matrix
    if log_returns_matrix.ndim == 1:
        log_returns_matrix = log_returns_matrix.reshape(-1, 1)
    
    n_trades, n_systems = log_returns_matrix.shape
    
    if n_trades == 0:
        raise ValueError("Log returns matrix cannot be empty")
    
    # Minimum sample size validation for reliable position sizing
    if n_trades < 20:
        raise ValueError(f"Position sizing requires minimum 20 trades for statistical reliability, "
                       f"got {n_trades}. Fewer trades lead to severe overfitting to noise rather than signal.")
    
    if n_trades < 50:
        warnings.warn(f"Position sizing with {n_trades} trades may overfit to sample characteristics. "
                     f"Recommended minimum: 50-100 trades for stable position size estimates.",
                     UserWarning, stacklevel=2)
    
    # Check for negative expectancy - reject systems with no profit potential
    for k in range(n_systems):
        system_log_returns = log_returns_matrix[:, k]
        mean_log_return = np.mean(system_log_returns)
        max_log_return = np.max(system_log_returns)
        
        # Reject if system has negative mean AND no positive trades
        if mean_log_return <= 0 and max_log_return <= 0:
            raise ValueError(f'System {k+1} has negative expectancy (mean={mean_log_return:.4f}, max={max_log_return:.4f}). No optimization possible.')
    
    # Calculate largest log loss vector (largest loss per system)
    largest_log_loss_vector = np.array([
        float(-np.min(log_returns_matrix[:, k])) if np.min(log_returns_matrix[:, k]) < 0 else 1.0
        for k in range(n_systems)
    ])
    
    # Create empirical distributions for each system
    print(f"Creating empirical distributions with {n_clusters} clusters per system...")
    
    # Create empirical distributions for each system
    empirical_distributions = []
    for k, log_returns_series in enumerate(log_returns_matrix.T):
        dist = create_empirical_distribution(log_returns_series, n_clusters=n_clusters, random_state=random_state)
        empirical_distributions.append(dist)
        # Only show details for first system to reduce logging
        if k == 0:
            print(f"System {k+1}: {len(np.nonzero(dist.probabilities)[0])} active clusters")
    
    # Generate scenario combinations
    print("Generating scenario combinations...")
    scenario_combinations = generate_scenario_combinations(empirical_distributions, max_combinations=10000)
    print(f"Generated {len(scenario_combinations)} scenario combinations")
    
    # Define objective function
    def objective_function(f_vector: np.ndarray) -> float:
        """
        Objective: maximize empirical GHPR = ∏ₖ HPRₖ^probₖ
        Returns negative value for minimization algorithms
        """
        # Normalize f_vector if sum > 1
        f_sum = np.sum(f_vector)
        if f_sum > 1.0:
            f_vector = f_vector / f_sum
        
        try:
            # Calculate empirical GHPR
            ghpr = compute_empirical_ghpr(scenario_combinations, f_vector, largest_log_loss_vector)
            
            if ghpr <= 0:
                return 1e6  # Large penalty for ruin
            
            # Validate risk constraints
            # Use CAR constraint with portfolio log returns
            portfolio_log_returns = np.sum(log_returns_matrix * f_vector, axis=1)  # Weighted portfolio log returns per trade
            vince_result = vince_drawdown_risk(
                portfolio_log_returns,
                confidence=car_confidence,
                returns=True,  # Log returns, not P&L values
                ruin_threshold=ruin_threshold,
                random_state=random_state  # Use consistent random state
            )

            if use_car and vince_result.car < max_dd_threshold or not use_car and vince_result.max_dd < max_dd_threshold:
                return 1e6
            
            # Return negative GHPR (for minimization)
            return -(ghpr - 1.0)
            
        except Exception as e:
            print(f"Error in objective function: {e}")
            return 1e6
    
    # Optimization
    success = False
    optimal_f_vector = np.zeros(n_systems)
    
    if optimization_method == 'genetic' and n_systems > 1:
        # Use genetic algorithm for multi-asset
        print("Using genetic algorithm optimization...")
        
        def fitness_function(ga_instance, solution, solution_idx):
            return -objective_function(solution)
        
        # Define parameter bounds
        gene_space = [{'low': f_bounds[0], 'high': f_bounds[1]} for _ in range(n_systems)]
        
        ga_instance = pygad.GA(
            num_generations=genetic_config.num_generations,
            num_parents_mating=genetic_config.num_parents_mating,
            fitness_func=fitness_function,
            sol_per_pop=genetic_config.sol_per_pop,
            num_genes=n_systems,
            gene_space=gene_space,
            parent_selection_type=genetic_config.parent_selection_type,
            keep_parents=genetic_config.keep_parents,
            crossover_type=genetic_config.crossover_type,
            mutation_type=genetic_config.mutation_type,
            mutation_percent_genes=genetic_config.mutation_percent_genes,
            suppress_warnings=genetic_config.suppress_warnings
        )
        
        ga_instance.run()
        solution, solution_fitness, _ = ga_instance.best_solution()
        optimal_f_vector = solution
        success = ga_instance.run_completed
        optimization_method_used = "Genetic Algorithm (PyGAD)"
        
    else:
        # Use scipy optimization
        print("Using scipy optimization...")
        
        # Initial guess
        x0 = np.ones(n_systems) / n_systems * 0.1
        
        # Constraints: sum of f <= 1, each f >= 0
        constraints = [
            {'type': 'ineq', 'fun': lambda x: 1.0 - np.sum(x)},  # sum <= 1
        ]
        bounds = [f_bounds for _ in range(n_systems)]
        
        result = minimize(
            objective_function,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000}
        )
        
        optimal_f_vector = result.x
        success = result.success
        optimization_method_used = "SciPy SLSQP"
    
    # Calculate final metrics
    try:
        # Normalize final solution
        if np.sum(optimal_f_vector) > 1.0:
            optimal_f_vector = optimal_f_vector / np.sum(optimal_f_vector)
        
        # Calculate final GHPR and equity curve
        final_ghpr = compute_empirical_ghpr(scenario_combinations, optimal_f_vector, largest_log_loss_vector)
        equity_curve = simulate_aggregate_equity(optimal_f_vector, scenario_combinations, largest_log_loss_vector)
        
        # Final constraint validation
        portfolio_log_returns = np.sum(log_returns_matrix * optimal_f_vector, axis=1)  # Weighted portfolio log returns per trade
        vince_result = vince_drawdown_risk(
            portfolio_log_returns,
            confidence=car_confidence,
            returns=True,  # Log returns, not P&L values
            ruin_threshold=ruin_threshold,
            random_state=random_state  # Use consistent random state
        )
        if use_car:
            final_constraint = vince_result.car
            constraint_type = f'CAR({car_confidence:.0%})'
            final_ruin_risk = vince_result.ruin_risk
        else:
            final_constraint = vince_result.max_dd
            constraint_type = 'MaxDD'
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
            error=None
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
            constraint_type='MaxDD',
            ruin_risk=None,
            total_return=0.0,
            f_sum=np.sum(optimal_f_vector),
            empirical_distributions=empirical_distributions,
            largest_log_loss_vector=largest_log_loss_vector,
            aggregate_equity_curve=np.array([]),
            optimization_method=optimization_method_used,
            error=str(e)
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