"""
Position Sizing Module

Implements Ralph Vince's Leverage Space Model (LSM) with empirical distribution approach.
Uses K-means clustering to create scenario distributions and combinatorial optimization.
"""

from typing import Union, Tuple, Optional, Dict, List, Any
import numpy as np
import pandas as pd
from itertools import product
from .metrics import compute_hpr, vince_drawdown_risk, max_drawdown, simulate_equity_curve

try:
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available. K-means clustering disabled.")

try:
    import pygad
    PYGAD_AVAILABLE = True
except ImportError:
    PYGAD_AVAILABLE = False
    
try:
    from scipy.optimize import minimize
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


def create_empirical_distribution(
    pl_series: np.ndarray,
    n_clusters: int = 10
) -> Dict[str, np.ndarray]:
    """
    Create empirical distribution using K-means clustering
    
    Args:
        pl_series: 1D array of P&L values for a single system
        n_clusters: Number of K-means clusters
        
    Returns:
        Dictionary with empirical distribution data:
        {
            'centroids': cluster centroids (scenario values),
            'probabilities': P_i = count_i / total_trades for each cluster,
            'labels': cluster assignments for each trade,
            'cluster_counts': number of trades per cluster
        }
    """
    if not SKLEARN_AVAILABLE:
        raise ImportError("scikit-learn required for K-means clustering")
    
    if len(pl_series) < n_clusters:
        n_clusters = len(pl_series)
    
    # Reshape for sklearn
    pl_reshaped = pl_series.reshape(-1, 1)
    
    # Fit K-means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(pl_reshaped)
    centroids = kmeans.cluster_centers_.flatten()
    
    # Calculate empirical probabilities P_i
    unique_labels, counts = np.unique(labels, return_counts=True)
    total_trades = len(pl_series)
    probabilities = counts / total_trades
    
    # Ensure all clusters are represented
    full_probabilities = np.zeros(n_clusters)
    full_counts = np.zeros(n_clusters, dtype=int)
    
    for i, label in enumerate(unique_labels):
        full_probabilities[label] = probabilities[i]
        full_counts[label] = counts[i]
    
    return {
        'centroids': centroids,
        'probabilities': full_probabilities,
        'labels': labels,
        'cluster_counts': full_counts
    }


def generate_scenario_combinations(
    distributions: List[Dict],
    max_combinations: int = 10000
) -> List[Dict]:
    """
    Generate all possible scenario combinations across systems
    
    Args:
        distributions: List of empirical distributions (one per system)
        max_combinations: Maximum number of combinations to generate
        
    Returns:
        List of dictionaries with scenario combinations:
        {
            'scenario_values': [value1, value2, ...],  # One per system
            'joint_probability': ∏ᵢ P_i,              # Product of empirical probabilities
            'system_indices': [idx1, idx2, ...]       # Scenario indices per system
        }
    """
    n_systems = len(distributions)
    
    # Get cluster counts for each system
    cluster_counts = [len(dist['centroids']) for dist in distributions]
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
            centroid = distributions[sys_idx]['centroids'][cluster_idx]
            prob = distributions[sys_idx]['probabilities'][cluster_idx]
            
            scenario_values.append(centroid)
            joint_probability *= prob
        
        combinations.append({
            'scenario_values': np.array(scenario_values),
            'joint_probability': joint_probability,
            'system_indices': list(combo_indices)
        })
    
    return combinations


def compute_joint_hpr(
    f_vector: np.ndarray,
    scenario_values: np.ndarray,
    bl_vector: np.ndarray
) -> float:
    """
    Compute HPR for joint scenario
    
    Args:
        f_vector: Position size fractions for each system
        scenario_values: P&L values for this scenario (one per system)
        bl_vector: Largest loss magnitudes for each system
        
    Returns:
        HPR for this joint scenario = 1 + ∑ᵢ fᵢ × (PLᵢ / BLᵢ)
    """
    return 1.0 + np.sum(f_vector * (scenario_values / bl_vector))


def compute_empirical_ghpr(
    scenario_combinations: List[Dict],
    f_vector: np.ndarray,
    bl_vector: np.ndarray
) -> float:
    """
    Compute weighted GHPR using empirical probabilities:
    
    GHPR = ∏ₖ₌₁ⁿ HPRₖ^probₖ
    
    Where:
    - HPRₖ = 1 + ∑ᵢ fᵢ × (PLᵢₖ / BLᵢ) for scenario k
    - probₖ = joint probability from K-means clustering
    - Each HPR raised to power of its empirical probability
    """
    ghpr = 1.0
    
    for combo in scenario_combinations:
        hpr = compute_joint_hpr(f_vector, combo['scenario_values'], bl_vector)
        
        # Each HPR raised to the power of its empirical probability
        if hpr > 0:
            ghpr *= (hpr ** combo['joint_probability'])
        else:
            return 0.0  # Ruin scenario
    
    return ghpr


def simulate_aggregate_equity(
    f_vector: np.ndarray,
    scenario_combinations: List[Dict],
    bl_vector: np.ndarray,
    initial_capital: float = 10000
) -> np.ndarray:
    """
    Simulate equity curve using weighted scenario approach
    Each scenario contributes according to its empirical probability
    """
    equity_points = []
    current_equity = initial_capital
    
    # Use scenarios in probability-weighted order for simulation
    for combo in scenario_combinations:
        hpr = compute_joint_hpr(f_vector, combo['scenario_values'], bl_vector)
        
        # Weight the contribution by probability
        # For simulation, we repeat scenarios according to their probability
        n_repeats = max(1, int(combo['joint_probability'] * 100))
        
        for _ in range(n_repeats):
            current_equity *= hpr
            equity_points.append(current_equity)
    
    return np.array(equity_points)


def find_optimal_f(
    pl_matrix: np.ndarray,
    n_clusters: int = 10,
    max_dd_threshold: float = 0.2,
    f_bounds: Tuple[float, float] = (0.01, 0.5),
    use_car: bool = False,
    car_confidence: float = 0.95,
    ruin_threshold: float = 0.5,
    optimization_method: str = 'genetic'
) -> Dict[str, Any]:
    """
    Unified position sizing function for single or multi-asset optimization
    
    Args:
        pl_matrix: 2D array where columns = systems, rows = trades
        n_clusters: K-means clusters per system
        max_dd_threshold: Risk constraint (MaxDD or CAR)
        f_bounds: (min_f, max_f) bounds for individual position sizes
        use_car: Use CAR instead of MaxDD constraint
        car_confidence: Confidence level for CAR calculation
        ruin_threshold: Fraction of initial capital defining ruin
        optimization_method: 'genetic' or 'scipy'
        
    Returns:
        Dictionary with optimization results
    """
    # Ensure 2D matrix
    if pl_matrix.ndim == 1:
        pl_matrix = pl_matrix.reshape(-1, 1)
    
    n_trades, n_systems = pl_matrix.shape
    
    if n_trades == 0:
        raise ValueError("P&L matrix cannot be empty")
    
    # Check for negative expectancy - reject systems with no profit potential
    for k in range(n_systems):
        system_pl = pl_matrix[:, k]
        mean_pl = np.mean(system_pl)
        max_pl = np.max(system_pl)
        
        # Reject if system has negative mean AND no positive trades
        if mean_pl <= 0 and max_pl <= 0:
            return {
                'optimal_f_vector': np.zeros(n_systems),
                'success': False,
                'error': f'System {k+1} has negative expectancy (mean={mean_pl:.4f}, max={max_pl:.4f}). No optimization possible.',
                'n_systems': n_systems,
                'n_scenarios_total': 0,
                'constraint_satisfied': False
            }
    
    # Calculate BL vector (largest loss per system)
    bl_vector = np.array([
        float(-np.min(pl_matrix[:, k])) if np.min(pl_matrix[:, k]) < 0 else 1.0
        for k in range(n_systems)
    ])
    
    # Create empirical distributions for each system
    print(f"Creating empirical distributions with {n_clusters} clusters per system...")
    distributions = []
    for k in range(n_systems):
        dist = create_empirical_distribution(pl_matrix[:, k], n_clusters)
        distributions.append(dist)
        print(f"System {k+1}: {len(np.nonzero(dist['probabilities'])[0])} active clusters")
    
    # Generate scenario combinations
    print("Generating scenario combinations...")
    scenario_combinations = generate_scenario_combinations(distributions, max_combinations=10000)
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
            ghpr = compute_empirical_ghpr(scenario_combinations, f_vector, bl_vector)
            
            if ghpr <= 0:
                return 1e6  # Large penalty for ruin
            
            # Validate risk constraints
            # Use CAR constraint with portfolio P&L
            portfolio_pl = np.sum(pl_matrix * f_vector, axis=1)  # Weighted portfolio P&L per trade
            portfolio_pl_series = pd.Series(portfolio_pl)
            vince_result = vince_drawdown_risk(
                portfolio_pl_series,
                confidence=car_confidence,
                returns=False,  # P&L values, not returns
                ruin_threshold=ruin_threshold
            )
            if use_car:
                constraint_violation = max(0, vince_result['car'] - max_dd_threshold)
            else:
                # Use max drawdown constraint
                constraint_violation = max(0, vince_result['max_dd'] - max_dd_threshold)
            
            # Penalty for constraint violation
            penalty = 1000 * constraint_violation
            
            # Return negative GHPR + penalty (for minimization)
            return -(ghpr - 1.0) + penalty
            
        except Exception as e:
            print(f"Error in objective function: {e}")
            return 1e6
    
    # Optimization
    success = False
    optimal_f_vector = np.zeros(n_systems)
    
    if optimization_method == 'genetic' and PYGAD_AVAILABLE and n_systems > 1:
        # Use genetic algorithm for multi-asset
        print("Using genetic algorithm optimization...")
        
        def fitness_function(ga_instance, solution, solution_idx):
            return -objective_function(solution)
        
        # Define parameter bounds
        gene_space = [{'low': f_bounds[0], 'high': f_bounds[1]} for _ in range(n_systems)]
        
        ga_instance = pygad.GA(
            num_generations=100,
            num_parents_mating=20,
            fitness_func=fitness_function,
            sol_per_pop=50,
            num_genes=n_systems,
            gene_space=gene_space,
            parent_selection_type="sss",
            keep_parents=2,
            crossover_type="single_point",
            mutation_type="random",
            mutation_percent_genes="10",
            suppress_warnings=True
        )
        
        ga_instance.run()
        solution, solution_fitness, _ = ga_instance.best_solution()
        optimal_f_vector = solution
        success = True
        optimization_method_used = "Genetic Algorithm (PyGAD)"
        
    elif SCIPY_AVAILABLE:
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
    
    else:
        raise ImportError("Neither PyGAD nor SciPy available for optimization")
    
    # Calculate final metrics
    try:
        # Normalize final solution
        if np.sum(optimal_f_vector) > 1.0:
            optimal_f_vector = optimal_f_vector / np.sum(optimal_f_vector)
        
        # Calculate final GHPR and equity curve
        final_ghpr = compute_empirical_ghpr(scenario_combinations, optimal_f_vector, bl_vector)
        equity_curve = simulate_aggregate_equity(optimal_f_vector, scenario_combinations, bl_vector)
        
        # Final constraint validation
        portfolio_pl = np.sum(pl_matrix * optimal_f_vector, axis=1)  # Weighted portfolio P&L per trade
        portfolio_pl_series = pd.Series(portfolio_pl)
        vince_result = vince_drawdown_risk(
            portfolio_pl_series,
            confidence=car_confidence,
            returns=False,  # P&L values, not returns
            ruin_threshold=ruin_threshold
        )
        if use_car:
            final_constraint = vince_result['car']
            constraint_type = f'CAR({car_confidence:.0%})'
            final_ruin_risk = vince_result['ruin_risk']
        else:
            final_constraint = vince_result['max_dd']
            constraint_type = 'MaxDD'
            final_ruin_risk = np.nan
        
        return {
            'optimal_f_vector': optimal_f_vector,
            'optimal_ghpr': final_ghpr,
            'n_scenarios_total': len(scenario_combinations),
            'n_systems': n_systems,
            'empirical_distributions': distributions,
            'constraint_satisfied': final_constraint <= max_dd_threshold,
            'constraint_value': final_constraint,
            'constraint_threshold': max_dd_threshold,
            'constraint_type': constraint_type,
            'ruin_risk': final_ruin_risk,
            'aggregate_equity_curve': equity_curve,
            'optimization_method': optimization_method_used,
            'success': success,
            'total_return': (equity_curve[-1] / equity_curve[0]) - 1 if len(equity_curve) > 0 else 0.0,
            'f_sum': np.sum(optimal_f_vector),
            'bl_vector': bl_vector
        }
        
    except Exception as e:
        return {
            'optimal_f_vector': optimal_f_vector,
            'success': False,
            'error': str(e),
            'optimization_method': optimization_method_used,
            'n_systems': n_systems,
            'n_scenarios_total': len(scenario_combinations)
        }


# Legacy functions for backward compatibility
def kelly_fraction(win_prob: float, avg_win: float, avg_loss: float) -> float:
    """
    Calculate Kelly fraction for position sizing (legacy function)
    """
    if avg_loss <= 0:
        raise ValueError("Average loss must be positive")
    if not 0 <= win_prob <= 1:
        raise ValueError("Win probability must be between 0 and 1")
    
    b = avg_win / avg_loss
    return (b * win_prob - (1 - win_prob)) / b


def confidence_weighted_f(base_f: float, confidence: float, max_f: float = 1.0) -> float:
    """
    Apply confidence weighting to base position size (legacy function)
    """
    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1")
    
    weighted_f = base_f * confidence
    return min(weighted_f, max_f) 