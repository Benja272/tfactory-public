"""
Position Sizing Module

Implements Ralph Vince's Leverage Space Model (LSM) position sizing algorithms.
Includes single-asset and multi-asset f optimization with genetic algorithms.
"""

from typing import Union, Tuple, Optional, Dict, List, Callable, Any
import numpy as np
import pandas as pd
from .metrics import compute_hpr, compute_ghpr, max_drawdown, simulate_equity_curve, vince_drawdown_risk


def kelly_fraction(win_prob: float, avg_win: float, avg_loss: float) -> float:
    """
    Calculate Kelly fraction for position sizing
    
    Args:
        win_prob: Probability of winning trade (0 to 1)
        avg_win: Average winning trade amount
        avg_loss: Average losing trade amount (positive value)
        
    Returns:
        Kelly fraction (can be negative if strategy has negative expectancy)
        
    Formula:
        Kelly f = (bp - q) / b
        where b = avg_win/avg_loss, p = win_prob, q = 1-p
    """
    if avg_loss <= 0:
        raise ValueError("Average loss must be positive")
    if not 0 <= win_prob <= 1:
        raise ValueError("Win probability must be between 0 and 1")
    
    b = avg_win / avg_loss  # Odds ratio
    p = win_prob
    q = 1 - p
    
    kelly_f = (b * p - q) / b
    return kelly_f


def confidence_weighted_f(base_f: float, confidence: float, max_f: float = 1.0) -> float:
    """
    Apply confidence weighting to base position size
    
    Args:
        base_f: Base f fraction (e.g., from Kelly or LSM optimization)
        confidence: Confidence level (0 to 1)
        max_f: Maximum allowed f fraction
        
    Returns:
        Confidence-weighted f fraction
        
    Formula:
        f_conf = base_f * confidence, capped at max_f
    """
    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1")
    
    weighted_f = base_f * confidence
    return min(weighted_f, max_f)


def validate_f_constraints(
    f: float, 
    pl_array: np.ndarray, 
    max_dd_threshold: float = 0.2,
    use_car: bool = False,
    car_confidence: float = 0.95
) -> Dict[str, Any]:
    """
    Validate f fraction against risk constraints
    
    Args:
        f: Fraction to validate
        pl_array: Array of trade P/L values
        max_dd_threshold: Maximum allowed drawdown or CAR
        use_car: Whether to use CAR instead of traditional max drawdown
        car_confidence: Confidence level for CAR calculation
        
    Returns:
        Dictionary with validation results
    """
    if f <= 0 or f >= 1:
        return {
            'valid': False,
            'reason': f'Invalid f value: {f}. Must be between 0 and 1.',
            'f': f,
            'constraint_value': None,
            'threshold': max_dd_threshold
        }
    
    try:
        # Calculate largest loss for HPR computation
        BL = float(-np.min(pl_array)) if np.min(pl_array) < 0 else 1.0
        
        # Simulate equity curve
        equity_curve = simulate_equity_curve(pl_array, f, BL)
        
        if use_car:
            # Use Vince's CAR constraint
            equity_series = pd.Series(equity_curve)
            vince_result = vince_drawdown_risk(equity_series, confidence=car_confidence)
            constraint_value = vince_result['car']
            constraint_name = f'CAR({car_confidence:.0%})'
        else:
            # Use traditional max drawdown
            constraint_value = max_drawdown(equity_curve)
            constraint_name = 'MaxDD'
        
        is_valid = constraint_value <= max_dd_threshold
        
        return {
            'valid': is_valid,
            'reason': f'{constraint_name} = {constraint_value:.4f} {"<=" if is_valid else ">"} {max_dd_threshold:.4f}',
            'f': f,
            'constraint_value': constraint_value,
            'threshold': max_dd_threshold,
            'constraint_type': constraint_name
        }
        
    except Exception as e:
        return {
            'valid': False,
            'reason': f'Error validating f={f}: {str(e)}',
            'f': f,
            'constraint_value': None,
            'threshold': max_dd_threshold
        }


def find_optimal_f_single(
    pl_array: np.ndarray,
    max_dd_threshold: float = 0.2,
    f_min: float = 0.01,
    f_max: float = 0.99,
    n_points: int = 100,
    use_car: bool = False,
    car_confidence: float = 0.95
) -> Dict[str, Any]:
    """
    Find optimal f for single asset using grid search
    
    Args:
        pl_array: Array of trade P/L values (signed)
        max_dd_threshold: Maximum allowed drawdown or CAR
        f_min: Minimum f to search
        f_max: Maximum f to search  
        n_points: Number of grid points to evaluate
        use_car: Whether to use CAR constraint instead of max drawdown
        car_confidence: Confidence level for CAR calculation
        
    Returns:
        Dictionary with optimization results
    """
    if len(pl_array) == 0:
        raise ValueError("P/L array cannot be empty")
    
    # Calculate largest loss for HPR computation
    BL = float(-np.min(pl_array)) if np.min(pl_array) < 0 else 1.0
    
    # Grid search over f values
    f_grid = np.linspace(f_min, f_max, n_points)
    
    best_f = 0.0
    best_egm = -np.inf
    valid_candidates = []
    
    for f in f_grid:
        try:
            # Check constraints first
            validation = validate_f_constraints(
                f, pl_array, max_dd_threshold, use_car, car_confidence
            )
            
            if validation['valid']:
                # Calculate EGM (Expected Geometric Mean)
                egm = compute_ghpr(pl_array, f, BL)
                valid_candidates.append({
                    'f': f,
                    'egm': egm,
                    'constraint_value': validation['constraint_value']
                })
                
                # Update best if EGM is higher
                if egm > best_egm:
                    best_egm = egm
                    best_f = f
                    
        except Exception:
            # Skip invalid f values
            continue
    
    # Prepare results
    constraint_type = f'CAR({car_confidence:.0%})' if use_car else 'MaxDD'
    
    result = {
        'optimal_f': best_f,
        'optimal_egm': best_egm,
        'n_valid_candidates': len(valid_candidates),
        'constraint_type': constraint_type,
        'constraint_threshold': max_dd_threshold,
        'BL': BL,
        'n_trades': len(pl_array),
        'valid_candidates': valid_candidates[:10]  # Top 10 for inspection
    }
    
    if best_f > 0:
        # Add additional metrics for optimal f
        try:
            equity_curve = simulate_equity_curve(pl_array, best_f, BL)
            final_validation = validate_f_constraints(
                best_f, pl_array, max_dd_threshold, use_car, car_confidence
            )
            
            result.update({
                'success': True,
                'final_equity': equity_curve[-1],
                'total_return': (equity_curve[-1] / equity_curve[0]) - 1,
                'constraint_value': final_validation['constraint_value'],
                'validation': final_validation
            })
        except Exception as e:
            result.update({
                'success': False,
                'error': str(e)
            })
    else:
        result.update({
            'success': False,
            'error': 'No valid f found within constraints'
        })
    
    return result


def find_optimal_f_multi(
    pl_matrix: np.ndarray,
    max_dd_threshold: float = 0.2,
    use_genetic: bool = True,
    n_generations: int = 50,
    population_size: int = 30,
    use_car: bool = False,
    car_confidence: float = 0.95
) -> Dict[str, Any]:
    """
    Find optimal f vector for multiple assets
    
    Args:
        pl_matrix: 2D array where each column is P/L sequence for one asset
        max_dd_threshold: Maximum allowed drawdown or CAR
        use_genetic: Whether to use genetic algorithm (True) or scipy optimization (False)
        n_generations: Number of generations for genetic algorithm
        population_size: Population size for genetic algorithm
        use_car: Whether to use CAR constraint instead of max drawdown
        car_confidence: Confidence level for CAR calculation
        
    Returns:
        Dictionary with optimization results
    """
    if pl_matrix.ndim != 2:
        raise ValueError("P/L matrix must be 2-dimensional")
    
    n_scenarios, n_assets = pl_matrix.shape
    
    if n_scenarios == 0 or n_assets == 0:
        raise ValueError("P/L matrix cannot be empty")
    
    # Calculate largest loss per asset for HPR computation
    BL_vector = np.array([
        float(-np.min(pl_matrix[:, k])) if np.min(pl_matrix[:, k]) < 0 else 1.0
        for k in range(n_assets)
    ])
    
    def objective_function(f_vector: np.ndarray) -> float:
        """
        Objective function for multi-asset optimization
        Returns negative EGM for minimization algorithms
        """
        # Normalize f_vector to sum to <= 1
        f_sum = np.sum(f_vector)
        if f_sum > 1.0:
            f_vector = f_vector / f_sum
        
        try:
            # Calculate joint HPR for each scenario
            hpr_scenarios = 1.0 + np.sum(
                (pl_matrix / BL_vector) * f_vector, axis=1
            )
            
            # Check for negative HPR (ruin)
            if np.any(hpr_scenarios <= 0):
                return 1e6  # Large penalty for ruin
            
            # Calculate GHPR (geometric mean of HPRs)
            ghpr = np.prod(hpr_scenarios) ** (1.0 / len(hpr_scenarios))
            
            # Validate constraints
            equity_curve = np.cumprod(hpr_scenarios) * 10000  # Assume $10k start
            
            if use_car:
                # Use CAR constraint
                equity_series = pd.Series(equity_curve)
                vince_result = vince_drawdown_risk(equity_series, confidence=car_confidence)
                constraint_violation = max(0, vince_result['car'] - max_dd_threshold)
            else:
                # Use max drawdown constraint
                max_dd = max_drawdown(equity_curve)
                constraint_violation = max(0, max_dd - max_dd_threshold)
            
            # Penalty for constraint violation
            penalty = 1000 * constraint_violation
            
            # Return negative EGM + penalty (for minimization)
            return -(ghpr - 1.0) + penalty
            
        except Exception:
            return 1e6  # Large penalty for invalid combinations
    
    if use_genetic:
        # Use genetic algorithm optimization
        try:
            import pygad  # type: ignore
            
            def fitness_function(ga_instance, solution, solution_idx):
                return -objective_function(solution)
            
            # Define parameter bounds
            gene_space = [{'low': 0.01, 'high': 0.5} for _ in range(n_assets)]
            
            ga_instance = pygad.GA(
                num_generations=n_generations,
                num_parents_mating=population_size // 2,
                fitness_func=fitness_function,
                sol_per_pop=population_size,
                num_genes=n_assets,
                gene_space=gene_space,
                parent_selection_type="sss",
                keep_parents=2,
                crossover_type="single_point",
                mutation_type="random",
                mutation_percent_genes=10
            )
            
            ga_instance.run()
            solution, solution_fitness, _ = ga_instance.best_solution()
            
            # Normalize solution
            f_opt = solution / np.sum(solution) if np.sum(solution) > 0 else solution
            
            optimization_method = "Genetic Algorithm (PyGAD)"
            success = True
            
        except ImportError:
            # Fallback to scipy if PyGAD not available
            use_genetic = False
            
    if not use_genetic:
        # Use scipy optimization as fallback
        from scipy.optimize import minimize
        
        # Initial guess: equal allocation
        x0 = np.ones(n_assets) / n_assets * 0.1
        
        # Constraints: sum of f <= 1, each f >= 0
        constraints = [
            {'type': 'ineq', 'fun': lambda x: 1.0 - np.sum(x)},  # sum <= 1
        ]
        bounds = [(0.01, 0.5) for _ in range(n_assets)]
        
        result = minimize(
            objective_function,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000}
        )
        
        f_opt = result.x
        optimization_method = "SciPy SLSQP"
        success = result.success
    
    # Calculate final metrics
    try:
        # Normalize final solution
        if np.sum(f_opt) > 1.0:
            f_opt = f_opt / np.sum(f_opt)
        
        # Calculate final equity curve
        hpr_scenarios = 1.0 + np.sum((pl_matrix / BL_vector) * f_opt, axis=1)
        equity_curve = np.cumprod(hpr_scenarios) * 10000
        
        final_ghpr = np.prod(hpr_scenarios) ** (1.0 / len(hpr_scenarios))
        
        # Final constraint validation
        if use_car:
            equity_series = pd.Series(equity_curve)
            vince_result = vince_drawdown_risk(equity_series, confidence=car_confidence)
            final_constraint = vince_result['car']
            constraint_type = f'CAR({car_confidence:.0%})'
        else:
            final_constraint = max_drawdown(equity_curve)
            constraint_type = 'MaxDD'
        
        return {
            'optimal_f_vector': f_opt,
            'optimal_egm': final_ghpr,
            'success': success,
            'constraint_value': final_constraint,
            'constraint_threshold': max_dd_threshold,
            'constraint_type': constraint_type,
            'constraint_satisfied': final_constraint <= max_dd_threshold,
            'total_return': (equity_curve[-1] / equity_curve[0]) - 1,
            'n_assets': n_assets,
            'n_scenarios': n_scenarios,
            'BL_vector': BL_vector,
            'optimization_method': optimization_method,
            'f_sum': np.sum(f_opt)
        }
        
    except Exception as e:
        return {
            'optimal_f_vector': f_opt,
            'success': False,
            'error': str(e),
            'optimization_method': optimization_method,
            'n_assets': n_assets,
            'n_scenarios': n_scenarios
        } 