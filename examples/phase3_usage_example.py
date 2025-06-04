"""
Phase 3 Usage Example

Practical demonstration of LSM Position Sizing in a trading strategy context.
Shows how to integrate Kelly fraction, confidence weighting, and f optimization.
"""

import sys
import os
import numpy as np
import pandas as pd
from datetime import date, timedelta

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_fetcher import DataFetcher
from src.preprocessing import compute_log_returns
from src.position_sizing import (
    kelly_fraction,
    confidence_weighted_f,
    find_optimal_f_single,
    find_optimal_f_multi,
    validate_f_constraints
)
from src.metrics import simulate_equity_curve, vince_drawdown_risk


def generate_trading_results():
    """Generate realistic trading results for demonstration"""
    print("Generating sample trading results...")
    
    # Simulate 6 months of trading data
    np.random.seed(42)
    
    # Strategy 1: Trend Following (fewer trades, bigger wins/losses)
    trend_wins = np.random.normal(200, 50, 25)  # 25 wins, avg $200
    trend_losses = -np.random.normal(150, 40, 15)  # 15 losses, avg -$150
    trend_pl = np.concatenate([trend_wins, trend_losses])
    np.random.shuffle(trend_pl)
    
    # Strategy 2: Mean Reversion (more trades, smaller wins/losses)
    mean_wins = np.random.normal(80, 20, 40)  # 40 wins, avg $80
    mean_losses = -np.random.normal(70, 15, 30)  # 30 losses, avg -$70
    mean_pl = np.concatenate([mean_wins, mean_losses])
    np.random.shuffle(mean_pl)
    
    # Strategy 3: Momentum (mixed performance)
    momentum_wins = np.random.normal(120, 30, 30)  # 30 wins, avg $120
    momentum_losses = -np.random.normal(100, 25, 25)  # 25 losses, avg -$100
    momentum_pl = np.concatenate([momentum_wins, momentum_losses])
    np.random.shuffle(momentum_pl)
    
    strategies = {
        'Trend Following': trend_pl,
        'Mean Reversion': mean_pl,
        'Momentum': momentum_pl
    }
    
    return strategies


def demonstrate_kelly_fraction(strategies):
    """Demonstrate Kelly fraction calculation"""
    print("\n" + "="*60)
    print("KELLY FRACTION ANALYSIS")
    print("="*60)
    
    for name, pl_array in strategies.items():
        print(f"\n{name} Strategy:")
        
        # Calculate win statistics
        wins = pl_array[pl_array > 0]
        losses = pl_array[pl_array < 0]
        
        win_prob = len(wins) / len(pl_array)
        avg_win = wins.mean() if len(wins) > 0 else 0
        avg_loss = abs(losses.mean()) if len(losses) > 0 else 1
        
        # Calculate Kelly fraction
        kelly_f = kelly_fraction(win_prob, avg_win, avg_loss)
        
        print(f"  Trades: {len(pl_array)}")
        print(f"  Win Rate: {win_prob:.1%}")
        print(f"  Avg Win: ${avg_win:.2f}")
        print(f"  Avg Loss: ${avg_loss:.2f}")
        print(f"  Kelly f: {kelly_f:.4f}")
        print(f"  Expected Value: ${pl_array.mean():.2f}")
        
        # Apply confidence levels
        print(f"  Confidence-adjusted f:")
        for confidence in [0.5, 0.7, 0.9]:
            adj_f = confidence_weighted_f(kelly_f, confidence)
            print(f"    {confidence:.0%} confidence: {adj_f:.4f}")


def demonstrate_single_asset_optimization(strategies):
    """Demonstrate single-asset f optimization"""
    print("\n" + "="*60)
    print("SINGLE-ASSET F OPTIMIZATION")
    print("="*60)
    
    for name, pl_array in strategies.items():
        print(f"\n{name} Strategy Optimization:")
        
        # Traditional MaxDD constraint
        result_maxdd = find_optimal_f_single(
            pl_array=pl_array,
            max_dd_threshold=0.15,  # 15% max drawdown
            n_points=50,
            use_car=False
        )
        
        print(f"  MaxDD Constraint (15%):")
        print(f"    Success: {result_maxdd['success']}")
        if result_maxdd['success']:
            print(f"    Optimal f: {result_maxdd['optimal_f']:.4f}")
            print(f"    EGM: {result_maxdd['optimal_egm']:.6f}")
            print(f"    Actual MaxDD: {result_maxdd['constraint_value']:.4f}")
            print(f"    Total Return: {result_maxdd.get('total_return', 0):.2%}")
        
        # CAR constraint
        result_car = find_optimal_f_single(
            pl_array=pl_array,
            max_dd_threshold=0.12,  # 12% CAR limit
            n_points=50,
            use_car=True,
            car_confidence=0.95
        )
        
        print(f"  CAR Constraint (12% at 95%):")
        print(f"    Success: {result_car['success']}")
        if result_car['success']:
            print(f"    Optimal f: {result_car['optimal_f']:.4f}")
            print(f"    EGM: {result_car['optimal_egm']:.6f}")
            print(f"    Actual CAR: {result_car['constraint_value']:.4f}")
        
        # Show equity curve for optimal f
        if result_maxdd['success']:
            print(f"  Equity Curve Analysis:")
            BL = float(-np.min(pl_array)) if np.min(pl_array) < 0 else 1.0
            equity_curve = simulate_equity_curve(
                pl_array, result_maxdd['optimal_f'], BL, 10000
            )
            
            vince_analysis = vince_drawdown_risk(
                pd.Series(equity_curve), confidence=0.95
            )
            
            print(f"    Final Equity: ${equity_curve[-1]:,.0f}")
            print(f"    Max Drawdown: {vince_analysis['max_dd']:.2%}")
            print(f"    CAR(95%): {vince_analysis['car']:.2%}")
            print(f"    RRR: {vince_analysis['rrr']:.2f}")


def demonstrate_multi_asset_optimization(strategies):
    """Demonstrate multi-asset portfolio optimization"""
    print("\n" + "="*60)
    print("MULTI-ASSET PORTFOLIO OPTIMIZATION")
    print("="*60)
    
    # Combine strategies into a multi-asset portfolio
    # Pad shorter arrays to same length
    max_length = max(len(pl) for pl in strategies.values())
    
    portfolio_matrix = []
    strategy_names = list(strategies.keys())
    
    for name in strategy_names:
        pl_array = strategies[name]
        # Pad with zeros if needed
        if len(pl_array) < max_length:
            padded = np.concatenate([
                pl_array, 
                np.zeros(max_length - len(pl_array))
            ])
        else:
            padded = pl_array[:max_length]
        portfolio_matrix.append(padded)
    
    # Convert to matrix (scenarios x assets)
    pl_matrix = np.column_stack(portfolio_matrix)
    
    print(f"Portfolio Matrix Shape: {pl_matrix.shape}")
    print(f"Assets: {strategy_names}")
    
    # Optimize portfolio allocation
    result = find_optimal_f_multi(
        pl_matrix=pl_matrix,
        max_dd_threshold=0.18,  # 18% portfolio max drawdown
        use_genetic=False,  # Use SciPy for reliability
        use_car=False
    )
    
    print(f"\nPortfolio Optimization Results:")
    print(f"  Success: {result['success']}")
    print(f"  Method: {result['optimization_method']}")
    
    if result['success']:
        print(f"  Optimal Allocation:")
        for i, name in enumerate(strategy_names):
            print(f"    {name}: {result['optimal_f_vector'][i]:.4f} ({result['optimal_f_vector'][i]/result['f_sum']:.1%})")
        
        print(f"  Total f allocated: {result['f_sum']:.4f}")
        print(f"  Portfolio EGM: {result['optimal_egm']:.6f}")
        print(f"  Portfolio MaxDD: {result['constraint_value']:.4f}")
        print(f"  Constraint satisfied: {result['constraint_satisfied']}")
        print(f"  Expected portfolio return: {result['total_return']:.2%}")
        
        # Analyze diversification benefit
        individual_returns = []
        for i, name in enumerate(strategy_names):
            individual_result = find_optimal_f_single(
                pl_matrix[:, i], max_dd_threshold=0.15, n_points=30
            )
            if individual_result['success']:
                individual_returns.append(individual_result.get('total_return', 0))
        
        if individual_returns:
            avg_individual = np.mean(individual_returns)
            diversification_benefit = result['total_return'] - avg_individual
            print(f"  Diversification benefit: {diversification_benefit:.2%}")


def demonstrate_risk_management():
    """Demonstrate risk management with position sizing"""
    print("\n" + "="*60)
    print("RISK MANAGEMENT DEMONSTRATION")
    print("="*60)
    
    # Create a high-volatility strategy
    np.random.seed(123)
    volatile_wins = np.random.normal(300, 100, 30)  # Big wins
    volatile_losses = -np.random.normal(250, 80, 20)  # Big losses
    volatile_pl = np.concatenate([volatile_wins, volatile_losses])
    np.random.shuffle(volatile_pl)
    
    print(f"High-Volatility Strategy:")
    print(f"  Total trades: {len(volatile_pl)}")
    print(f"  Win rate: {(volatile_pl > 0).mean():.1%}")
    print(f"  Avg win: ${volatile_pl[volatile_pl > 0].mean():.2f}")
    print(f"  Avg loss: ${volatile_pl[volatile_pl < 0].mean():.2f}")
    print(f"  Volatility: ${volatile_pl.std():.2f}")
    
    # Test different risk thresholds
    thresholds = [0.05, 0.10, 0.15, 0.20, 0.25]
    
    print(f"\nRisk Threshold Analysis:")
    print(f"{'Threshold':<10} {'Max f':<8} {'EGM':<12} {'CAR':<8} {'Valid':<6}")
    print("-" * 50)
    
    for threshold in thresholds:
        result = find_optimal_f_single(
            pl_array=volatile_pl,
            max_dd_threshold=threshold,
            use_car=True,
            car_confidence=0.95,
            n_points=30
        )
        
        if result['success']:
            print(f"{threshold:<10.1%} {result['optimal_f']:<8.4f} "
                  f"{result['optimal_egm']:<12.6f} "
                  f"{result['constraint_value']:<8.4f} ✅")
        else:
            print(f"{threshold:<10.1%} {'N/A':<8} {'N/A':<12} {'N/A':<8} ❌")


def main():
    """Main demonstration"""
    print("=" * 60)
    print("PHASE 3 POSITION SIZING - PRACTICAL USAGE EXAMPLE")
    print("=" * 60)
    
    # Generate sample data
    strategies = generate_trading_results()
    
    # Run demonstrations
    demonstrate_kelly_fraction(strategies)
    demonstrate_single_asset_optimization(strategies)
    demonstrate_multi_asset_optimization(strategies)
    demonstrate_risk_management()
    
    print("\n" + "=" * 60)
    print("KEY TAKEAWAYS:")
    print("=" * 60)
    print("• Kelly fraction provides baseline position sizing")
    print("• Confidence weighting reduces position size based on signal quality")
    print("• LSM optimization finds optimal f while respecting risk constraints")
    print("• CAR provides more sophisticated risk control than simple MaxDD")
    print("• Multi-asset optimization captures diversification benefits")
    print("• Risk thresholds should match your risk tolerance and capital")
    print("• Always validate position sizes before implementation")
    
    print("\n✅ Phase 3 Position Sizing demonstration complete!")


if __name__ == "__main__":
    main() 