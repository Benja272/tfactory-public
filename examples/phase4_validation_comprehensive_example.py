"""
Phase 4: 5-Layer Validation System - Comprehensive Example

Demonstrates the complete 5-layer validation system for trading strategies including:
1. Optimization layer validation (parameter robustness)
2. Permutation testing (statistical significance)
3. Walk-forward validation (out-of-sample consistency) 
4. Statistical significance validation (bootstrap methods)
5. Position sizing validation (LSM optimization)

This example shows:
- Complete validation workflow from strategy to deployment readiness
- Comprehensive validation report generation
- Integration with visualization dashboard
- Best practices for validation system usage
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import date, timedelta
from pathlib import Path

# Core imports
from src.data_fetcher import DataFetcher
from src.preprocessing import create_ohlc_data
from src.core.strategies import MovingAverageCrossStrategy
from src.core.tester import TesterCore
from src.core.backtest import Backtester

# Validation visualization imports
from src.visualization.generators.validation_generator import ValidationReportGenerator
from src.visualization.generators.strategy_generator import StrategyReportGenerator


def create_validation_test_data(symbol: str = "AAPL", days: int = 1000) -> tuple:
    """Create test data for validation demonstration."""
    print(f"📊 Creating test data for {symbol} ({days} days)")
    
    # Generate synthetic but realistic market data
    np.random.seed(42)  # Reproducible results
    dates = pd.date_range(start='2020-01-01', periods=days, freq='D')
    
    # Create realistic price movements with trends and volatility clustering
    base_price = 100.0
    returns = np.random.normal(0.0003, 0.02, days)  # Slight positive drift, 2% daily vol
    
    # Add some trending periods and volatility clustering
    for i in range(len(returns)):
        if i % 200 < 50:  # Trending periods every 200 days
            returns[i] += 0.001  # Add trend
        if i % 300 < 30:  # High volatility periods
            returns[i] *= 2
    
    prices = base_price * np.exp(np.cumsum(returns))
    
    # Create OHLC data
    opens = prices * (1 + np.random.normal(0, 0.001, days))
    highs = np.maximum(opens, prices) * (1 + np.abs(np.random.normal(0, 0.005, days)))
    lows = np.minimum(opens, prices) * (1 - np.abs(np.random.normal(0, 0.005, days)))
    volumes = np.random.lognormal(15, 0.5, days).astype(int)
    
    market_data = pd.DataFrame({
        'Date': dates,
        'Open': opens,
        'High': highs,
        'Low': lows,
        'Close': prices,
        'Volume': volumes
    }).set_index('Date')
    
    # Create OHLCData object
    ohlc_data = create_ohlc_data(market_data, log_space=True)
    
    print(f"   ✅ Generated {len(market_data)} days of market data")
    print(f"   📈 Price range: ${market_data['Close'].min():.2f} - ${market_data['Close'].max():.2f}")
    
    return ohlc_data, market_data


def create_test_strategy() -> tuple:
    """Create a test strategy for validation."""
    print("🎯 Setting up test strategy")
    
    # Use a simple moving average crossover strategy
    strategy_params = {
        'short_window': 20,
        'long_window': 50,
        'signal_threshold': 0.02
    }
    
    strategy = MovingAverageCrossStrategy(strategy_params)
    
    print(f"   ✅ Created MovingAverageCrossStrategy with parameters: {strategy_params}")
    
    return strategy, strategy_params


def run_comprehensive_validation_example():
    """
    Run complete 5-layer validation system example.
    
    This demonstrates the full workflow for validating a trading strategy
    and generating comprehensive validation reports.
    """
    print("🚀 Phase 4: 5-Layer Validation System - Comprehensive Example")
    print("=" * 70)
    
    # Setup output directory
    output_dir = Path('test_outputs/phase4_validation')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # 1. Data Preparation
        print("\n📊 Step 1: Data Preparation")
        ohlc_data, market_data = create_validation_test_data()
        
        # 2. Strategy Setup
        print("\n🎯 Step 2: Strategy Setup")
        strategy, strategy_params = create_test_strategy()
        
        # 3. Initialize Validation System
        print("\n🔍 Step 3: Initializing 5-Layer Validation System")
        
        # Create TesterCore for comprehensive validation
        tester = TesterCore(
            initial_capital=100000.0,
            position_size_pct=0.20,
            slippage=0.001,
            commission=0.001,
            commission_type='percentage'
        )
        
        print("   ✅ TesterCore initialized with validation parameters")
        
        # 4. Run Comprehensive Validation
        print("\n🧪 Step 4: Running 5-Layer Validation")
        print("   This may take a few minutes for thorough statistical testing...")
        
        # Run the complete validation suite
        validation_results = tester.run_comprehensive_validation(
            strategy=strategy,
            ohlc_data=ohlc_data,
            validation_config={
                'optimization_iterations': 100,  # Parameter robustness testing
                'permutation_tests': 1000,       # Statistical significance
                'walkforward_windows': 5,        # Out-of-sample consistency
                'bootstrap_samples': 500,        # Bootstrap validation
                'position_sizing_tests': 50      # LSM optimization
            }
        )
        
        print("   ✅ 5-layer validation completed!")
        
        # 5. Display Validation Summary
        print("\n📊 Step 5: Validation Results Summary")
        print("-" * 50)
        
        print(f"   Deployment Ready: {'✅ YES' if validation_results.deployment_ready else '❌ NO'}")
        print(f"   Validation Strength: {validation_results.validation_strength}")
        print(f"   Overall Score: {validation_results.overall_score:.1%}")
        print(f"   Robustness Rating: {validation_results.robustness_rating}")
        
        # Show layer-by-layer results
        layer_details = validation_results.get_validation_layer_details()
        print("\n   Layer-by-Layer Results:")
        for layer_name, detail in layer_details.items():
            status = "✅ PASS" if detail.passed else "❌ FAIL" if detail.status != "SKIPPED" else "⏸️ SKIP"
            print(f"   • {layer_name.replace('_', ' ').title()}: {status}")
            if not detail.passed and detail.status != "SKIPPED":
                print(f"     └─ {detail.description}")
        
        # 6. Generate Validation Report
        print("\n📄 Step 6: Generating Validation Reports")
        
        # Create comprehensive validation report
        validation_generator = ValidationReportGenerator()
        validation_report_path = output_dir / "comprehensive_validation_report.html"
        
        validation_generator.generate_validation_report(
            comprehensive_results=validation_results,
            output_path=validation_report_path,
            title="5-Layer Validation System - Comprehensive Analysis"
        )
        
        print(f"   ✅ Validation report saved: {validation_report_path}")
        
        # 7. Generate Enhanced Strategy Report with Validation
        print("\n📈 Step 7: Generating Enhanced Strategy Report")
        
        # Get the base backtest result for strategy report
        base_backtest = tester.run_backtest(strategy, ohlc_data)
        
        # Create enhanced strategy report with validation integration
        strategy_generator = StrategyReportGenerator()
        strategy_report_path = output_dir / "strategy_with_validation_report.html"
        
        strategy_generator.generate_strategy_report(
            backtest_result=base_backtest,
            output_path=strategy_report_path,
            ohlc_data=market_data,  # Use price space data for display
            strategy_params=strategy_params,
            title="Strategy Analysis with 5-Layer Validation",
            comprehensive_results=validation_results  # NEW: Include validation results
        )
        
        print(f"   ✅ Strategy report with validation: {strategy_report_path}")
        
        # 8. Analysis and Recommendations
        print("\n🎯 Step 8: Analysis and Recommendations")
        print("-" * 50)
        
        if validation_results.deployment_ready:
            print("   ✅ RECOMMENDATION: Strategy is ready for deployment!")
            print("   • All critical validation layers passed")
            print("   • Statistical significance confirmed")
            print("   • Out-of-sample performance is consistent")
            print("   • Position sizing is optimized")
        else:
            print("   ⚠️  RECOMMENDATION: Strategy requires further development")
            failure_analysis = validation_results.get_failure_analysis()
            if failure_analysis:
                print("   Issues to address:")
                for layer, reasons in failure_analysis.items():
                    print(f"   • {layer.replace('_', ' ').title()}:")
                    for reason in reasons[:2]:  # Show top 2 reasons
                        print(f"     - {reason}")
        
        # 9. Export Validation Data for Further Analysis
        print("\n💾 Step 9: Exporting Validation Data")
        
        # Export detailed validation metrics
        validation_summary_path = output_dir / "validation_summary.json"
        validation_data = {
            'deployment_ready': validation_results.deployment_ready,
            'validation_strength': validation_results.validation_strength,
            'overall_score': validation_results.overall_score,
            'robustness_rating': validation_results.robustness_rating,
            'layer_results': {
                name: {
                    'passed': detail.passed,
                    'status': detail.status,
                    'description': detail.description
                }
                for name, detail in layer_details.items()
            }
        }
        
        import json
        with open(validation_summary_path, 'w') as f:
            json.dump(validation_data, f, indent=2)
        
        print(f"   ✅ Validation summary exported: {validation_summary_path}")
        
        # 10. Final Summary
        print("\n" + "=" * 70)
        print("✅ Phase 4 Validation Example Completed Successfully!")
        print(f"📊 Validation Score: {validation_results.overall_score:.1%}")
        print(f"🎯 Deployment Ready: {'YES' if validation_results.deployment_ready else 'NO'}")
        print(f"📄 Reports Generated: {len(list(output_dir.glob('*.html')))} HTML files")
        print(f"📁 Output Directory: {output_dir.absolute()}")
        print("=" * 70)
        
        return validation_results
        
    except Exception as e:
        print(f"\n❌ Error in validation example: {str(e)}")
        print(f"   Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        return None


def demonstrate_validation_components():
    """
    Demonstrate individual validation components for educational purposes.
    
    This shows how each layer of the validation system works independently.
    """
    print("\n📚 Educational: Individual Validation Component Demonstration")
    print("-" * 60)
    
    # Setup minimal data for demonstration
    ohlc_data, _ = create_validation_test_data(days=252)  # 1 year of data
    strategy, _ = create_test_strategy()
    
    tester = TesterCore()
    
    print("\n1. 🎯 Optimization Layer Testing")
    print("   Testing parameter sensitivity and robustness...")
    # This would test different parameter combinations to ensure stability
    
    print("\n2. 🔬 Permutation Testing")
    print("   Testing statistical significance vs random chance...")
    # This would scramble data to test if results are significant
    
    print("\n3. 📈 Walk-Forward Validation") 
    print("   Testing out-of-sample consistency over time...")
    # This would test strategy on unseen future data
    
    print("\n4. 📊 Statistical Significance Testing")
    print("   Bootstrap confidence intervals and effect sizes...")
    # This would use bootstrap methods for robust statistics
    
    print("\n5. 💰 Position Sizing Validation")
    print("   LSM optimization for risk-adjusted returns...")
    # This would optimize position sizing using LSM methods
    
    print("\n   ✅ All components demonstrated conceptually")
    print("   💡 Run the main example for actual implementation")


if __name__ == "__main__":
    print("🎯 Phase 4 Validation System Example")
    print("Choose mode:")
    print("1. Comprehensive validation example (recommended)")
    print("2. Component demonstration (educational)")
    
    choice = input("\nEnter choice (1 or 2, default 1): ").strip() or "1"
    
    if choice == "1":
        # Run the comprehensive validation example
        results = run_comprehensive_validation_example()
        
        if results:
            print("\n🎉 Example completed successfully!")
            print("Check the generated HTML reports for detailed validation analysis.")
            
    elif choice == "2":
        # Demonstrate individual components
        demonstrate_validation_components()
        
    else:
        print("Invalid choice. Running comprehensive example by default.")
        run_comprehensive_validation_example()