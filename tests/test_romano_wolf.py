"""
Unit Tests for Phase 6.2: Romano-Wolf FWER Procedure and Multiple Testing

This module tests the Romano-Wolf step-down procedure, Benjamini-Hochberg FDR
control, hypothesis families, and the unified strategy validation interface.
"""

import unittest
import numpy as np
import sys
import os

# Add the src directory to the path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from src.simulation import (
        RomanoWolfProcedure,
        BenjaminiHochbergFDR,
        MultipleTestingController,
        HypothesisFamilies,
        BootstrapNullGenerator,
        StrategyValidator
    )
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure you're running tests from the project root directory")
    sys.exit(1)


class TestRomanoWolfProcedure(unittest.TestCase):
    """Test Romano-Wolf step-down procedure."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.procedure = RomanoWolfProcedure(alpha=0.05, random_state=42)
        
        # Create test data with some significant and some non-significant statistics
        self.test_statistics = np.array([3.5, 2.1, 0.8, -1.2, 4.2])  # Strong, weak signals
        
        # Generate null distributions (centered at 0)
        self.bootstrap_nulls = np.random.normal(0, 1, (1000, 5))
    
    def test_stepdown_procedure_two_sided(self):
        """Test Romano-Wolf step-down with two-sided alternative."""
        result = self.procedure.stepdown_procedure(
            self.test_statistics,
            self.bootstrap_nulls,
            alternative='two-sided'
        )
        
        # Check result structure
        self.assertIsInstance(result.rejected_hypotheses, list)
        self.assertIsInstance(result.critical_values, np.ndarray)
        self.assertIsInstance(result.step_down_sequence, list)
        self.assertEqual(len(result.critical_values), 5)
        self.assertEqual(result.num_hypotheses, 5)
        self.assertEqual(result.alpha, 0.05)
        
        # Should reject strongest signals first
        if result.rejected_hypotheses:
            # First rejection should be the strongest absolute statistic
            strongest_indices = np.argsort(-np.abs(self.test_statistics))
            self.assertIn(strongest_indices[0], result.rejected_hypotheses)
    
    def test_stepdown_procedure_greater(self):
        """Test Romano-Wolf step-down with greater alternative."""
        result = self.procedure.stepdown_procedure(
            self.test_statistics,
            self.bootstrap_nulls,
            alternative='greater'
        )
        
        # Check that only positive statistics can be rejected
        for idx in result.rejected_hypotheses:
            self.assertGreater(float(self.test_statistics[idx]), 0.0)
    
    def test_stepdown_procedure_less(self):
        """Test Romano-Wolf step-down with less alternative."""
        result = self.procedure.stepdown_procedure(
            self.test_statistics,
            self.bootstrap_nulls,
            alternative='less'
        )
        
        # Check that only negative statistics can be rejected  
        for idx in result.rejected_hypotheses:
            self.assertLess(float(self.test_statistics[idx]), 0.0)
    
    def test_power_estimation(self):
        """Test statistical power estimation."""
        result = self.procedure.stepdown_procedure(
            self.test_statistics,
            self.bootstrap_nulls
        )
        
        # Power should be between 0 and 1
        self.assertGreaterEqual(result.power_estimate, 0.0)
        self.assertLessEqual(result.power_estimate, 1.0)
    
    def test_input_validation(self):
        """Test input validation for Romano-Wolf procedure."""
        # Test mismatched dimensions
        with self.assertRaises(ValueError):
            self.procedure.stepdown_procedure(
                np.array([1, 2, 3]),
                np.random.normal(0, 1, (100, 5))  # Wrong number of statistics
            )
        
        # Test non-1D test statistics
        with self.assertRaises(ValueError):
            self.procedure.stepdown_procedure(
                np.array([[1, 2], [3, 4]]),
                self.bootstrap_nulls
            )


class TestBenjaminiHochbergFDR(unittest.TestCase):
    """Test Benjamini-Hochberg FDR procedure."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.fdr = BenjaminiHochbergFDR(alpha=0.05)
        
        # Create p-values with mix of significant and non-significant
        self.p_values = np.array([0.001, 0.02, 0.08, 0.15, 0.3, 0.45])
    
    def test_fdr_procedure(self):
        """Test Benjamini-Hochberg FDR procedure."""
        result = self.fdr.fdr_procedure(self.p_values)
        
        # Check result structure
        self.assertIsInstance(result.rejected_hypotheses, list)
        self.assertIsInstance(result.adjusted_p_values, np.ndarray)
        self.assertIsInstance(result.critical_values, np.ndarray)
        self.assertEqual(len(result.adjusted_p_values), 6)
        self.assertEqual(len(result.critical_values), 6)
        self.assertEqual(result.num_hypotheses, 6)
        self.assertEqual(result.alpha, 0.05)
        
        # Adjusted p-values should be >= original p-values
        for i in range(len(self.p_values)):
            self.assertGreaterEqual(result.adjusted_p_values[i], self.p_values[i])
        
        # Should reject smallest p-values first
        if result.rejected_hypotheses:
            smallest_p_idx = np.argmin(self.p_values)
            self.assertIn(smallest_p_idx, result.rejected_hypotheses)
    
    def test_fdr_all_significant(self):
        """Test FDR procedure when all p-values are significant."""
        significant_p_values = np.array([0.001, 0.005, 0.01, 0.02])
        result = self.fdr.fdr_procedure(significant_p_values)
        
        # Should reject all hypotheses
        self.assertEqual(len(result.rejected_hypotheses), 4)
        self.assertEqual(set(result.rejected_hypotheses), {0, 1, 2, 3})
    
    def test_fdr_none_significant(self):
        """Test FDR procedure when no p-values are significant."""
        nonsignificant_p_values = np.array([0.2, 0.3, 0.5, 0.8])
        result = self.fdr.fdr_procedure(nonsignificant_p_values)
        
        # Should reject no hypotheses
        self.assertEqual(len(result.rejected_hypotheses), 0)
    
    def test_input_validation(self):
        """Test input validation for FDR procedure."""
        # Test non-1D p-values
        with self.assertRaises(ValueError):
            self.fdr.fdr_procedure(np.array([[0.1, 0.2], [0.3, 0.4]]))


class TestMultipleTestingController(unittest.TestCase):
    """Test unified multiple testing controller."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.controller = MultipleTestingController(
            alpha=0.05, 
            method='romano_wolf',
            random_state=42
        )
        
        self.test_statistics = np.array([2.5, 1.8, 0.5, -0.8, 3.2])
        self.bootstrap_nulls = np.random.normal(0, 1, (500, 5))
        self.p_values = np.array([0.01, 0.05, 0.15, 0.25, 0.001])
    
    def test_romano_wolf_control(self):
        """Test Romano-Wolf error rate control."""
        result = self.controller.control_error_rate(
            test_statistics=self.test_statistics,
            bootstrap_null_distributions=self.bootstrap_nulls,
            alternative='two-sided'
        )
        
        self.assertEqual(result.method_used, 'romano_wolf')
        self.assertIsNone(result.adjusted_p_values)  # RW doesn't compute adjusted p-values
        self.assertIsNotNone(result.critical_values)
        self.assertIn('estimated_power', result.power_analysis)
    
    def test_fdr_control(self):
        """Test FDR error rate control."""
        self.controller.method = 'fdr_bh'
        
        result = self.controller.control_error_rate(
            p_values=self.p_values,
            hypothesis_descriptions=['H1', 'H2', 'H3', 'H4', 'H5']
        )
        
        self.assertEqual(result.method_used, 'fdr_bh')
        self.assertIsNotNone(result.adjusted_p_values)
        self.assertIn('fdr_level', result.power_analysis)
    
    def test_auto_method_selection(self):
        """Test automatic method selection."""
        self.controller.method = 'auto'
        
        # Small number of hypotheses should use Romano-Wolf
        result = self.controller.control_error_rate(
            test_statistics=self.test_statistics[:3],
            bootstrap_null_distributions=self.bootstrap_nulls[:, :3],
            auto_method_threshold=5
        )
        self.assertEqual(result.method_used, 'romano_wolf')
        
        # Large number should use FDR
        large_p_values = np.random.uniform(0, 1, 15)
        result = self.controller.control_error_rate(
            p_values=large_p_values,
            auto_method_threshold=10
        )
        self.assertEqual(result.method_used, 'fdr_bh')
    
    def test_test_statistics_to_pvalues_conversion(self):
        """Test conversion from test statistics to p-values."""
        self.controller.method = 'fdr_bh'
        
        result = self.controller.control_error_rate(
            test_statistics=self.test_statistics,
            bootstrap_null_distributions=self.bootstrap_nulls,
            alternative='two-sided'
        )
        
        # Should successfully convert and use FDR
        self.assertEqual(result.method_used, 'fdr_bh')
        self.assertIsNotNone(result.adjusted_p_values)


class TestHypothesisFamilies(unittest.TestCase):
    """Test hypothesis family generation."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        
        # Create synthetic strategy returns
        n_obs = 200
        self.returns_matrix = np.random.normal(
            loc=[0.001, 0.002, -0.001, 0.0015],  # Different means
            scale=[0.02, 0.025, 0.018, 0.022],   # Different volatilities
            size=(n_obs, 4)
        )
        self.strategy_names = ['Strategy_A', 'Strategy_B', 'Strategy_C', 'Strategy_D']
    
    def test_returns_vs_zero(self):
        """Test returns vs zero hypothesis family."""
        family = HypothesisFamilies.returns_vs_zero(
            self.returns_matrix,
            self.strategy_names,
            null_mean=0.0
        )
        
        self.assertEqual(family.name, "Returns vs Zero")
        self.assertEqual(len(family.test_statistics), 4)
        self.assertEqual(len(family.hypotheses), 4)
        self.assertEqual(len(family.descriptions), 4)
        self.assertEqual(len(family.null_hypotheses), 4)
        
        # Check that test statistics are t-statistics
        for i, stat in enumerate(family.test_statistics):
            strategy_returns = self.returns_matrix[:, i]
            expected_t = (np.mean(strategy_returns) / 
                         (np.std(strategy_returns, ddof=1) / np.sqrt(len(strategy_returns))))
            self.assertAlmostEqual(stat, expected_t, places=6)
    
    def test_pairwise_comparisons(self):
        """Test pairwise comparisons hypothesis family."""
        family = HypothesisFamilies.pairwise_comparisons(
            self.returns_matrix,
            self.strategy_names,
            comparison_type='all_pairs'
        )
        
        # Should have C(4,2) = 6 pairwise comparisons
        expected_pairs = 6
        self.assertEqual(len(family.test_statistics), expected_pairs)
        self.assertIn("Pairwise Comparisons", family.name)
        
        # Test vs_first comparison
        family_vs_first = HypothesisFamilies.pairwise_comparisons(
            self.returns_matrix,
            self.strategy_names,
            comparison_type='vs_first'
        )
        
        # Should have 3 comparisons vs first strategy
        self.assertEqual(len(family_vs_first.test_statistics), 3)
    
    def test_best_vs_rest(self):
        """Test best vs rest hypothesis family."""
        family = HypothesisFamilies.best_vs_rest(
            self.returns_matrix,
            self.strategy_names,
            metric='mean'
        )
        
        # Should have 3 comparisons (best vs each of the other 3)
        self.assertEqual(len(family.test_statistics), 3)
        self.assertIn("Best vs Rest", family.name)
        
        # Test with different metrics
        for metric in ['sharpe', 'sortino']:
            family_metric = HypothesisFamilies.best_vs_rest(
                self.returns_matrix,
                self.strategy_names,
                metric=metric
            )
            self.assertEqual(len(family_metric.test_statistics), 3)
    
    def test_significance_levels(self):
        """Test significance levels hypothesis family."""
        thresholds = [0.001, 0.002, 0.003]
        family = HypothesisFamilies.significance_levels(
            self.returns_matrix,
            self.strategy_names,
            thresholds
        )
        
        # Should have 4 strategies × 3 thresholds = 12 tests
        expected_tests = 12
        self.assertEqual(len(family.test_statistics), expected_tests)
        self.assertEqual(family.name, "Multiple Significance Levels")
    
    def test_input_validation(self):
        """Test input validation for hypothesis families."""
        # Test wrong dimensions
        with self.assertRaises(ValueError):
            HypothesisFamilies.returns_vs_zero(np.array([1, 2, 3]))  # 1D array
        
        # Test wrong number of strategy names
        with self.assertRaises(ValueError):
            HypothesisFamilies.returns_vs_zero(
                self.returns_matrix,
                ['A', 'B']  # Only 2 names for 4 strategies
            )


class TestBootstrapNullGenerator(unittest.TestCase):
    """Test bootstrap null distribution generation."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.generator = BootstrapNullGenerator(random_state=42)
        
        # Create test data
        self.returns_matrix = np.random.normal(0.001, 0.02, (100, 3))
        self.family = HypothesisFamilies.returns_vs_zero(
            self.returns_matrix,
            ['A', 'B', 'C']
        )
    
    def test_permutation_method(self):
        """Test permutation null generation."""
        nulls = self.generator.generate_null_distribution(
            self.returns_matrix,
            self.family,
            n_bootstrap=100,
            method='permutation'
        )
        
        self.assertEqual(nulls.shape, (100, 3))
        
        # Under null, test statistics should be centered around 0
        mean_nulls = np.mean(nulls, axis=0)
        np.testing.assert_array_almost_equal(mean_nulls, [0, 0, 0], decimal=0)
    
    def test_residual_bootstrap_method(self):
        """Test residual bootstrap null generation."""
        nulls = self.generator.generate_null_distribution(
            self.returns_matrix,
            self.family,
            n_bootstrap=100,
            method='residual_bootstrap'
        )
        
        self.assertEqual(nulls.shape, (100, 3))
    
    def test_block_bootstrap_method(self):
        """Test block bootstrap null generation."""
        nulls = self.generator.generate_null_distribution(
            self.returns_matrix,
            self.family,
            n_bootstrap=100,
            method='block_bootstrap'
        )
        
        self.assertEqual(nulls.shape, (100, 3))
    
    def test_invalid_method(self):
        """Test invalid bootstrap method."""
        with self.assertRaises(ValueError):
            self.generator.generate_null_distribution(
                self.returns_matrix,
                self.family,
                method='invalid_method'
            )


class TestStrategyValidator(unittest.TestCase):
    """Test high-level strategy validator."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.validator = StrategyValidator(
            alpha=0.05,
            method='romano_wolf',
            n_bootstrap=500,
            random_state=42
        )
        
        # Create synthetic strategy returns with different characteristics
        n_obs = 150
        self.strategy_returns = {
            'Strong_Strategy': np.random.normal(0.003, 0.02, n_obs),     # Strong positive
            'Weak_Strategy': np.random.normal(0.0005, 0.025, n_obs),     # Weak positive
            'Neutral_Strategy': np.random.normal(0.0, 0.018, n_obs),     # No effect
            'Poor_Strategy': np.random.normal(-0.001, 0.022, n_obs)      # Negative
        }
    
    def test_validate_strategy_returns_dict_input(self):
        """Test strategy validation with dictionary input."""
        result = self.validator.validate_strategy_returns(
            self.strategy_returns,
            hypothesis_family='returns_vs_zero'
        )
        
        # Check result structure
        self.assertIsInstance(result.significant_strategies, list)
        self.assertIsInstance(result.insignificant_strategies, list)
        self.assertIsInstance(result.summary_statistics, dict)
        self.assertIsInstance(result.recommendations, list)
        
        # Check summary statistics
        self.assertEqual(result.summary_statistics['num_strategies'], 4)
        self.assertIn('method_used', result.summary_statistics)
        
        # Should have performance metrics for each strategy
        for strategy_name in self.strategy_returns.keys():
            self.assertIn(f'{strategy_name}_mean', result.summary_statistics)
            self.assertIn(f'{strategy_name}_std', result.summary_statistics)
            self.assertIn(f'{strategy_name}_sharpe', result.summary_statistics)
    
    def test_validate_strategy_returns_matrix_input(self):
        """Test strategy validation with matrix input."""
        strategy_names = list(self.strategy_returns.keys())
        returns_matrix = np.column_stack([
            self.strategy_returns[name] for name in strategy_names
        ])
        
        result = self.validator.validate_strategy_returns(
            returns_matrix,
            strategy_names=strategy_names,
            hypothesis_family='returns_vs_zero'
        )
        
        self.assertEqual(result.summary_statistics['num_strategies'], 4)
    
    def test_compare_multiple_strategies(self):
        """Test pairwise strategy comparison."""
        result = self.validator.compare_multiple_strategies(
            self.strategy_returns,
            comparison_type='all_pairs'
        )
        
        # Should have pairwise comparison results
        self.assertIn('significant_pairs', result.summary_statistics)
        
        # Recommendations should include pairwise analysis
        recommendations_text = ' '.join(result.recommendations)
        self.assertTrue(
            'pairs' in recommendations_text or 'differences' in recommendations_text
        )
    
    def test_validate_significance_levels(self):
        """Test multi-level significance testing."""
        thresholds = [0.001, 0.002, 0.003]
        result = self.validator.validate_significance_levels(
            self.strategy_returns,
            significance_thresholds=thresholds
        )
        
        # Should have threshold-specific results
        self.assertIn('strategy_thresholds', result.summary_statistics)
        self.assertIn('tested_thresholds', result.summary_statistics)
        self.assertEqual(result.summary_statistics['tested_thresholds'], thresholds)
    
    def test_different_hypothesis_families(self):
        """Test different hypothesis families."""
        families = ['returns_vs_zero', 'pairwise', 'best_vs_rest']
        
        for family in families:
            result = self.validator.validate_strategy_returns(
                self.strategy_returns,
                hypothesis_family=family
            )
            
            # All should produce valid results
            self.assertIsInstance(result.significant_strategies, list)
            self.assertIsInstance(result.recommendations, list)
    
    def test_method_override(self):
        """Test method override in comparisons."""
        # Test with FDR override
        result = self.validator.compare_multiple_strategies(
            self.strategy_returns,
            method_override='fdr_bh'
        )
        
        self.assertEqual(result.original_result.method_used, 'fdr_bh')
        
        # Original method should be restored
        result2 = self.validator.validate_strategy_returns(self.strategy_returns)
        self.assertEqual(result2.original_result.method_used, 'romano_wolf')


class TestIntegrationScenarios(unittest.TestCase):
    """Test realistic integration scenarios."""
    
    def setUp(self):
        """Set up realistic trading scenarios."""
        np.random.seed(42)
        
        # Scenario 1: Strong momentum strategies
        self.momentum_strategies = {
            'RSI_14': np.random.normal(0.002, 0.03, 200),
            'MACD_Fast': np.random.normal(0.0025, 0.028, 200),
            'Bollinger_Bands': np.random.normal(0.0015, 0.025, 200),
            'Moving_Average': np.random.normal(0.001, 0.02, 200)
        }
        
        # Scenario 2: Mixed performance strategies
        self.mixed_strategies = {
            'Winner': np.random.normal(0.004, 0.025, 150),
            'Average': np.random.normal(0.001, 0.02, 150),
            'Loser': np.random.normal(-0.002, 0.03, 150)
        }
    
    def test_momentum_strategy_validation(self):
        """Test validation of momentum strategies."""
        validator = StrategyValidator(
            alpha=0.05,
            method='auto',
            n_bootstrap=1000,
            random_state=42
        )
        
        result = validator.validate_strategy_returns(
            self.momentum_strategies,
            hypothesis_family='returns_vs_zero'
        )
        
        # Should find some significant strategies
        self.assertGreater(len(result.significant_strategies), 0)
        
        # Should provide actionable recommendations
        self.assertGreater(len(result.recommendations), 0)
        
        # Check summary statistics make sense
        self.assertEqual(result.summary_statistics['num_strategies'], 4)
        self.assertGreaterEqual(result.summary_statistics['rejection_rate'], 0.0)
        self.assertLessEqual(result.summary_statistics['rejection_rate'], 1.0)
    
    def test_mixed_performance_comparison(self):
        """Test comparison of mixed performance strategies."""
        validator = StrategyValidator(method='fdr_bh', random_state=42)
        
        # Test pairwise comparisons
        result = validator.compare_multiple_strategies(
            self.mixed_strategies,
            comparison_type='all_pairs'
        )
        
        # Should detect differences between winner and loser
        self.assertIsInstance(result.summary_statistics['significant_pairs'], list)
        
        # Test best vs rest
        result_best = validator.validate_strategy_returns(
            self.mixed_strategies,
            hypothesis_family='best_vs_rest'
        )
        
        # Should identify the winner
        self.assertIn('Winner', ' '.join(result_best.recommendations))
    
    def test_threshold_based_selection(self):
        """Test threshold-based strategy selection."""
        validator = StrategyValidator(random_state=42)
        
        # Conservative thresholds
        result = validator.validate_significance_levels(
            self.momentum_strategies,
            significance_thresholds=[0.002, 0.003, 0.004]
        )
        
        # Should have threshold analysis
        self.assertIn('strategy_thresholds', result.summary_statistics)
        
        # Recommendations should include threshold guidance
        recommendations_text = ' '.join(result.recommendations)
        self.assertTrue('threshold' in recommendations_text.lower())


if __name__ == '__main__':
    # Run all tests
    unittest.main(verbosity=2) 