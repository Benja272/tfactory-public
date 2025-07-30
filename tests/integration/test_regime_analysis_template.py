"""
Integration tests for regime analysis template and generator.

Tests the complete Jinja2-based regime analysis reporting system.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any

from src.visualization.generators.regime_generator import RegimeAnalysisGenerator
from src.analysis.regime_detection import RegimeAnalysisResult
from src.preprocessing import OHLCData


class MockHMMModel:
    """Mock HMM model for testing."""
    
    def __init__(self, n_components: int = 3):
        self.n_components = n_components
        # Create mock transition matrix
        self.transmat_ = np.array([
            [0.7, 0.2, 0.1],
            [0.3, 0.5, 0.2],
            [0.1, 0.3, 0.6]
        ])


def create_test_regime_result() -> RegimeAnalysisResult:
    """Create a test regime analysis result for testing."""
    
    # Create test time series
    start_date = datetime(2023, 1, 1)
    dates = pd.date_range(start_date, periods=100, freq='D')
    
    # Create mock hidden states (simulate regime changes)
    np.random.seed(42)
    hidden_states = np.random.choice([0, 1, 2], size=100, p=[0.3, 0.4, 0.3])
    
    # State labels
    state_labels = {0: 'bearish', 1: 'neutral', 2: 'bullish'}
    
    # Mock model selection results
    model_selection_results = {
        2: {'aic': 150.5, 'bic': 160.2, 'log_likelihood': -70.25},
        3: {'aic': 145.2, 'bic': 158.8, 'log_likelihood': -65.60},
        4: {'aic': 148.1, 'bic': 165.3, 'log_likelihood': -66.05}
    }
    
    # Create mock fitted model
    fitted_model = MockHMMModel(n_components=3)
    
    return RegimeAnalysisResult(
        asset_symbol='BTCUSD',
        timeframe='1D',
        analysis_period=('2023-01-01', '2023-04-10'),
        fitted_model=fitted_model,
        hidden_states=hidden_states,
        state_labels=state_labels,
        current_state=2,
        current_state_label='bullish',
        model_selection_results=model_selection_results,
        selected_n_states=3,
        feature_names=['returns', 'volatility', 'rsi', 'macd_signal'],
        features_scaled=True,
        timestamps=dates
    )


def create_test_performance_data(regime_result: RegimeAnalysisResult) -> pd.Series:
    """Create test performance data aligned with regime dates."""
    
    # Create performance data with regime-dependent returns
    np.random.seed(42)
    returns = []
    
    for state in regime_result.hidden_states:
        if state == 0:  # bearish
            ret = np.random.normal(-0.002, 0.02)
        elif state == 1:  # neutral
            ret = np.random.normal(0.001, 0.015)
        else:  # bullish
            ret = np.random.normal(0.003, 0.018)
        returns.append(ret)
    
    return pd.Series(returns, index=regime_result.timestamps, name='daily_returns')


class TestRegimeAnalysisTemplate:
    """Test cases for regime analysis template system."""
    
    def test_regime_generator_initialization(self):
        """Test regime generator can be initialized."""
        generator = RegimeAnalysisGenerator()
        assert generator is not None
        assert hasattr(generator, 'chart_factory')
        assert hasattr(generator, 'render_template')
    
    def test_generate_basic_regime_report(self, tmp_path):
        """Test basic regime report generation."""
        generator = RegimeAnalysisGenerator()
        regime_result = create_test_regime_result()
        
        # Generate report
        html_content = generator.generate_regime_report(
            regime_result=regime_result,
            include_performance_breakdown=False,
            include_transition_analysis=True,
            include_duration_analysis=True
        )
        
        # Verify HTML content
        assert isinstance(html_content, str)
        assert len(html_content) > 1000  # Should be substantial content
        assert 'BTCUSD' in html_content
        assert 'bullish' in html_content.lower()
        assert 'Regime Timeline' in html_content
        assert 'Transition Probabilities' in html_content
        
        # Test saving to file
        output_file = tmp_path / "regime_report.html"
        html_content = generator.generate_regime_report(
            regime_result=regime_result,
            output_path=str(output_file)
        )
        
        assert output_file.exists()
        assert output_file.stat().st_size > 1000
    
    def test_generate_regime_report_with_performance(self, tmp_path):
        """Test regime report with performance breakdown."""
        generator = RegimeAnalysisGenerator()
        regime_result = create_test_regime_result()
        performance_data = create_test_performance_data(regime_result)
        
        # Generate comprehensive report
        html_content = generator.generate_regime_report(
            regime_result=regime_result,
            performance_data=performance_data,
            include_performance_breakdown=True,
            include_transition_analysis=True,
            include_duration_analysis=True
        )
        
        # Verify performance content
        assert 'Performance by Regime' in html_content
        assert 'bearish' in html_content.lower()
        assert 'neutral' in html_content.lower()
        assert 'bullish' in html_content.lower()
        
        # Test file output
        output_file = tmp_path / "comprehensive_regime_report.html"
        generator.generate_regime_report(
            regime_result=regime_result,
            performance_data=performance_data,
            output_path=str(output_file)
        )
        
        assert output_file.exists()
        content = output_file.read_text()
        assert 'Performance by Regime' in content
    
    def test_regime_statistics_calculation(self):
        """Test regime statistics calculation."""
        generator = RegimeAnalysisGenerator()
        regime_result = create_test_regime_result()
        
        # Calculate statistics
        stats = generator._calculate_regime_statistics(regime_result)
        
        # Verify structure
        assert isinstance(stats, dict)
        assert len(stats) == 3  # Three regimes
        
        # Check each regime has required statistics
        for state_id, regime_stats in stats.items():
            assert 'label' in regime_stats
            assert 'periods' in regime_stats
            assert 'percentage' in regime_stats
            assert 'avg_duration' in regime_stats
            assert 'max_duration' in regime_stats
            assert 'min_duration' in regime_stats
            assert 'num_episodes' in regime_stats
            
            # Verify reasonable values
            assert regime_stats['periods'] >= 0
            assert 0 <= regime_stats['percentage'] <= 100
            assert regime_stats['avg_duration'] >= 0
    
    def test_minimal_regime_report(self, tmp_path):
        """Test minimal regime report (timeline only)."""
        generator = RegimeAnalysisGenerator()
        regime_result = create_test_regime_result()
        
        # Generate minimal report
        html_content = generator.generate_regime_report(
            regime_result=regime_result,
            include_performance_breakdown=False,
            include_transition_analysis=False,
            include_duration_analysis=False
        )
        
        # Should still have basic content
        assert 'Current Market Regime' in html_content
        assert 'bullish' in html_content.lower()
        assert 'Model Performance' in html_content
        assert 'Features Used' in html_content
        
        # Should not have optional sections
        assert 'Performance by Regime' not in html_content
        assert 'Transition Probabilities' not in html_content
        assert 'Duration Distribution' not in html_content
        
        # Save and verify
        output_file = tmp_path / "minimal_regime_report.html"
        generator.generate_regime_report(
            regime_result=regime_result,
            output_path=str(output_file),
            include_performance_breakdown=False,
            include_transition_analysis=False,
            include_duration_analysis=False
        )
        
        assert output_file.exists()


@pytest.fixture
def sample_regime_data():
    """Fixture providing sample regime analysis data."""
    return {
        'regime_result': create_test_regime_result(),
        'performance_data': None
    }


def test_regime_template_integration(sample_regime_data, tmp_path):
    """Integration test for complete regime template workflow."""
    
    regime_result = sample_regime_data['regime_result']
    performance_data = create_test_performance_data(regime_result)
    
    # Test complete workflow
    generator = RegimeAnalysisGenerator()
    
    # Generate all report variants
    reports = {}
    
    # 1. Basic report
    reports['basic'] = generator.generate_regime_report(
        regime_result=regime_result,
        output_path=str(tmp_path / "basic_regime_report.html")
    )
    
    # 2. Report with performance
    reports['with_performance'] = generator.generate_regime_report(
        regime_result=regime_result,
        performance_data=performance_data,
        output_path=str(tmp_path / "performance_regime_report.html")
    )
    
    # 3. Minimal report
    reports['minimal'] = generator.generate_regime_report(
        regime_result=regime_result,
        include_performance_breakdown=False,
        include_transition_analysis=False,
        include_duration_analysis=False,
        output_path=str(tmp_path / "minimal_regime_report.html")
    )
    
    # Verify all reports generated
    for report_type, content in reports.items():
        assert isinstance(content, str)
        assert len(content) > 500
        assert 'BTCUSD' in content
        assert 'bullish' in content.lower()
    
    # Verify all files created
    assert (tmp_path / "basic_regime_report.html").exists()
    assert (tmp_path / "performance_regime_report.html").exists()
    assert (tmp_path / "minimal_regime_report.html").exists()
    
    # Verify file sizes are reasonable
    basic_size = (tmp_path / "basic_regime_report.html").stat().st_size
    performance_size = (tmp_path / "performance_regime_report.html").stat().st_size
    minimal_size = (tmp_path / "minimal_regime_report.html").stat().st_size
    
    # Performance report should be largest
    assert performance_size >= basic_size
    # Minimal should be smallest
    assert minimal_size <= basic_size


if __name__ == "__main__":
    # Allow running tests directly
    pytest.main([__file__, "-v"])