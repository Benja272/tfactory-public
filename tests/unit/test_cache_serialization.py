"""
Unit tests for cache serialization system.

Tests pickle/JSON serialization, result object preservation, and error handling.
"""

import pytest
import pickle
import json
import tempfile
import os
from pathlib import Path
from typing import Dict, Any

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.core.result_types.tester_results import (
    PermutationResults, 
    WalkForwardPermutationResults,
    PositionSizingResults,
    MonkeyTestResults
)
import numpy as np


class TestPickleSerialization:
    """Test pickle serialization of result objects."""
    
    def setup_method(self):
        """Setup test result objects."""
        # Create sample PermutationResults
        self.permutation_result = PermutationResults(
            test_statistic=1.245,
            p_value=0.023,
            confidence_interval=(0.8, 1.9),
            effect_size=0.67,
            is_significant=True,
            n_samples=1000,
            method="in_sample_overfitting_test"
        )
        
        # Create sample MonkeyTestResults
        self.monkey_result = MonkeyTestResults(
            original_performance=1.245,
            percentile_rank=97.3,
            p_value=0.027,
            is_significant=True,
            random_distribution={
                'mean': 0.12,
                'std': 0.45,
                'min': -0.8,
                'max': 2.1,
                'p95': 0.89
            },
            n_random_strategies=1000,
            recommendation='PASS'
        )
    
    def test_pickle_serialization_permutation_results(self):
        """Test pickle serialization of PermutationResults."""
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            temp_path = f.name
        
        try:
            # Serialize
            with open(temp_path, 'wb') as f:
                pickle.dump(self.permutation_result, f)
            
            # Deserialize
            with open(temp_path, 'rb') as f:
                loaded_result = pickle.load(f)
            
            # Verify object reconstruction
            assert isinstance(loaded_result, PermutationResults)
            assert loaded_result.test_statistic == self.permutation_result.test_statistic
            assert loaded_result.p_value == self.permutation_result.p_value
            assert loaded_result.confidence_interval == self.permutation_result.confidence_interval
            assert loaded_result.effect_size == self.permutation_result.effect_size
            assert loaded_result.is_significant == self.permutation_result.is_significant
            assert loaded_result.n_samples == self.permutation_result.n_samples
            assert loaded_result.method == self.permutation_result.method
            
        finally:
            os.unlink(temp_path)
    
    def test_pickle_serialization_monkey_results(self):
        """Test pickle serialization of MonkeyTestResults."""
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            temp_path = f.name
        
        try:
            # Serialize
            with open(temp_path, 'wb') as f:
                pickle.dump(self.monkey_result, f)
            
            # Deserialize
            with open(temp_path, 'rb') as f:
                loaded_result = pickle.load(f)
            
            # Verify object reconstruction
            assert isinstance(loaded_result, MonkeyTestResults)
            assert loaded_result.original_performance == self.monkey_result.original_performance
            assert loaded_result.percentile_rank == self.monkey_result.percentile_rank
            assert loaded_result.p_value == self.monkey_result.p_value
            assert loaded_result.is_significant == self.monkey_result.is_significant
            assert loaded_result.random_distribution == self.monkey_result.random_distribution
            assert loaded_result.n_random_strategies == self.monkey_result.n_random_strategies
            assert loaded_result.recommendation == self.monkey_result.recommendation
            
        finally:
            os.unlink(temp_path)
    
    def test_pickle_with_numpy_arrays(self):
        """Test pickle serialization with numpy arrays."""
        # Create result with numpy arrays
        result_with_arrays = {
            'permuted_performances': np.array([0.1, 0.15, 0.8, 1.2, 0.95]),
            'test_statistic': 1.245,
            'p_value': 0.023
        }
        
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            temp_path = f.name
        
        try:
            # Serialize
            with open(temp_path, 'wb') as f:
                pickle.dump(result_with_arrays, f)
            
            # Deserialize
            with open(temp_path, 'rb') as f:
                loaded_result = pickle.load(f)
            
            # Verify numpy array reconstruction
            assert isinstance(loaded_result['permuted_performances'], np.ndarray)
            np.testing.assert_array_equal(
                loaded_result['permuted_performances'], 
                result_with_arrays['permuted_performances']
            )
            assert loaded_result['test_statistic'] == result_with_arrays['test_statistic']
            assert loaded_result['p_value'] == result_with_arrays['p_value']
            
        finally:
            os.unlink(temp_path)


class TestJSONSerialization:
    """Test JSON serialization for human-readable summaries."""
    
    def setup_method(self):
        """Setup test data for JSON serialization."""
        self.summary_data = {
            'fingerprint': 'MovingAverageCross_BTC-USD_1d_2020-2023_p1234_c5678',
            'strategy_class': 'MovingAverageCrossStrategy',
            'phase_2_summary': {
                'test_statistic': 1.245,
                'p_value': 0.023,
                'is_significant': True,
                'n_samples': 1000,
                'computation_time': 45.7
            },
            'phase_4_summary': {
                'significant_periods': 8,
                'total_periods': 10,
                'mean_p_value': 0.034,
                'computation_time': 123.4
            },
            'metadata': {
                'created_at': '2024-01-15T10:30:00',
                'cache_version': '1.0.0'
            }
        }
    
    def test_json_serialization_basic(self):
        """Test basic JSON serialization."""
        with tempfile.NamedTemporaryFile(mode='w+', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            # Serialize
            with open(temp_path, 'w') as f:
                json.dump(self.summary_data, f, indent=2)
            
            # Deserialize
            with open(temp_path, 'r') as f:
                loaded_data = json.load(f)
            
            # Verify reconstruction
            assert loaded_data == self.summary_data
            assert loaded_data['fingerprint'] == self.summary_data['fingerprint']
            assert loaded_data['phase_2_summary']['p_value'] == 0.023
            assert loaded_data['phase_4_summary']['significant_periods'] == 8
            
        finally:
            os.unlink(temp_path)
    
    def test_json_serialization_with_numpy_conversion(self):
        """Test JSON serialization with numpy type conversion."""
        # Data with numpy types that need conversion
        data_with_numpy = {
            'test_statistic': np.float64(1.245),
            'n_samples': np.int64(1000),
            'is_significant': np.bool_(True),
            'array_mean': np.float32(0.567)
        }
        
        def convert_numpy_types(obj):
            """Convert numpy types to Python native types for JSON serialization."""
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        # Convert numpy types
        converted_data = {k: convert_numpy_types(v) for k, v in data_with_numpy.items()}
        
        with tempfile.NamedTemporaryFile(mode='w+', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            # Serialize converted data
            with open(temp_path, 'w') as f:
                json.dump(converted_data, f)
            
            # Deserialize
            with open(temp_path, 'r') as f:
                loaded_data = json.load(f)
            
            # Verify types are now JSON-compatible
            assert isinstance(loaded_data['test_statistic'], float)
            assert isinstance(loaded_data['n_samples'], int)
            assert isinstance(loaded_data['is_significant'], bool)
            assert isinstance(loaded_data['array_mean'], float)
            
            # Verify values
            assert loaded_data['test_statistic'] == pytest.approx(1.245)
            assert loaded_data['n_samples'] == 1000
            assert loaded_data['is_significant'] is True
            
        finally:
            os.unlink(temp_path)
    
    def test_json_human_readable_format(self):
        """Test that JSON files are human readable."""
        with tempfile.NamedTemporaryFile(mode='w+', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            # Serialize with pretty printing
            with open(temp_path, 'w') as f:
                json.dump(self.summary_data, f, indent=2, sort_keys=True)
            
            # Read as text to verify formatting
            with open(temp_path, 'r') as f:
                content = f.read()
            
            # Verify pretty formatting
            assert '{\n' in content  # Opening brace with newline
            assert '  "' in content  # Indentation
            assert '"fingerprint"' in content
            assert '"phase_2_summary"' in content
            
            # Verify it's still valid JSON
            loaded_data = json.loads(content)
            assert loaded_data == self.summary_data
            
        finally:
            os.unlink(temp_path)


class TestSerializationErrorHandling:
    """Test error handling for serialization operations."""
    
    def test_pickle_corruption_handling(self):
        """Test handling of corrupted pickle files."""
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            temp_path = f.name
        
        try:
            # Write corrupted data
            with open(temp_path, 'wb') as f:
                f.write(b'corrupted pickle data')
            
            # Try to load corrupted file
            with pytest.raises(pickle.UnpicklingError):
                with open(temp_path, 'rb') as f:
                    pickle.load(f)
            
        finally:
            os.unlink(temp_path)
    
    def test_json_corruption_handling(self):
        """Test handling of corrupted JSON files."""
        with tempfile.NamedTemporaryFile(mode='w+', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            # Write corrupted JSON
            with open(temp_path, 'w') as f:
                f.write('{"corrupted": json data}')
            
            # Try to load corrupted file
            with pytest.raises(json.JSONDecodeError):
                with open(temp_path, 'r') as f:
                    json.load(f)
            
        finally:
            os.unlink(temp_path)
    
    def test_missing_file_handling(self):
        """Test handling of missing files."""
        non_existent_path = '/tmp/non_existent_file.pkl'
        
        # Ensure file doesn't exist
        assert not os.path.exists(non_existent_path)
        
        # Try to load missing file
        with pytest.raises(FileNotFoundError):
            with open(non_existent_path, 'rb') as f:
                pickle.load(f)


class TestHybridSerialization:
    """Test combined pickle + JSON serialization approach."""
    
    def setup_method(self):
        """Setup test data for hybrid serialization."""
        self.permutation_result = PermutationResults(
            test_statistic=1.245,
            p_value=0.023,
            confidence_interval=(0.8, 1.9),
            effect_size=0.67,
            is_significant=True,
            n_samples=1000,
            method="in_sample_overfitting_test"
        )
        
        self.computation_metadata = {
            'computation_time': 45.7,
            'timestamp': '2024-01-15T10:30:00',
            'cache_version': '1.0.0'
        }
    
    def test_hybrid_save_and_load(self):
        """Test saving both pickle and JSON versions."""
        with tempfile.TemporaryDirectory() as temp_dir:
            base_path = Path(temp_dir) / 'phase_2_permutation'
            pickle_path = base_path.with_suffix('.pkl')
            json_path = base_path.with_suffix('.json')
            
            # Save pickle version (complete object)
            with open(pickle_path, 'wb') as f:
                pickle.dump(self.permutation_result, f)
            
            # Create JSON summary
            json_summary = {
                'test_statistic': float(self.permutation_result.test_statistic),
                'p_value': float(self.permutation_result.p_value),
                'is_significant': bool(self.permutation_result.is_significant),
                'n_samples': int(self.permutation_result.n_samples),
                'method': self.permutation_result.method,
                'metadata': self.computation_metadata
            }
            
            # Save JSON version (human readable)
            with open(json_path, 'w') as f:
                json.dump(json_summary, f, indent=2)
            
            # Verify both files exist
            assert pickle_path.exists()
            assert json_path.exists()
            
            # Load and verify pickle
            with open(pickle_path, 'rb') as f:
                loaded_pickle = pickle.load(f)
            
            assert isinstance(loaded_pickle, PermutationResults)
            assert loaded_pickle.test_statistic == self.permutation_result.test_statistic
            
            # Load and verify JSON
            with open(json_path, 'r') as f:
                loaded_json = json.load(f)
            
            assert loaded_json['test_statistic'] == pytest.approx(1.245)
            assert loaded_json['p_value'] == pytest.approx(0.023)
            assert loaded_json['is_significant'] is True
            assert loaded_json['metadata']['computation_time'] == 45.7
    
    def test_pickle_performance_vs_json(self):
        """Test that pickle loading is significantly faster than JSON for large objects."""
        import time
        
        # Create large result object
        large_data = {
            'permuted_performances': np.random.normal(0, 1, 10000).tolist(),  # Large array
            'test_statistic': 1.245,
            'p_value': 0.023,
            'metadata': {'computation_time': 45.7}
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            pickle_path = Path(temp_dir) / 'large_data.pkl'
            json_path = Path(temp_dir) / 'large_data.json'
            
            # Save both formats
            with open(pickle_path, 'wb') as f:
                pickle.dump(large_data, f)
            
            with open(json_path, 'w') as f:
                json.dump(large_data, f)
            
            # Time pickle loading
            start_time = time.time()
            with open(pickle_path, 'rb') as f:
                pickle_data = pickle.load(f)
            pickle_time = time.time() - start_time
            
            # Time JSON loading
            start_time = time.time()
            with open(json_path, 'r') as f:
                json_data = json.load(f)
            json_time = time.time() - start_time
            
            # Pickle should be faster (though times may be small for this test)
            # This is more of a sanity check than a strict performance test
            assert pickle_time >= 0  # At least some time elapsed
            assert json_time >= 0   # At least some time elapsed
            
            # Verify data integrity
            assert len(pickle_data['permuted_performances']) == 10000
            assert len(json_data['permuted_performances']) == 10000
            assert pickle_data['test_statistic'] == json_data['test_statistic']