"""
Cache Manager

High-level cache management and lifecycle operations.
"""

import os
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta

from .strategy_cache import StrategyCache
from .fingerprint import StrategyFingerprint


class CacheManager:
    """High-level cache management and lifecycle operations."""
    
    def __init__(self, cache_dir: str = "cache"):
        """
        Initialize cache manager.
        
        Args:
            cache_dir: Root directory for cache storage
        """
        self.cache_dir = Path(cache_dir)
        self.strategy_cache = StrategyCache(cache_dir)
    
    def cleanup_old_cache(self, max_age_days: int = 30) -> Dict[str, Any]:
        """
        Clean up cache entries older than specified age.
        
        Args:
            max_age_days: Maximum age in days for cache entries
            
        Returns:
            Dictionary with cleanup statistics
        """
        cutoff_date = datetime.now() - timedelta(days=max_age_days)
        cleaned_strategies = []
        total_size_freed = 0
        
        print(f"Cleaning cache entries older than {max_age_days} days...")
        
        for strategy_info in self.strategy_cache.list_all_strategies():
            strategy_key = strategy_info['fingerprint']
            
            # Check if strategy is old enough to clean
            last_updated = strategy_info.get('last_updated', strategy_info.get('first_cached'))
            if last_updated:
                try:
                    last_updated_date = datetime.fromisoformat(last_updated.replace('Z', '+00:00'))
                    if last_updated_date < cutoff_date:
                        # Calculate size before deletion
                        strategy_dir = self.cache_dir / "strategies" / strategy_key
                        if strategy_dir.exists():
                            size = sum(f.stat().st_size for f in strategy_dir.rglob('*') if f.is_file())
                            total_size_freed += size
                        
                        # Create dummy fingerprint for deletion
                        dummy_fingerprint = StrategyFingerprint(
                            fingerprint=strategy_key,
                            strategy_class=strategy_info.get('strategy_class', 'Unknown'),
                            param_grid={},
                            data_metadata={},
                            config_hash=""
                        )
                        
                        self.strategy_cache.clear_strategy_cache(dummy_fingerprint)
                        cleaned_strategies.append(strategy_key)
                        
                except (ValueError, TypeError):
                    # Skip entries with invalid dates
                    continue
        
        return {
            'cleaned_strategies': len(cleaned_strategies),
            'strategy_keys': cleaned_strategies,
            'size_freed_bytes': total_size_freed,
            'size_freed_mb': round(total_size_freed / (1024 * 1024), 2)
        }
    
    def validate_cache_integrity(self) -> Dict[str, Any]:
        """
        Validate cache integrity and identify issues.
        
        Returns:
            Dictionary with validation results
        """
        print("Validating cache integrity...")
        
        issues = []
        valid_strategies = 0
        invalid_strategies = []
        
        for strategy_info in self.strategy_cache.list_all_strategies():
            strategy_key = strategy_info['fingerprint']
            strategy_dir = self.cache_dir / "strategies" / strategy_key
            
            # Check if directory exists
            if not strategy_dir.exists():
                issues.append(f"Missing directory for {strategy_key}")
                invalid_strategies.append(strategy_key)
                continue
            
            # Check for required metadata files
            fingerprint_file = strategy_dir / "fingerprint.txt"
            metadata_file = strategy_dir / "metadata.json"
            
            if not fingerprint_file.exists():
                issues.append(f"Missing fingerprint.txt for {strategy_key}")
                invalid_strategies.append(strategy_key)
                continue
            
            if not metadata_file.exists():
                issues.append(f"Missing metadata.json for {strategy_key}")
                invalid_strategies.append(strategy_key)
                continue
            
            # Check phase files
            phase_issues = []
            for phase in strategy_info.get('phases', {}):
                pkl_file = strategy_dir / f"{phase}.pkl"
                json_file = strategy_dir / f"{phase}.json"
                
                if not pkl_file.exists():
                    phase_issues.append(f"Missing {phase}.pkl")
                
                if not json_file.exists():
                    phase_issues.append(f"Missing {phase}.json")
            
            if phase_issues:
                issues.extend([f"{strategy_key}: {issue}" for issue in phase_issues])
                invalid_strategies.append(strategy_key)
            else:
                valid_strategies += 1
        
        return {
            'total_strategies': len(self.strategy_cache.list_all_strategies()),
            'valid_strategies': valid_strategies,
            'invalid_strategies': len(invalid_strategies),
            'invalid_strategy_keys': invalid_strategies,
            'issues': issues,
            'is_healthy': len(issues) == 0
        }
    
    def repair_cache(self) -> Dict[str, Any]:
        """
        Attempt to repair cache issues.
        
        Returns:
            Dictionary with repair results
        """
        validation_result = self.validate_cache_integrity()
        
        if validation_result['is_healthy']:
            return {'message': 'Cache is healthy, no repairs needed'}
        
        print("Attempting cache repairs...")
        
        repaired_strategies = []
        removed_strategies = []
        
        for strategy_key in validation_result['invalid_strategy_keys']:
            strategy_dir = self.cache_dir / "strategies" / strategy_key
            
            # If directory doesn't exist, just remove from index
            if not strategy_dir.exists():
                if strategy_key in self.strategy_cache._index['strategies']:
                    del self.strategy_cache._index['strategies'][strategy_key]
                    removed_strategies.append(strategy_key)
                continue
            
            # Try to repair missing metadata files
            try:
                self._repair_strategy_metadata(strategy_key, strategy_dir)
                repaired_strategies.append(strategy_key)
            except Exception as e:
                print(f"Could not repair {strategy_key}: {e}")
                # Remove completely corrupted entries
                shutil.rmtree(strategy_dir, ignore_errors=True)
                if strategy_key in self.strategy_cache._index['strategies']:
                    del self.strategy_cache._index['strategies'][strategy_key]
                removed_strategies.append(strategy_key)
        
        # Save updated index
        self.strategy_cache._save_index()
        
        return {
            'repaired_strategies': len(repaired_strategies),
            'removed_strategies': len(removed_strategies),
            'repaired_keys': repaired_strategies,
            'removed_keys': removed_strategies
        }
    
    def get_cache_overview(self) -> Dict[str, Any]:
        """
        Get comprehensive cache overview.
        
        Returns:
            Dictionary with cache overview
        """
        stats = self.strategy_cache.get_cache_stats()
        validation = self.validate_cache_integrity()
        
        # Calculate age distribution
        age_distribution = self._calculate_age_distribution()
        
        return {
            'statistics': stats,
            'health': {
                'is_healthy': validation['is_healthy'],
                'total_issues': len(validation['issues']),
                'invalid_strategies': validation['invalid_strategies']
            },
            'age_distribution': age_distribution,
            'recent_activity': self._get_recent_activity()
        }
    
    def export_cache_report(self, output_file: Optional[str] = None) -> str:
        """
        Export detailed cache report.
        
        Args:
            output_file: Optional output file path
            
        Returns:
            Report content as string
        """
        overview = self.get_cache_overview()
        
        report_lines = [
            "# Cache Report",
            f"Generated: {datetime.now().isoformat()}",
            "",
            "## Statistics",
            f"Total Strategies: {overview['statistics']['total_strategies']}",
            f"Total Size: {overview['statistics']['total_size_mb']} MB",
            f"Cache Directory: {overview['statistics']['cache_directory']}",
            "",
            "## Health Status",
            f"Healthy: {'Yes' if overview['health']['is_healthy'] else 'No'}",
            f"Issues: {overview['health']['total_issues']}",
            f"Invalid Strategies: {overview['health']['invalid_strategies']}",
            "",
            "## Phase Distribution"
        ]
        
        for phase, count in overview['statistics']['phase_distribution'].items():
            report_lines.append(f"{phase}: {count}")
        
        report_lines.extend([
            "",
            "## Age Distribution"
        ])
        
        for age_bucket, count in overview['age_distribution'].items():
            report_lines.append(f"{age_bucket}: {count}")
        
        report_content = "\n".join(report_lines)
        
        if output_file:
            with open(output_file, 'w') as f:
                f.write(report_content)
            print(f"Cache report saved to: {output_file}")
        
        return report_content
    
    def _repair_strategy_metadata(self, strategy_key: str, strategy_dir: Path) -> None:
        """Attempt to repair strategy metadata files."""
        # Try to repair fingerprint.txt
        fingerprint_file = strategy_dir / "fingerprint.txt"
        if not fingerprint_file.exists():
            with open(fingerprint_file, 'w') as f:
                f.write(strategy_key)
        
        # Try to repair metadata.json with minimal info
        metadata_file = strategy_dir / "metadata.json"
        if not metadata_file.exists():
            minimal_metadata = {
                'fingerprint': strategy_key,
                'strategy_class': 'Unknown',
                'param_grid': {},
                'data_metadata': {},
                'config_hash': 'unknown',
                'repaired_at': datetime.now().isoformat()
            }
            
            import json
            with open(metadata_file, 'w') as f:
                json.dump(minimal_metadata, f, indent=2)
    
    def _calculate_age_distribution(self) -> Dict[str, int]:
        """Calculate age distribution of cached strategies."""
        now = datetime.now()
        age_buckets = {
            '< 1 day': 0,
            '1-7 days': 0,
            '1-4 weeks': 0,
            '1-6 months': 0,
            '> 6 months': 0
        }
        
        for strategy_info in self.strategy_cache.list_all_strategies():
            last_updated = strategy_info.get('last_updated', strategy_info.get('first_cached'))
            if last_updated:
                try:
                    updated_date = datetime.fromisoformat(last_updated.replace('Z', '+00:00'))
                    age = now - updated_date
                    
                    if age.days < 1:
                        age_buckets['< 1 day'] += 1
                    elif age.days <= 7:
                        age_buckets['1-7 days'] += 1
                    elif age.days <= 28:
                        age_buckets['1-4 weeks'] += 1
                    elif age.days <= 180:
                        age_buckets['1-6 months'] += 1
                    else:
                        age_buckets['> 6 months'] += 1
                        
                except (ValueError, TypeError):
                    continue
        
        return age_buckets
    
    def _get_recent_activity(self, days: int = 7) -> Dict[str, Any]:
        """Get recent cache activity."""
        cutoff_date = datetime.now() - timedelta(days=days)
        recent_strategies = []
        
        for strategy_info in self.strategy_cache.list_all_strategies():
            last_updated = strategy_info.get('last_updated', strategy_info.get('first_cached'))
            if last_updated:
                try:
                    updated_date = datetime.fromisoformat(last_updated.replace('Z', '+00:00'))
                    if updated_date >= cutoff_date:
                        recent_strategies.append({
                            'fingerprint': strategy_info['fingerprint'],
                            'strategy_class': strategy_info.get('strategy_class', 'Unknown'),
                            'last_updated': last_updated,
                            'phases': list(strategy_info.get('phases', {}).keys())
                        })
                except (ValueError, TypeError):
                    continue
        
        return {
            'period_days': days,
            'active_strategies': len(recent_strategies),
            'strategies': recent_strategies
        }