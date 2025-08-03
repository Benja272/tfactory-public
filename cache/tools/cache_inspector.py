#!/usr/bin/env python3
"""
Cache Inspector Tool

Interactive cache exploration and debugging tool for the persistent caching system.
Provides overview, detailed inspection, and health validation of cached strategies.

Usage:
    python cache_inspector.py [cache_directory]
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any

# Add src to path for imports
script_dir = Path(__file__).parent
project_root = script_dir.parent.parent  # cache/tools/ -> cache/ -> tfactory/
sys.path.insert(0, str(project_root))

from src.core.cache import CacheManager


def print_separator(title: str = ""):
    """Print a visual separator with optional title."""
    if title:
        print(f"\n{'='*20} {title} {'='*20}")
    else:
        print("="*60)


def print_cache_overview(cache_manager: CacheManager):
    """Print comprehensive cache overview."""
    print_separator("CACHE OVERVIEW")
    
    overview = cache_manager.get_cache_overview()
    stats = overview['statistics']
    health = overview['health']
    
    print(f"Cache Directory: {stats['cache_directory']}")
    print(f"Total Strategies: {stats['total_strategies']}")
    print(f"Total Size: {stats['total_size_mb']} MB ({stats['total_size_bytes']:,} bytes)")
    print(f"Index Version: {stats['index_version']}")
    
    print(f"\nHealth Status: {'✅ HEALTHY' if health['is_healthy'] else '⚠️  ISSUES FOUND'}")
    if not health['is_healthy']:
        print(f"Total Issues: {health['total_issues']}")
        print(f"Invalid Strategies: {health['invalid_strategies']}")
    
    # Phase distribution
    if stats['phase_distribution']:
        print(f"\nPhase Distribution:")
        for phase, count in stats['phase_distribution'].items():
            print(f"  {phase}: {count}")
    
    # Age distribution
    age_dist = overview['age_distribution']
    if any(count > 0 for count in age_dist.values()):
        print(f"\nAge Distribution:")
        for age_range, count in age_dist.items():
            if count > 0:
                print(f"  {age_range}: {count}")
    
    # Recent activity
    recent = overview['recent_activity']
    if recent['active_strategies'] > 0:
        print(f"\nRecent Activity (last {recent['period_days']} days):")
        print(f"  Active Strategies: {recent['active_strategies']}")


def print_strategy_list(cache_manager: CacheManager):
    """Print list of all cached strategies."""
    print_separator("CACHED STRATEGIES")
    
    strategies = cache_manager.strategy_cache.list_all_strategies()
    
    if not strategies:
        print("No strategies found in cache.")
        return
    
    print(f"Found {len(strategies)} cached strategies:")
    print()
    
    for i, strategy in enumerate(strategies, 1):
        fingerprint = strategy['fingerprint']
        strategy_class = strategy.get('strategy_class', 'Unknown')
        symbol = strategy.get('data_symbol', 'Unknown')
        timeframe = strategy.get('data_timeframe', 'Unknown')
        rows = strategy.get('data_rows', 0)
        phases = strategy.get('phases', {})
        
        print(f"{i:2d}. {strategy_class}")
        print(f"    Fingerprint: {fingerprint}")
        print(f"    Data: {symbol} ({timeframe}) - {rows} rows")
        print(f"    Phases: {len(phases)} ({', '.join(phases.keys()) if phases else 'none'})")
        
        if 'first_cached' in strategy:
            print(f"    First Cached: {strategy['first_cached']}")
        if 'last_updated' in strategy:
            print(f"    Last Updated: {strategy['last_updated']}")
        print()


def inspect_strategy_details(cache_manager: CacheManager, fingerprint: str):
    """Print detailed information about a specific strategy."""
    print_separator(f"STRATEGY DETAILS: {fingerprint[:16]}...")
    
    # Get strategy summary
    from src.core.cache.fingerprint import StrategyFingerprint
    
    # Create dummy fingerprint object for the lookup
    dummy_fingerprint = StrategyFingerprint(
        fingerprint=fingerprint,
        strategy_class="",
        param_grid={},
        data_metadata={},
        config_hash=""
    )
    
    summary = cache_manager.strategy_cache.get_strategy_summary(dummy_fingerprint)
    
    if not summary:
        print(f"Strategy with fingerprint '{fingerprint}' not found.")
        return
    
    print(f"Strategy Class: {summary.get('strategy_class', 'Unknown')}")
    print(f"Full Fingerprint: {fingerprint}")
    
    # Data information
    print(f"\nData Information:")
    print(f"  Symbol: {summary.get('data_symbol', 'Unknown')}")
    print(f"  Timeframe: {summary.get('data_timeframe', 'Unknown')}")
    print(f"  Rows: {summary.get('data_rows', 0):,}")
    
    # Timing information
    if 'first_cached' in summary:
        print(f"\nTiming:")
        print(f"  First Cached: {summary['first_cached']}")
        if 'last_updated' in summary:
            print(f"  Last Updated: {summary['last_updated']}")
    
    # Phase details
    phases = summary.get('phases', {})
    if phases:
        print(f"\nCached Phases ({len(phases)}):")
        for phase, phase_info in phases.items():
            print(f"  {phase}:")
            print(f"    Cached At: {phase_info.get('cached_at', 'Unknown')}")
            if 'computation_time' in phase_info and phase_info['computation_time']:
                print(f"    Computation Time: {phase_info['computation_time']:.2f}s")
    
    # File system details
    strategy_dir = cache_manager.strategy_cache.get_strategy_dir(dummy_fingerprint)
    if strategy_dir.exists():
        print(f"\nFile System:")
        print(f"  Directory: {strategy_dir}")
        
        # List all files with sizes
        files = list(strategy_dir.iterdir())
        if files:
            print(f"  Files ({len(files)}):")
            total_size = 0
            for file_path in sorted(files):
                if file_path.is_file():
                    size = file_path.stat().st_size
                    total_size += size
                    print(f"    {file_path.name}: {size:,} bytes")
            print(f"  Total Size: {total_size:,} bytes ({total_size / (1024*1024):.2f} MB)")


def validate_cache_health(cache_manager: CacheManager):
    """Validate and display cache health information."""
    print_separator("CACHE HEALTH VALIDATION")
    
    validation = cache_manager.validate_cache_integrity()
    
    print(f"Total Strategies: {validation['total_strategies']}")
    print(f"Valid Strategies: {validation['valid_strategies']}")
    print(f"Invalid Strategies: {validation['invalid_strategies']}")
    print(f"Overall Health: {'✅ HEALTHY' if validation['is_healthy'] else '⚠️  ISSUES FOUND'}")
    
    if validation['issues']:
        print(f"\nIssues Found ({len(validation['issues'])}):")
        for issue in validation['issues']:
            print(f"  ⚠️  {issue}")
        
        print(f"\nInvalid Strategy Keys:")
        for key in validation['invalid_strategy_keys']:
            print(f"  • {key}")


def interactive_menu(cache_manager: CacheManager):
    """Interactive menu for cache inspection."""
    while True:
        print_separator()
        print("Cache Inspector - Interactive Menu")
        print()
        print("1. Cache Overview")
        print("2. List All Strategies")
        print("3. Inspect Specific Strategy")
        print("4. Validate Cache Health")
        print("5. Export Cache Report")
        print("0. Exit")
        print()
        
        try:
            choice = input("Select option (0-5): ").strip()
            
            if choice == '0':
                print("Goodbye!")
                break
            elif choice == '1':
                print_cache_overview(cache_manager)
            elif choice == '2':
                print_strategy_list(cache_manager)
            elif choice == '3':
                print_strategy_list(cache_manager)
                fingerprint = input("\nEnter strategy fingerprint (or partial): ").strip()
                if fingerprint:
                    # Try to find matching fingerprint
                    strategies = cache_manager.strategy_cache.list_all_strategies()
                    matches = [s for s in strategies if fingerprint in s['fingerprint']]
                    
                    if len(matches) == 1:
                        inspect_strategy_details(cache_manager, matches[0]['fingerprint'])
                    elif len(matches) > 1:
                        print(f"\nMultiple matches found ({len(matches)}):")
                        for i, match in enumerate(matches, 1):
                            print(f"  {i}. {match['fingerprint']}")
                        try:
                            idx = int(input(f"Select match (1-{len(matches)}): ")) - 1
                            if 0 <= idx < len(matches):
                                inspect_strategy_details(cache_manager, matches[idx]['fingerprint'])
                        except (ValueError, IndexError):
                            print("Invalid selection.")
                    else:
                        print("No matching strategies found.")
            elif choice == '4':
                validate_cache_health(cache_manager)
            elif choice == '5':
                filename = input("Enter output filename (or press Enter for stdout): ").strip()
                if filename:
                    report = cache_manager.export_cache_report(filename)
                    print(f"Report exported to: {filename}")
                else:
                    report = cache_manager.export_cache_report()
                    print_separator("CACHE REPORT")
                    print(report)
            else:
                print("Invalid option. Please try again.")
        
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")
        
        input("\nPress Enter to continue...")


def main():
    """Main entry point."""
    # Parse command line arguments
    cache_dir = "cache"  # Default
    if len(sys.argv) > 1:
        cache_dir = sys.argv[1]
    
    # Initialize cache manager
    try:
        cache_manager = CacheManager(cache_dir)
        print(f"Cache Inspector - Connected to: {cache_dir}")
        
        # Check if cache directory exists
        if not cache_manager.cache_dir.exists():
            print(f"⚠️  Cache directory does not exist: {cache_dir}")
            print("No cached strategies found.")
            return
        
        # Start interactive menu
        interactive_menu(cache_manager)
        
    except Exception as e:
        print(f"Error initializing cache manager: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()