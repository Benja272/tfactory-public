#!/usr/bin/env python3
"""
Cache Cleaner Tool

Automated cleanup tool for the persistent caching system.
Provides age-based cleanup and full cleanup functionality.

Usage:
    python cache_cleaner.py [cache_directory] [--dry-run] [--max-age-days N] [--full-clean]
"""

import sys
import os
import argparse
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


def confirm_action(message: str, default: bool = False) -> bool:
    """Ask user for confirmation."""
    suffix = " [Y/n]" if default else " [y/N]"
    response = input(f"{message}{suffix}: ").strip().lower()
    
    if not response:
        return default
    return response in ['y', 'yes']


def age_based_cleanup(cache_manager: CacheManager, max_age_days: int, dry_run: bool = False):
    """Perform age-based cleanup of cache entries."""
    print_separator(f"AGE-BASED CLEANUP ({max_age_days} days)")
    
    if dry_run:
        print("🔍 DRY RUN MODE - No changes will be made")
    
    # Get cleanup statistics
    if dry_run:
        # For dry run, we need to simulate the cleanup
        from datetime import datetime, timedelta
        cutoff_date = datetime.now() - timedelta(days=max_age_days)
        
        strategies_to_clean = []
        total_size_to_free = 0
        
        for strategy_info in cache_manager.strategy_cache.list_all_strategies():
            strategy_key = strategy_info['fingerprint']
            last_updated = strategy_info.get('last_updated', strategy_info.get('first_cached'))
            
            if last_updated:
                try:
                    last_updated_date = datetime.fromisoformat(last_updated.replace('Z', '+00:00'))
                    if last_updated_date < cutoff_date:
                        strategies_to_clean.append(strategy_key)
                        
                        # Calculate size
                        strategy_dir = cache_manager.cache_dir / "strategies" / strategy_key
                        if strategy_dir.exists():
                            size = sum(f.stat().st_size for f in strategy_dir.rglob('*') if f.is_file())
                            total_size_to_free += size
                except (ValueError, TypeError):
                    continue
        
        result = {
            'cleaned_strategies': len(strategies_to_clean),
            'strategy_keys': strategies_to_clean,
            'size_freed_bytes': total_size_to_free,
            'size_freed_mb': round(total_size_to_free / (1024 * 1024), 2)
        }
        
        print("🔍 Dry run results:")
    else:
        # Actual cleanup
        result = cache_manager.cleanup_old_cache(max_age_days)
    
    print(f"Strategies to clean: {result['cleaned_strategies']}")
    print(f"Space to free: {result['size_freed_mb']} MB ({result['size_freed_bytes']:,} bytes)")
    
    if result['strategy_keys']:
        print(f"\nStrategy fingerprints:")
        for key in result['strategy_keys']:
            print(f"  • {key}")
    
    if not dry_run and result['cleaned_strategies'] > 0:
        print(f"\n✅ Cleanup completed successfully!")
    elif dry_run and result['cleaned_strategies'] > 0:
        print(f"\n🔍 Dry run completed - use without --dry-run to apply changes")
    else:
        print(f"\n✅ No strategies older than {max_age_days} days found")


def full_cleanup(cache_manager: CacheManager, dry_run: bool = False):
    """Perform full cleanup of all cache entries."""
    print_separator("FULL CLEANUP")
    
    if dry_run:
        print("🔍 DRY RUN MODE - No changes will be made")
    
    # Get current cache statistics
    stats = cache_manager.strategy_cache.get_cache_stats()
    strategies = cache_manager.strategy_cache.list_all_strategies()
    
    print(f"Current cache status:")
    print(f"  Total strategies: {stats['total_strategies']}")
    print(f"  Total size: {stats['total_size_mb']} MB ({stats['total_size_bytes']:,} bytes)")
    print(f"  Cache directory: {stats['cache_directory']}")
    
    if stats['total_strategies'] == 0:
        print("\n✅ Cache is already empty")
        return
    
    # Show what will be cleaned
    print(f"\nStrategies to remove:")
    for strategy in strategies:
        fingerprint = strategy['fingerprint']
        strategy_class = strategy.get('strategy_class', 'Unknown')
        phases = len(strategy.get('phases', {}))
        print(f"  • {strategy_class} ({fingerprint[:16]}...) - {phases} phases")
    
    if dry_run:
        print(f"\n🔍 Dry run completed - would remove {len(strategies)} strategies")
        print(f"🔍 Total space that would be freed: {stats['total_size_mb']} MB")
        return
    
    # Confirm full cleanup
    print(f"\n⚠️  WARNING: This will permanently delete ALL cached strategies!")
    print(f"⚠️  {stats['total_strategies']} strategies will be removed")
    print(f"⚠️  {stats['total_size_mb']} MB will be freed")
    
    if not confirm_action("Are you sure you want to proceed?", False):
        print("❌ Full cleanup cancelled")
        return
    
    # Double confirmation for safety
    if not confirm_action("This action cannot be undone. Continue?", False):
        print("❌ Full cleanup cancelled")
        return
    
    # Perform full cleanup
    print("\n🧹 Performing full cleanup...")
    
    cleaned_count = 0
    total_freed = 0
    
    for strategy in strategies:
        from src.core.cache.fingerprint import StrategyFingerprint
        
        # Create dummy fingerprint for cleanup
        dummy_fingerprint = StrategyFingerprint(
            fingerprint=strategy['fingerprint'],
            strategy_class=strategy.get('strategy_class', 'Unknown'),
            param_grid={},
            data_metadata={},
            config_hash=""
        )
        
        # Calculate size before deletion
        strategy_dir = cache_manager.strategy_cache.get_strategy_dir(dummy_fingerprint)
        if strategy_dir.exists():
            size = sum(f.stat().st_size for f in strategy_dir.rglob('*') if f.is_file())
            total_freed += size
        
        # Remove strategy
        if cache_manager.strategy_cache.clear_strategy_cache(dummy_fingerprint):
            cleaned_count += 1
    
    print(f"\n✅ Full cleanup completed!")
    print(f"✅ Removed {cleaned_count} strategies")
    print(f"✅ Freed {round(total_freed / (1024 * 1024), 2)} MB ({total_freed:,} bytes)")


def repair_cache(cache_manager: CacheManager, dry_run: bool = False):
    """Repair cache integrity issues."""
    print_separator("CACHE REPAIR")
    
    if dry_run:
        print("🔍 DRY RUN MODE - No changes will be made")
    
    # First validate to see what needs repair
    validation = cache_manager.validate_cache_integrity()
    
    print(f"Cache Health Check:")
    print(f"  Total strategies: {validation['total_strategies']}")
    print(f"  Valid strategies: {validation['valid_strategies']}")
    print(f"  Invalid strategies: {validation['invalid_strategies']}")
    print(f"  Issues found: {len(validation['issues'])}")
    
    if validation['is_healthy']:
        print("\n✅ Cache is healthy - no repairs needed")
        return
    
    print(f"\n⚠️  Issues found:")
    for issue in validation['issues']:
        print(f"    • {issue}")
    
    if dry_run:
        print(f"\n🔍 Dry run completed - would attempt to repair {validation['invalid_strategies']} strategies")
        return
    
    # Confirm repair
    if not confirm_action(f"Attempt to repair {validation['invalid_strategies']} invalid strategies?", True):
        print("❌ Cache repair cancelled")
        return
    
    # Perform repair
    print("\n🔧 Attempting cache repairs...")
    repair_result = cache_manager.repair_cache()
    
    print(f"\n✅ Repair completed!")
    print(f"✅ Repaired strategies: {repair_result['repaired_strategies']}")
    print(f"✅ Removed strategies: {repair_result['removed_strategies']}")
    
    if repair_result['repaired_keys']:
        print(f"\nRepaired strategy keys:")
        for key in repair_result['repaired_keys']:
            print(f"  • {key}")
    
    if repair_result['removed_keys']:
        print(f"\nRemoved strategy keys:")
        for key in repair_result['removed_keys']:
            print(f"  • {key}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Cache Cleaner Tool for persistent caching system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python cache_cleaner.py                           # Interactive mode
    python cache_cleaner.py --dry-run                 # Dry run with default 30 days
    python cache_cleaner.py --max-age-days 7          # Clean entries older than 7 days
    python cache_cleaner.py --full-clean              # Remove all cached strategies
    python cache_cleaner.py --repair                  # Repair cache integrity issues
    python cache_cleaner.py /path/to/cache --dry-run  # Use custom cache directory
        """
    )
    
    parser.add_argument(
        'cache_dir', 
        nargs='?', 
        default='cache',
        help='Cache directory path (default: cache)'
    )
    parser.add_argument(
        '--dry-run', 
        action='store_true',
        help='Show what would be cleaned without making changes'
    )
    parser.add_argument(
        '--max-age-days', 
        type=int, 
        default=30,
        help='Maximum age in days for cache entries (default: 30)'
    )
    parser.add_argument(
        '--full-clean', 
        action='store_true',
        help='Remove ALL cached strategies (use with caution!)'
    )
    parser.add_argument(
        '--repair', 
        action='store_true',
        help='Repair cache integrity issues'
    )
    
    args = parser.parse_args()
    
    # Initialize cache manager
    try:
        cache_manager = CacheManager(args.cache_dir)
        print(f"Cache Cleaner - Connected to: {args.cache_dir}")
        
        # Check if cache directory exists
        if not cache_manager.cache_dir.exists():
            print(f"⚠️  Cache directory does not exist: {args.cache_dir}")
            print("Nothing to clean.")
            return
        
        # Determine operation mode
        if args.full_clean:
            full_cleanup(cache_manager, args.dry_run)
        elif args.repair:
            repair_cache(cache_manager, args.dry_run)
        elif len(sys.argv) > 1:  # Command line arguments provided
            age_based_cleanup(cache_manager, args.max_age_days, args.dry_run)
        else:
            # Interactive mode
            interactive_menu(cache_manager)
            
    except Exception as e:
        print(f"Error initializing cache manager: {e}")
        sys.exit(1)


def interactive_menu(cache_manager: CacheManager):
    """Interactive menu for cache cleaning."""
    while True:
        print_separator()
        print("Cache Cleaner - Interactive Menu")
        print()
        print("1. Age-based Cleanup (30 days)")
        print("2. Age-based Cleanup (7 days)")
        print("3. Age-based Cleanup (custom days)")
        print("4. Full Cleanup (remove all)")
        print("5. Repair Cache Issues")
        print("6. Dry Run - Age-based (30 days)")
        print("0. Exit")
        print()
        
        try:
            choice = input("Select option (0-6): ").strip()
            
            if choice == '0':
                print("Goodbye!")
                break
            elif choice == '1':
                age_based_cleanup(cache_manager, 30, False)
            elif choice == '2':
                age_based_cleanup(cache_manager, 7, False)
            elif choice == '3':
                try:
                    days = int(input("Enter maximum age in days: "))
                    if days > 0:
                        age_based_cleanup(cache_manager, days, False)
                    else:
                        print("Days must be positive.")
                except ValueError:
                    print("Invalid number.")
            elif choice == '4':
                full_cleanup(cache_manager, False)
            elif choice == '5':
                repair_cache(cache_manager, False)
            elif choice == '6':
                age_based_cleanup(cache_manager, 30, True)
            else:
                print("Invalid option. Please try again.")
        
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")
        
        input("\nPress Enter to continue...")


if __name__ == "__main__":
    main()