# Cache Management Tools

Simple CLI tools for managing the persistent caching system.

## Tools Overview

### 🔍 Cache Inspector (`cache_inspector.py`)
Interactive tool for cache exploration and debugging.

**Features:**
- Cache overview with statistics and health status
- List all cached strategies with details
- Inspect specific strategies in detail
- Validate cache integrity
- Export cache reports

**Usage:**
```bash
# Interactive mode
python cache_inspector.py

# Use custom cache directory
python cache_inspector.py /path/to/cache
```

### 🧹 Cache Cleaner (`cache_cleaner.py`)
Automated cleanup tool for cache maintenance.

**Features:**
- Age-based cleanup (remove old entries)
- Full cleanup (remove all entries)
- Cache repair functionality
- Dry-run mode for safe testing

**Usage:**
```bash
# Interactive mode
python cache_cleaner.py

# Age-based cleanup (30 days default)
python cache_cleaner.py --max-age-days 7

# Dry run to see what would be cleaned
python cache_cleaner.py --dry-run

# Full cleanup (removes everything!)
python cache_cleaner.py --full-clean

# Repair cache integrity issues
python cache_cleaner.py --repair

# Use custom cache directory
python cache_cleaner.py /path/to/cache --dry-run
```

## Examples

### Inspect Cache Status
```bash
python cache_inspector.py
# Select option 1 for cache overview
```

### Clean Old Entries
```bash
# Remove entries older than 7 days
python cache_cleaner.py --max-age-days 7

# Test what would be removed (dry run)
python cache_cleaner.py --max-age-days 7 --dry-run
```

### Emergency Full Cleanup
```bash
# Remove all cached strategies (use with caution!)
python cache_cleaner.py --full-clean
```

## Safety Features

- **Dry-run mode**: Test operations without making changes
- **Interactive confirmations**: Multiple confirmations for destructive operations
- **Detailed reporting**: Clear information about what will be affected
- **Fallback safety**: Cache corruption automatically falls back to computation

## Integration

These tools use the same `CacheManager` class as the main system, ensuring consistency and reliability. All operations are logged and provide detailed feedback about the results.