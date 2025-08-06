"""
Global Validation Logger Instance

Creates a single validation logger instance that can be imported and used
throughout all modules in the trading factory system.
"""

from .validation_logger import ValidationLogger, ValidationLoggerConfig, LogLevel

# Create the global logger configuration  
logger_config = ValidationLoggerConfig()  # Default NORMAL level

# Create the global logger instance
validation_logger = ValidationLogger(logger_config)

# Export for easy importing
__all__ = ['validation_logger']