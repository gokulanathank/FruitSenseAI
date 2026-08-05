"""
FruitSense AI - Logger Module

This module provides logging configuration and utilities for the FruitSense AI system.
"""

import sys
import os
from pathlib import Path
from typing import Optional, Dict, Any, Callable
from functools import wraps
import time
from loguru import logger
from app.utils.config import get_config


def setup_logging(
    log_level: Optional[str] = None,
    log_file: Optional[str] = None,
    log_dir: Optional[str] = None
) -> None:
    """
    Setup logging configuration.
    
    Args:
        log_level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Log file name
        log_dir: Log directory
    """
    # Get configuration
    config = get_config("logging", {})
    
    # Determine log level
    if log_level is None:
        log_level = config.get("level", "INFO")
    
    # Remove default handler
    logger.remove()
    
    # Format
    log_format = config.get(
        "format",
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | {message}"
    )
    
    # Add console handler
    logger.add(
        sys.stdout,
        format=log_format,
        level=log_level,
        colorize=True,
    )
    
    # Add file handler if log_dir is specified
    log_dir_path = log_dir or config.get("log_dir", "logs")
    
    if log_dir_path:
        log_dir_path = Path(log_dir_path)
        log_dir_path.mkdir(parents=True, exist_ok=True)
        
        log_file_name = log_file or "fruitsense.log"
        log_file_path = log_dir_path / log_file_name
        
        # Get rotation and retention settings
        rotation = config.get("file_rotation", "1 day")
        retention = config.get("file_retention", "30 days")
        
        logger.add(
            str(log_file_path),
            format=log_format,
            level=log_level,
            rotation=rotation,
            retention=retention,
            compression="zip",
            enqueue=True,
        )
    
    # Set environment variable for other modules
    os.environ["LOGURU_LEVEL"] = log_level
    
    logger.info(f"Logging initialized at level: {log_level}")
    logger.info(f"Log file: {log_file_path if log_dir_path else 'None'}")




def get_logger(name: Optional[str] = None) -> Any:
    """
    Get a logger instance.
    
    Args:
        name: Logger name
        
    Returns:
        logger: Loguru logger instance
    """
    if name:
        return logger.bind(name=name)
    return logger


def log_execution_time(func: Callable) -> Callable:
    """
    Decorator to log function execution time.
    
    Args:
        func: Function to decorate
        
    Returns:
        Callable: Decorated function
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            execution_time = (time.time() - start_time) * 1000
            logger.info(
                f"{func.__name__} executed in {execution_time:.2f}ms",
                extra={"function": func.__name__, "execution_time_ms": execution_time}
            )
            return result
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            logger.error(
                f"{func.__name__} failed after {execution_time:.2f}ms: {e}",
                extra={"function": func.__name__, "execution_time_ms": execution_time},
                exc_info=True
            )
            raise
    
    return wrapper


def log_async_execution_time(func: Callable) -> Callable:
    """
    Decorator to log async function execution time.
    
    Args:
        func: Async function to decorate
        
    Returns:
        Callable: Decorated async function
    """
    @wraps(func)
    async def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = await func(*args, **kwargs)
            execution_time = (time.time() - start_time) * 1000
            logger.info(
                f"{func.__name__} executed in {execution_time:.2f}ms",
                extra={"function": func.__name__, "execution_time_ms": execution_time}
            )
            return result
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            logger.error(
                f"{func.__name__} failed after {execution_time:.2f}ms: {e}",
                extra={"function": func.__name__, "execution_time_ms": execution_time},
                exc_info=True
            )
            raise
    
    return wrapper


def log_debug(message: str, **kwargs) -> None:
    """Log a debug message."""
    logger.debug(message, **kwargs)


def log_info(message: str, **kwargs) -> None:
    """Log an info message."""
    logger.info(message, **kwargs)


def log_warning(message: str, **kwargs) -> None:
    """Log a warning message."""
    logger.warning(message, **kwargs)


def log_error(message: str, **kwargs) -> None:
    """Log an error message."""
    logger.error(message, **kwargs)


def log_critical(message: str, **kwargs) -> None:
    """Log a critical message."""
    logger.critical(message, **kwargs)


def log_exception(message: str, **kwargs) -> None:
    """Log an exception."""
    logger.exception(message, **kwargs)


class LoggerContext:
    """
    Context manager for adding context to logs.
    """
    
    def __init__(self, **kwargs):
        """
        Initialize context.
        
        Args:
            **kwargs: Context key-value pairs
        """
        self.context = kwargs
        self._bound_logger = None
    
    def __enter__(self):
        """Enter the context."""
        self._bound_logger = logger.bind(**self.context)
        return self._bound_logger
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit the context."""
        pass


def with_context(**kwargs):
    """
    Context manager for logging with context.
    
    Args:
        **kwargs: Context key-value pairs
        
    Returns:
        LoggerContext: Logger context
    """
    return LoggerContext(**kwargs)


# Initialize logging on import
setup_logging()



