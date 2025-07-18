"""
Utility functions for the OrianeExtractionSDK
"""

import logging
import time
import functools
from typing import Any, Callable, Dict
from pathlib import Path


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Setup logging configuration"""
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    logger = logging.getLogger('oriane_extraction_sdk')
    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance"""
    return logging.getLogger(f'oriane_extraction_sdk.{name}')


def profile_operation(func: Callable) -> Callable:
    """Decorator to profile function execution time"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        
        logger = get_logger(func.__module__)
        logger.debug(f"[profile] {func.__name__} took {end_time - start_time:.2f}s")
        
        return result
    return wrapper


def ensure_directory(path: Path) -> Path:
    """Ensure directory exists and return it"""
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_file_size(path: Path) -> int:
    """Get file size in bytes"""
    try:
        return path.stat().st_size
    except Exception:
        return 0


def format_bytes(size: int) -> str:
    """Format bytes as human readable string"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def format_duration(seconds: float) -> str:
    """Format duration in seconds as human readable string"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"
