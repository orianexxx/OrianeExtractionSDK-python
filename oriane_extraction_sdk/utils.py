"""
Utility functions for the OrianeExtractionSDK
"""

import logging
import sys
import time
import functools
from typing import Any, Callable, Dict, Optional
from pathlib import Path
from enum import Enum


class ProcessingStage(Enum):
    """Pipeline stages with specific emojis"""
    INIT = ("🚀", "Initialization")
    VIDEO_LOAD = ("📹", "Video Loading")
    BORDER_CROP = ("✂️", "Border Cropping") 
    SCENE_EXTRACT = ("🎬", "Scene Extraction")
    DEDUPLICATION = ("🔄", "Deduplication")
    EMBEDDING = ("🧠", "Embedding Generation")
    STORAGE = ("💾", "Storage")
    COMPLETE = ("✅", "Complete")
    FAILED = ("❌", "Failed")


class PipelineLogger:
    """Enhanced logger with emojis and better formatting for pipeline operations"""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
    
    def stage_start(self, stage: ProcessingStage, details: str = "", **kwargs):
        """Log the start of a processing stage"""
        emoji, stage_name = stage.value
        prefix = f"{emoji} [{stage_name.upper()}]"
        
        if details:
            message = f"{prefix} Starting {details}"
        else:
            message = f"{prefix} Starting"
            
        if kwargs:
            params = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
            message += f" | {params}"
            
        self.info(message)
    
    def stage_complete(self, stage: ProcessingStage, duration: float, details: str = "", **kwargs):
        """Log the completion of a processing stage with timing"""
        emoji, stage_name = stage.value
        if stage == ProcessingStage.COMPLETE:
            emoji = "✅"
        elif stage == ProcessingStage.FAILED:
            emoji = "❌"
            
        prefix = f"{emoji} [{stage_name.upper()}]"
        duration_str = format_duration(duration)
        
        # Add performance indicator based on duration
        perf_emoji = self._get_performance_emoji(duration, stage)
        
        if details:
            message = f"{perf_emoji} {prefix} Completed {details} in {duration_str}"
        else:
            message = f"{perf_emoji} {prefix} Completed in {duration_str}"
            
        if kwargs:
            params = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
            message += f" | {params}"
            
        self.info(message)
    
    def gpu_info(self, message: str, device: str = "", **kwargs):
        """Log GPU-related information"""
        if device:
            prefix = f"🚀 [GPU:{device}]"
        else:
            prefix = "🚀 [GPU]"
            
        full_message = f"{prefix} {message}"
        
        if kwargs:
            params = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
            full_message += f" | {params}"
            
        self.info(full_message)
    
    def cpu_info(self, message: str, **kwargs):
        """Log CPU-related information"""
        prefix = "🖥️ [CPU]"
        full_message = f"{prefix} {message}"
        
        if kwargs:
            params = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
            full_message += f" | {params}"
            
        self.info(full_message)
    
    def file_operation(self, operation: str, file_path: Path, size: Optional[int] = None, **kwargs):
        """Log file operations with file info"""
        prefix = "📁 [FILE]"
        
        if size is not None:
            size_str = format_bytes(size)
            message = f"{prefix} {operation}: {file_path.name} ({size_str})"
        else:
            message = f"{prefix} {operation}: {file_path.name}"
            
        if kwargs:
            params = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
            message += f" | {params}"
            
        self.info(message)
    
    def model_operation(self, operation: str, model_name: str, **kwargs):
        """Log model-related operations"""
        prefix = "🤖 [MODEL]"
        message = f"{prefix} {operation}: {model_name}"
        
        if kwargs:
            params = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
            message += f" | {params}"
            
        self.info(message)
    
    def batch_operation(self, operation: str, batch_size: int, total_items: int, **kwargs):
        """Log batch processing operations"""
        prefix = "📦 [BATCH]"
        message = f"{prefix} {operation}: {batch_size} items (total: {total_items})"
        
        if kwargs:
            params = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
            message += f" | {params}"
            
        self.info(message)
    
    def progress_update(self, stage: ProcessingStage, progress: float, details: str = "", **kwargs):
        """Log progress within a stage"""
        emoji, stage_name = stage.value
        prefix = f"{emoji} [{stage_name.upper()}]"
        
        # Progress bar with emojis
        progress_bar = self._create_progress_bar(progress)
        
        if details:
            message = f"{prefix} {progress_bar} {progress:.1f}% - {details}"
        else:
            message = f"{prefix} {progress_bar} {progress:.1f}%"
            
        if kwargs:
            params = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
            message += f" | {params}"
            
        self.info(message)
    
    def debug(self, message: str):
        """Debug level logging"""
        self.logger.debug(message)
    
    def info(self, message: str):
        """Info level logging"""
        self.logger.info(message)
    
    def warning(self, message: str):
        """Warning level logging"""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Error level logging"""
        self.logger.error(message)
    
    def critical(self, message: str):
        """Critical level logging"""
        self.logger.critical(message)
    
    def exception(self, message: str):
        """Exception level logging with traceback"""
        self.logger.exception(message)
    
    def _get_performance_emoji(self, duration: float, stage: ProcessingStage) -> str:
        """Get performance emoji based on duration and stage"""
        # Define expected durations for different stages (in seconds)
        stage_thresholds = {
            ProcessingStage.VIDEO_LOAD: (1, 5, 15),
            ProcessingStage.BORDER_CROP: (2, 10, 30),
            ProcessingStage.SCENE_EXTRACT: (5, 20, 60),
            ProcessingStage.DEDUPLICATION: (1, 5, 15),
            ProcessingStage.EMBEDDING: (10, 30, 90),
            ProcessingStage.STORAGE: (1, 5, 15),
        }
        
        thresholds = stage_thresholds.get(stage, (1, 5, 15))
        fast, normal, slow = thresholds
        
        if duration < fast:
            return "⚡"
        elif duration < normal:
            return "🔄"
        elif duration < slow:
            return "🐌"
        else:
            return "🚨"
    
    def _create_progress_bar(self, progress: float) -> str:
        """Create emoji-based progress bar"""
        # Normalize progress to 0-100
        progress = max(0, min(100, progress))
        
        # Create progress bar with blocks
        filled_blocks = int(progress / 10)
        empty_blocks = 10 - filled_blocks
        
        bar = "🟩" * filled_blocks + "⬜" * empty_blocks
        return f"[{bar}]"


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors and better timestamp formatting"""
    
    def __init__(self):
        super().__init__()
        
        # Color codes
        self.colors = {
            logging.DEBUG: "\033[36m",    # Cyan
            logging.INFO: "\033[32m",     # Green
            logging.WARNING: "\033[33m",  # Yellow
            logging.ERROR: "\033[31m",    # Red
            logging.CRITICAL: "\033[35m", # Magenta
        }
        self.reset = "\033[0m"
    
    def format(self, record):
        # Get color for log level
        color = self.colors.get(record.levelno, "")
        
        # Format timestamp
        timestamp = time.strftime("%H:%M:%S", time.localtime(record.created))
        
        # Create formatted message
        if color and sys.stdout.isatty():  # Only use colors in terminal
            formatted = f"{color}{timestamp}{self.reset} {record.getMessage()}"
        else:
            formatted = f"{timestamp} {record.getMessage()}"
        
        return formatted


def setup_logging(level: int = logging.INFO) -> PipelineLogger:
    """Setup logging configuration with emojis and better formatting"""
    # Get root logger for SDK
    base_logger = logging.getLogger('oriane_extraction_sdk')
    base_logger.setLevel(level)
    
    # Only add handler if none exists
    if not base_logger.handlers:
        # Console handler with colors
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        
        # Custom formatter
        formatter = ColoredFormatter()
        console_handler.setFormatter(formatter)
        
        base_logger.addHandler(console_handler)
    
    # Create and return pipeline logger
    pipeline_logger = PipelineLogger(base_logger)
    pipeline_logger.info("🚀 Pipeline logging initialized with emoji support")
    return pipeline_logger


def get_logger(name: str) -> PipelineLogger:
    """Get a logger instance with pipeline logging features"""
    base_logger = logging.getLogger(f'oriane_extraction_sdk.{name}')
    return PipelineLogger(base_logger)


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
