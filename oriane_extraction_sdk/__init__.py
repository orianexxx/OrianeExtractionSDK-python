"""
OrianeExtractionSDK - GPU-accelerated video processing SDK

This SDK provides comprehensive video processing capabilities including:
- GPU-accelerated video cropping
- Scene frame extraction
- Frame deduplication
- Embedding inference
- Local processing focus (no external dependencies)

Author: Alex Colls

Usage:
    # Synchronous usage
    from oriane_extraction_sdk import OrianeExtractionSDK
    
    sdk = OrianeExtractionSDK()
    result = sdk.process_video("/path/to/video.mp4")
    
    # Asynchronous usage
    from oriane_extraction_sdk import AsyncOrianeExtractionSDK
    
    sdk = AsyncOrianeExtractionSDK()
    await sdk.initialize_async()
    result = await sdk.process_video_async("/path/to/video.mp4")
"""

from .core import OrianeExtractionSDK
from .core_async import AsyncOrianeExtractionSDK, SDKStatus, create_async_sdk
from .config import SDKConfig
from .exceptions import (
    OrianeExtractionError,
    VideoProcessingError,
    EmbeddingError,
    StorageError,
    ConfigurationError
)

__version__ = "1.0.0"
__author__ = "Alex Colls"

__all__ = [
    "OrianeExtractionSDK",
    "AsyncOrianeExtractionSDK",
    "SDKStatus",
    "create_async_sdk",
    "SDKConfig", 
    "OrianeExtractionError",
    "VideoProcessingError",
    "EmbeddingError",
    "StorageError",
    "ConfigurationError"
]
