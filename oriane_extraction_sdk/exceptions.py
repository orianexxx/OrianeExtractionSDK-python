"""
Exception classes for the OrianeExtractionSDK
"""


class OrianeExtractionError(Exception):
    """Base exception class for all SDK errors"""
    pass


class VideoProcessingError(OrianeExtractionError):
    """Raised when video processing operations fail"""
    def __init__(self, message: str):
        super().__init__(message)


class EmbeddingError(OrianeExtractionError):
    """Raised when embedding inference fails"""
    def __init__(self, message: str):
        super().__init__(message)


class ConfigurationError(OrianeExtractionError):
    """Raised when configuration is invalid or missing"""
    def __init__(self, message: str):
        super().__init__(message)


class StorageError(OrianeExtractionError):
    """Raised when storage operations fail"""
    def __init__(self, message: str):
        super().__init__(message)


class ProcessorError(OrianeExtractionError):
    """Raised when processor operations fail"""
    def __init__(self, message: str):
        super().__init__(message)
