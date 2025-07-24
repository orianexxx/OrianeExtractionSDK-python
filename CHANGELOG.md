# Changelog

All notable changes to the OrianeExtractionSDK project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.1] - 2025-07-24

### Added
- Automatic `.env` file creation with comprehensive default configuration
- New `create_default_env` parameter in SDK initialization methods
- Enhanced `SDKConfig.from_env()` method with automatic environment file generation
- Comprehensive example script demonstrating automatic `.env` file creation functionality
- Detailed configuration file with all available settings and documentation

### Changed
- SDK initialization now automatically creates `.env` file if none exists (can be disabled)
- Enhanced configuration loading with better default value handling
- Updated method signatures in both sync and async SDK classes
- Improved configuration documentation in generated `.env` files

### Technical Details
- Added `_create_default_env_file()` method to `SDKConfig` class
- Updated unit tests to cover automatic `.env` file creation scenarios
- Enhanced SDK method documentation with new initialization parameters
- Added comprehensive example script in `examples/auto_env_demo.py`

## [1.2.0] - 2025-07-20

### Added
- Enhanced pipeline logging with emoji support and better formatting
- Stage-based logging with performance indicators (⚡🔄🐌🚨)
- Progress bars with emoji visual indicators
- Specialized logging methods for GPU/CPU operations, file operations, model operations, and batch processing
- Color-coded console output with timestamps
- Performance-aware duration formatting

### Changed
- Completely redesigned logging system in `utils.py` for better readability and debugging
- Updated core pipeline logging to use stage-based approach with timing information
- Enhanced log messages with contextual information and visual indicators
- Improved pipeline visibility with detailed stage tracking

### Technical Details
- Added `ProcessingStage` enum for standardized pipeline stage tracking
- Implemented `PipelineLogger` class with specialized logging methods
- Created `ColoredFormatter` for terminal color support
- Enhanced existing utility functions with better formatting

## [1.1.0] - 2025-07-18

### Added
- Introduced smart GPU/CPU selection for more efficient processing
- New configuration options in `.env.gpu_optimized` for GPU performance optimization
- `gpu_performance_fixes_usage.md` guide added for better GPU performance fixes usage
- Added detailed logging for video file information

### Changed
- Updated configuration keys to `ORIANE_` prefix for consistency
- Optimized GPU scene detection with multiple strategy attempts
- Enhanced CPU-only scene detection

### Removed
- Deprecated performance testing scripts and replaced with comprehensive test runner `run_tests.py`

## [Unreleased]

### Added
- Local processing only architecture
- Comprehensive exception handling with proper initializers
- Streamlined core processing pipeline
- Focus on hardware-accelerated video processing
- Local output directory configurations

### Changed
- **BREAKING**: Removed all external storage dependencies (S3, PostgreSQL, Qdrant)
- **BREAKING**: Simplified SDK to focus on local video processing only
- Updated `core.py` to remove storage-related methods
- Consolidated duplicate core files (`core.py` and `core_new.py`)
- Completed exception classes with proper `__init__` methods
- Updated configuration to focus on local processing settings
- Simplified pipeline flow to 4 main steps: border cropping, scene extraction, deduplication, and embedding generation

### Removed
- **BREAKING**: S3 integration and upload/download functionality
- **BREAKING**: PostgreSQL database integration
- **BREAKING**: Qdrant vector database integration
- **BREAKING**: `StorageProcessor` class
- **BREAKING**: External storage configuration variables
- **BREAKING**: `download_and_process_video` method
- Duplicate `core_new.py` file
- Storage-related dependencies from requirements
- Database connection and storage methods
- External service troubleshooting from documentation

### Fixed
- Exception classes now have proper `__init__` methods
- Removed incomplete exception class definitions
- Consolidated duplicate code across core files
- Updated documentation to reflect local processing focus
- Removed outdated usage examples and configuration

### Technical Details
- Maintained GPU acceleration support (CUDA/MPS)
- Kept FFmpeg-based scene frame extraction
- Preserved perceptual hashing for deduplication
- Maintained CLIP model support for embeddings
- Kept batch processing capabilities
- Maintained multi-threaded frame processing

## [Previous Versions]

### [1.0.0] - Initial Release
- GPU-accelerated video processing pipeline
- Scene frame extraction using FFmpeg
- Border cropping capabilities
- Frame deduplication using perceptual hashing
- CLIP model-based embedding generation
- S3 integration for storage (now removed)
- PostgreSQL integration for metadata (now removed)
- Qdrant vector database integration (now removed)
- Batch processing support
- Environment-based configuration

---

**Note**: This changelog documents the major refactoring from a cloud-integrated SDK to a local processing-only SDK. The current version focuses on providing a clean, maintainable, and efficient local video processing pipeline without external dependencies.
