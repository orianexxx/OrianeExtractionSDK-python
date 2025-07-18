# OrianeExtractionSDK Test Suite

This directory contains comprehensive tests for the OrianeExtractionSDK, designed to validate the full video processing pipeline for production readiness.

## Test Structure

```
tests/
├── .output/                    # Test output directory (frames, results, etc.)
├── assets/                     # Test assets (videos, images)
├── conftest.py                 # Test configuration and fixtures
├── test_setup_verification.py  # Setup and environment verification
├── test_production_pipeline.py # Production pipeline tests
├── test_integration_full_pipeline.py # Integration tests
├── test_unit_config.py         # Unit tests for configuration
├── test_unit_processors.py     # Unit tests for processors
├── run_tests.py                # Test runner script
└── README.md                   # This file
```

## Test Categories

### 1. Setup Verification (`test_setup_verification.py`)
- **Purpose**: Verify test environment and basic setup
- **Tests**:
  - Asset directory existence and accessibility
  - Output directory creation and permissions
  - SDK initialization
  - Video file access and validation
  - Python environment and dependencies
  - Directory structure validation

### 2. Production Pipeline (`test_production_pipeline.py`)
- **Purpose**: Comprehensive production-ready testing
- **Test Classes**:
  - `TestFullPipelineProcessing`: Complete video processing pipeline
  - `TestPerformanceAndOptimization`: Performance benchmarks and optimization
  - `TestErrorHandlingAndEdgeCases`: Error handling and edge cases
  - `TestConfigurationScenarios`: Various configuration scenarios
  - `TestResourceManagement`: Resource management and cleanup

### 3. Integration Tests (`test_integration_full_pipeline.py`)
- **Purpose**: Test complete workflows and integration points
- **Focus**: Real video processing with complete pipeline validation

### 4. Unit Tests (`test_unit_*.py`)
- **Purpose**: Test individual components in isolation
- **Focus**: Configuration validation, processor functionality

## Key Test Features

### Full Pipeline Testing
- **Single Video Processing**: Complete pipeline with all features
- **Batch Processing**: Multiple video processing with concurrency
- **Frame Extraction**: Standalone frame extraction functionality
- **Embedding Generation**: Vector embedding creation and validation
- **Text Encoding**: Cross-modal text-to-embedding functionality
- **Similarity Computing**: Cosine similarity and frame search

### Performance Testing
- **Benchmark Testing**: Multiple iterations for consistency
- **Memory Monitoring**: Memory usage tracking and validation
- **Concurrency Testing**: Sequential vs. concurrent processing efficiency

### Error Handling
- **Invalid Files**: Non-existent and corrupted video handling
- **Permission Errors**: Access and write permission validation
- **Mixed Inputs**: Valid and invalid video combinations
- **Edge Cases**: Empty lists, malformed data

### Configuration Testing
- **Minimal Configuration**: Basic processing with minimal features
- **High-Performance Configuration**: Optimized settings for speed
- **Dynamic Updates**: Runtime configuration changes
- **Resource Management**: Cleanup and statistics

## Running Tests

### Using the Test Runner

```bash
# Run all tests
python tests/run_tests.py --all

# Run specific test categories
python tests/run_tests.py --unit          # Unit tests only
python tests/run_tests.py --integration   # Integration tests
python tests/run_tests.py --production    # Production pipeline tests
python tests/run_tests.py --performance   # Performance tests only

# Run fast tests (excludes slow tests)
python tests/run_tests.py --fast

# Run with coverage
python tests/run_tests.py --all --coverage

# Run specific test file
python tests/run_tests.py --custom test_production_pipeline.py

# Run with keyword filtering
python tests/run_tests.py --production --keyword "embedding"
```

### Using pytest directly

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_production_pipeline.py -v

# Run specific test class
pytest tests/test_production_pipeline.py::TestFullPipelineProcessing -v

# Run specific test method
pytest tests/test_production_pipeline.py::TestFullPipelineProcessing::test_single_video_complete_pipeline -v

# Run with markers
pytest -m integration -v
pytest -m "not slow" -v

# Run with output capture disabled (for debugging)
pytest tests/test_production_pipeline.py -v -s
```

## Test Assets

### Video Files
The test suite uses MP4 video files placed in `tests/assets/videos/`. These files are used for:
- Frame extraction validation
- Processing pipeline testing
- Performance benchmarking
- Error handling validation

### Output Directory
All test outputs are stored in `tests/.output/` with subdirectories for different test types:
- `frames_only/`: Frame extraction outputs
- `single_video/`: Single video processing results
- `batch_videos/`: Batch processing results
- `embeddings/`: Embedding generation outputs
- `serialization/`: Result serialization outputs
- `performance/`: Performance test outputs

## Test Results

### Sample Processing Result
```json
{
  "video_path": "/path/to/video.mp4",
  "success": true,
  "error": null,
  "frames_extracted": 5,
  "frames_deduplicated": 5,
  "embeddings_generated": 5,
  "processing_time": 1.385,
  "frames_paths": [
    "tests/.output/1_0.00.png",
    "tests/.output/2_11.01.png",
    "tests/.output/3_22.02.png",
    "tests/.output/4_33.03.png",
    "tests/.output/5_44.04.png"
  ],
  "metadata": {
    "code": "video_name",
    "cropped": true,
    "deduplicated": true,
    "embeddings_generated": true
  }
}
```

### Performance Metrics
- **Processing Time**: Typically 1-3 seconds per video
- **Memory Usage**: Monitored to stay under 2GB increase
- **Concurrency**: Batch processing provides 1.5-2x efficiency
- **Frame Quality**: All extracted frames validated for size and format

## Test Configuration

### Test SDK Configuration
```python
SDKConfig(
    batch_size=4,
    max_workers=2,
    crop_enabled=True,
    dedup_enabled=True,
    output_embeddings=True,
    model_device="cpu",  # CPU for testing consistency
    test_mode=True,      # Uses mock processors
    frames_dir=OUTPUT_DIR / "frames",
    tmp_dir=OUTPUT_DIR / "tmp"
)
```

### Environment Variables
Tests can be configured using environment variables:
```bash
VP_BATCH_SIZE=8
VP_MAX_WORKERS=4
MODEL_DEVICE=cpu
TEST_MODE=1
```

## Troubleshooting

### Common Issues

1. **Missing video assets**: Ensure video files are in `tests/assets/videos/`
2. **Permission errors**: Check write permissions for `tests/.output/`
3. **Memory issues**: Reduce batch size or use fewer concurrent workers
4. **SDK initialization failures**: Verify test_mode is enabled

### Debug Mode
```bash
# Run with debug output
python tests/run_tests.py --production --debug --no-capture

# Run specific test with verbose output
pytest tests/test_production_pipeline.py::TestFullPipelineProcessing::test_single_video_complete_pipeline -v -s --tb=long
```

## Continuous Integration

The test suite is designed for CI/CD environments:
- **Fast execution**: Unit tests complete in seconds
- **Isolation**: Each test is independent
- **Cleanup**: Automatic cleanup of temporary files
- **Reporting**: Comprehensive test result reporting
- **Markers**: Tests categorized for selective execution

## Contributing

When adding new tests:
1. Follow the existing test structure
2. Use appropriate pytest markers (`@pytest.mark.integration`, `@pytest.mark.slow`)
3. Include comprehensive assertions
4. Add descriptive test names and docstrings
5. Ensure tests are independent and can run in any order
6. Use the provided fixtures for consistency

## Performance Benchmarks

### Typical Performance (Test Environment)
- **Single Video**: 1-3 seconds (5 frames)
- **Batch Processing**: 1.5-2x efficiency gain
- **Memory Usage**: < 2GB increase
- **Frame Extraction**: ~1 second per video
- **Embedding Generation**: ~0.1 second per batch

### Production Recommendations
- Use GPU acceleration for better performance
- Optimize batch sizes based on available memory
- Enable concurrent processing for multiple videos
- Monitor memory usage in production environments
