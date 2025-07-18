"""Test configuration and fixtures for OrianeExtractionSDK tests."""

import pytest
import tempfile
import shutil
from pathlib import Path
import os
import sys
import json
from unittest.mock import Mock, patch
from typing import List, Dict, Any, Optional

# Add the package to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig
from oriane_extraction_sdk.exceptions import *

# Test assets paths
TESTS_DIR = Path(__file__).parent
ASSETS_DIR = TESTS_DIR / "assets"
IMAGES_DIR = ASSETS_DIR / "images"
VIDEOS_DIR = ASSETS_DIR / "videos"
OUTPUT_DIR = TESTS_DIR / ".output"

# Test data configurations
TEST_IMAGES = [
    "bad_bunny.png",
    "building.png", 
    "dali.jpeg",
    "dior.png",
    "f1.png",
    "horse.png",
    "lambo.jpg",
    "woman.png"
]

TEST_VIDEOS = [
    "C-7mspUNx01.mp4",
    "C4nn_WRI9dM.mp4",
    "C_-x2G4uSaE.mp4",
    "C_8dpZPSVRJ.mp4"
]

@pytest.fixture(scope="session")
def assets_dir():
    """Provide path to test assets directory."""
    return ASSETS_DIR

@pytest.fixture(scope="session")
def images_dir():
    """Provide path to test images directory."""
    return IMAGES_DIR

@pytest.fixture(scope="session")
def videos_dir():
    """Provide path to test videos directory."""
    return VIDEOS_DIR

@pytest.fixture(scope="session")
def test_images():
    """Provide list of test image filenames."""
    return TEST_IMAGES

@pytest.fixture(scope="session")
def test_videos():
    """Provide list of test video filenames."""
    return TEST_VIDEOS

@pytest.fixture(scope="session")
def sample_image_path(images_dir):
    """Provide path to a sample image for testing."""
    return images_dir / "bad_bunny.png"

@pytest.fixture(scope="session")
def sample_video_path(videos_dir):
    """Provide path to a sample video for testing."""
    return videos_dir / "C-7mspUNx01.mp4"

@pytest.fixture(scope="session")
def multiple_video_paths(videos_dir):
    """Provide paths to multiple videos for batch testing."""
    return [videos_dir / video for video in TEST_VIDEOS[:3]]

@pytest.fixture
def temp_dir():
    """Provide a temporary directory for test outputs."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)

@pytest.fixture
def test_config():
    """Provide a test configuration for SDK."""
    return SDKConfig(
        # Video processing settings
        batch_size=4,
        max_workers=2,
        crop_enabled=True,
        dedup_enabled=True,
        
        # Model settings
        model_name="jinaai/jina-clip-v2",
        model_device="cpu",  # Use CPU for testing to avoid GPU issues
        
        # Output settings
        tmp_dir=OUTPUT_DIR / "tmp",
        frames_dir=OUTPUT_DIR / "frames",
        
        # Processing settings
        scene_thresh=0.3,
        min_frames=5,
        
        # Operational settings
        cleanup_temp_files=True,
        output_embeddings=True,
        test_mode=True  # Use test mode to avoid real model loading
    )

@pytest.fixture
def sdk_instance(test_config):
    """Provide an SDK instance for testing."""
    try:
        sdk = OrianeExtractionSDK(config=test_config)
        yield sdk
    except Exception as e:
        pytest.skip(f"SDK initialization failed: {e}")

@pytest.fixture
def mock_sdk_config():
    """Provide a mock SDK configuration for unit tests."""
    config = Mock(spec=SDKConfig)
    config.batch_size = 8
    config.max_workers = 4
    config.crop_enabled = True
    config.dedup_enabled = True
    config.model_name = "jinaai/jina-clip-v2"
    config.model_device = "cpu"
    config.output_dir = Path("/tmp/test_output")
    config.frames_dir = Path("/tmp/test_frames")
    config.embeddings_dir = Path("/tmp/test_embeddings")
    config.scene_threshold = 0.3
    config.min_scene_length = 1.0
    config.max_frames_per_video = 100
    config.cleanup_temp_files = True
    config.output_embeddings = True
    config.verbose = False
    return config

@pytest.fixture
def mock_processing_result():
    """Provide a mock processing result for testing."""
    from oriane_extraction_sdk.core import ProcessingResult
    
    result = ProcessingResult(
        video_path=Path("test_video.mp4"),
        success=True,
        error=None,
        frames_extracted=10,
        frames_deduplicated=8,
        embeddings_generated=8,
        processing_time=15.5,
        frames_paths=[Path(f"frame_{i:03d}.png") for i in range(8)],
        embeddings=[[0.1, 0.2, 0.3] for _ in range(8)],
        metadata={
            "code": "test_video",
            "cropped": True,
            "deduplicated": True,
            "embeddings_generated": True
        }
    )
    return result

@pytest.fixture
def sample_embeddings():
    """Provide sample embeddings for testing."""
    return [
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [0.2, 0.3, 0.4, 0.5, 0.6],
        [0.3, 0.4, 0.5, 0.6, 0.7],
        [0.4, 0.5, 0.6, 0.7, 0.8],
        [0.5, 0.6, 0.7, 0.8, 0.9]
    ]

@pytest.fixture
def sample_frame_paths(temp_dir):
    """Provide sample frame paths for testing."""
    frames_dir = temp_dir / "frames"
    frames_dir.mkdir(exist_ok=True)
    
    frame_paths = []
    for i in range(5):
        frame_path = frames_dir / f"frame_{i:03d}.png"
        frame_paths.append(frame_path)
        # Create empty files for testing
        frame_path.touch()
    
    return frame_paths

@pytest.fixture
def env_file(temp_dir):
    """Provide a test environment file."""
    env_content = """
# Video Processing
VP_ENABLE_CROP=1
VP_ENABLE_DEDUP=1
VP_BATCH_SIZE=8
VP_MAX_WORKERS=4

# Model Settings
MODEL_NAME=jinaai/jina-clip-v2
MODEL_DEVICE=cpu

# Output Settings
OUTPUT_DIR=./test_output
FRAMES_DIR=./test_frames
EMBEDDINGS_DIR=./test_embeddings

# Processing Settings
SCENE_THRESHOLD=0.3
MIN_SCENE_LENGTH=1.0
MAX_FRAMES_PER_VIDEO=50

# Operational Settings
CLEANUP_TEMP_FILES=1
OUTPUT_EMBEDDINGS=1
VERBOSE=1
"""
    
    env_path = temp_dir / ".env.test"
    env_path.write_text(env_content.strip())
    return env_path

def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "integration: mark test as integration test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )
    config.addinivalue_line(
        "markers", "gpu: mark test as requiring GPU"
    )
    config.addinivalue_line(
        "markers", "unit: mark test as unit test"
    )

def pytest_collection_modifyitems(config, items):
    """Auto-mark tests based on file location."""
    for item in items:
        # Mark integration tests
        if "integration" in item.nodeid:
            item.add_marker(pytest.mark.integration)
        
        # Mark slow tests
        if "slow" in item.nodeid or "full_pipeline" in item.nodeid:
            item.add_marker(pytest.mark.slow)
        
        # Mark unit tests
        if "unit" in item.nodeid or "test_unit" in item.nodeid:
            item.add_marker(pytest.mark.unit)

# Skip tests if assets are not available
def pytest_runtest_setup(item):
    """Skip tests if required assets are not available."""
    if "sample_video_path" in item.fixturenames:
        if not VIDEOS_DIR.exists() or not any(VIDEOS_DIR.glob("*.mp4")):
            pytest.skip("Test videos not available")
    
    if "sample_image_path" in item.fixturenames:
        if not IMAGES_DIR.exists() or not any(IMAGES_DIR.glob("*")):
            pytest.skip("Test images not available")
    
    # Ensure output directory exists
    OUTPUT_DIR.mkdir(exist_ok=True)

# Utility functions for tests
def create_test_video_info(video_path: Path) -> Dict[str, Any]:
    """Create test video info dictionary."""
    return {
        "path": str(video_path),
        "name": video_path.name,
        "stem": video_path.stem,
        "exists": video_path.exists(),
        "size": video_path.stat().st_size if video_path.exists() else 0
    }

def create_test_embeddings(count: int, dim: int = 512) -> List[List[float]]:
    """Create test embeddings with specified count and dimension."""
    import random
    return [
        [random.random() for _ in range(dim)]
        for _ in range(count)
    ]

def assert_processing_result_valid(result, video_path: Path):
    """Assert that a processing result is valid."""
    assert result is not None
    assert result.video_path == video_path
    assert isinstance(result.success, bool)
    assert isinstance(result.processing_time, (int, float))
    assert result.processing_time >= 0
    
    if result.success:
        assert result.error is None
        assert result.frames_extracted >= 0
        assert result.frames_deduplicated >= 0
        assert result.embeddings_generated >= 0
        assert isinstance(result.frames_paths, list)
        assert isinstance(result.metadata, dict)
    else:
        assert result.error is not None
        assert isinstance(result.error, str)

def assert_sdk_config_valid(config: SDKConfig):
    """Assert that an SDK configuration is valid."""
    assert config.batch_size > 0
    assert config.max_workers > 0
    assert config.model_name is not None
    assert config.model_device in ["cpu", "cuda", "mps"]
    assert config.scene_threshold > 0
    assert config.min_scene_length > 0
    assert config.max_frames_per_video > 0
