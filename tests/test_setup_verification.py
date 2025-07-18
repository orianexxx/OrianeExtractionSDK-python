"""
Setup verification tests for OrianeExtractionSDK

This test ensures that:
- Test assets are available
- Output directories can be created
- SDK can be initialized
- Basic functionality works
"""

import pytest
from pathlib import Path
import sys

# Add the parent directory to the Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig


class TestSetupVerification:
    """Verify test setup and environment."""
    
    def test_assets_directory_exists(self):
        """Verify test assets directory exists."""
        assets_dir = Path("tests/assets")
        assert assets_dir.exists(), f"Assets directory not found: {assets_dir}"
        
        # Check for images
        images_dir = assets_dir / "images"
        if images_dir.exists():
            image_files = list(images_dir.glob("*"))
            print(f"✅ Found {len(image_files)} image files in {images_dir}")
            for img in image_files[:5]:  # Show first 5
                print(f"   - {img.name}")
        
        # Check for videos
        videos_dir = assets_dir / "videos"
        if videos_dir.exists():
            video_files = list(videos_dir.glob("*.mp4"))
            print(f"✅ Found {len(video_files)} video files in {videos_dir}")
            for vid in video_files[:5]:  # Show first 5
                print(f"   - {vid.name} ({vid.stat().st_size / (1024*1024):.1f} MB)")
            
            assert len(video_files) > 0, "No video files found for testing"
        else:
            pytest.skip("Videos directory not found")
    
    def test_output_directory_creation(self):
        """Verify output directory can be created."""
        output_dir = Path("tests/.output")
        output_dir.mkdir(exist_ok=True)
        
        assert output_dir.exists(), "Could not create output directory"
        assert output_dir.is_dir(), "Output path is not a directory"
        
        # Test write permissions
        test_file = output_dir / "test_write.txt"
        test_file.write_text("test")
        assert test_file.exists(), "Cannot write to output directory"
        test_file.unlink()  # Clean up
        
        print(f"✅ Output directory ready: {output_dir.absolute()}")
    
    def test_sdk_initialization(self):
        """Verify SDK can be initialized."""
        output_dir = Path("tests/.output")
        output_dir.mkdir(exist_ok=True)
        
        config = SDKConfig(
            batch_size=2,
            max_workers=1,
            crop_enabled=True,
            dedup_enabled=True,
            output_embeddings=True,
            frames_dir=output_dir / "frames",
            tmp_dir=output_dir / "tmp",
            test_mode=True
        )
        
        # Should not raise any exceptions
        sdk = OrianeExtractionSDK(config=config)
        
        # Verify basic properties
        assert sdk.config is not None
        assert sdk.config.batch_size == 2
        assert sdk.config.max_workers == 1
        assert sdk.config.test_mode == True
        
        print(f"✅ SDK initialized successfully")
        print(f"   Config: {sdk.config}")
    
    def test_video_file_access(self):
        """Test access to video files."""
        videos_dir = Path("tests/assets/videos")
        
        if not videos_dir.exists():
            pytest.skip("Videos directory not found")
        
        video_files = list(videos_dir.glob("*.mp4"))
        if not video_files:
            pytest.skip("No video files found")
        
        # Test first video file
        test_video = video_files[0]
        
        # Check file exists and is readable
        assert test_video.exists(), f"Video file not found: {test_video}"
        assert test_video.is_file(), f"Video path is not a file: {test_video}"
        assert test_video.stat().st_size > 0, f"Video file is empty: {test_video}"
        
        # Try to read first few bytes
        try:
            with open(test_video, 'rb') as f:
                header = f.read(100)
                assert len(header) > 0, "Cannot read video file"
        except Exception as e:
            pytest.fail(f"Cannot read video file: {e}")
        
        print(f"✅ Video file access verified: {test_video.name}")
        print(f"   Size: {test_video.stat().st_size / (1024*1024):.1f} MB")
    
    def test_python_environment(self):
        """Test Python environment and dependencies."""
        # Test Python version
        assert sys.version_info >= (3, 8), f"Python 3.8+ required, got {sys.version}"
        
        # Test critical imports
        try:
            import numpy
            print(f"✅ numpy: {numpy.__version__}")
        except ImportError:
            pytest.skip("numpy not available")
        
        try:
            import PIL
            print(f"✅ PIL: {PIL.__version__}")
        except ImportError:
            pytest.skip("PIL not available")
        
        # Test optional dependencies
        optional_deps = []
        
        try:
            import psutil
            optional_deps.append(f"psutil: {psutil.__version__}")
        except ImportError:
            pass
        
        try:
            import torch
            optional_deps.append(f"torch: {torch.__version__}")
        except ImportError:
            pass
        
        if optional_deps:
            print("✅ Optional dependencies available:")
            for dep in optional_deps:
                print(f"   - {dep}")
        
        print(f"✅ Python environment ready: {sys.version}")
    
    def test_directory_structure(self):
        """Test expected directory structure."""
        base_dir = Path(".")
        
        # Check main package directory
        pkg_dir = base_dir / "oriane_extraction_sdk"
        assert pkg_dir.exists(), "Main package directory not found"
        assert (pkg_dir / "__init__.py").exists(), "Package __init__.py not found"
        
        # Check test directory
        test_dir = base_dir / "tests"
        assert test_dir.exists(), "Tests directory not found"
        assert (test_dir / "conftest.py").exists(), "Test conftest.py not found"
        
        # Check for key files
        key_files = [
            "setup.py",
            "requirements.txt",
            "README.md",
            "oriane_extraction_sdk/config.py",
            "oriane_extraction_sdk/core.py",
            "oriane_extraction_sdk/exceptions.py"
        ]
        
        for file_path in key_files:
            full_path = base_dir / file_path
            assert full_path.exists(), f"Key file missing: {file_path}"
        
        print("✅ Directory structure verified")
        print(f"   Package: {pkg_dir.absolute()}")
        print(f"   Tests: {test_dir.absolute()}")


if __name__ == "__main__":
    # Run just this test file
    pytest.main([__file__, "-v"])
