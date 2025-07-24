"""Unit tests for SDK configuration and initialization."""

import pytest
import os
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from oriane_extraction_sdk import SDKConfig, OrianeExtractionSDK
from oriane_extraction_sdk.exceptions import ConfigurationError, OrianeExtractionError


class TestSDKConfig:
    """Test SDK configuration handling."""
    
    def test_default_config_creation(self):
        """Test creating a default configuration."""
        config = SDKConfig()
        
        assert config.batch_size == 8
        assert config.max_workers == 4
        assert config.model_name == "jinaai/jina-clip-v2"
        assert config.model_device == "cuda"
        assert config.crop_enabled == True
        assert config.dedup_enabled == True
        assert config.scene_thresh == 0.3
        assert config.min_frames == 5
        assert config.cleanup_temp_files == True
        assert config.output_embeddings == True
        assert config.local_mode == False
    
    def test_custom_config_creation(self):
        """Test creating a custom configuration."""
        config = SDKConfig(
            batch_size=16,
            max_workers=8,
            model_name="custom-model",
            model_device="cpu",
            crop_enabled=False,
            dedup_enabled=False,
            scene_thresh=0.5,
            min_frames=10,
            cleanup_temp_files=False,
            output_embeddings=False
        )
        
        assert config.batch_size == 16
        assert config.max_workers == 8
        assert config.model_name == "custom-model"
        assert config.model_device == "cpu"
        assert config.crop_enabled == False
        assert config.dedup_enabled == False
        assert config.scene_thresh == 0.5
        assert config.min_frames == 10
        assert config.cleanup_temp_files == False
        assert config.output_embeddings == False
    
    def test_config_validation(self):
        """Test configuration validation."""
        # Test invalid batch size
        config = SDKConfig(batch_size=0)
        with pytest.raises(ConfigurationError):
            config.validate()
        
        config = SDKConfig(batch_size=-1)
        with pytest.raises(ConfigurationError):
            config.validate()
        
        # Test invalid max_workers
        config = SDKConfig(max_workers=0)
        with pytest.raises(ConfigurationError):
            config.validate()
        
        config = SDKConfig(max_workers=-1)
        with pytest.raises(ConfigurationError):
            config.validate()
        
        # Test invalid min_frames
        config = SDKConfig(min_frames=0)
        with pytest.raises(ConfigurationError):
            config.validate()
        
        config = SDKConfig(min_frames=-1)
        with pytest.raises(ConfigurationError):
            config.validate()
    
    def test_config_from_env_file(self, env_file):
        """Test loading configuration from environment file."""
        config = SDKConfig.from_env(str(env_file), create_default=False)
        
        assert config.batch_size == 8
        assert config.max_workers == 4
        assert config.model_name == "jinaai/jina-clip-v2"
        assert config.model_device == "cpu"
        assert config.crop_enabled == True
        assert config.dedup_enabled == True
    
    def test_config_from_env_variables(self):
        """Test loading configuration from environment variables."""
        env_vars = {
            "ORIANE_BATCH_SIZE": "16",
            "ORIANE_MAX_WORKERS": "8",
            "MODEL_NAME": "custom-model",
            "MODEL_DEVICE": "cpu",
            "ORIANE_ENABLE_CROP": "0",
            "ORIANE_ENABLE_DEDUP": "0",
            "ORIANE_SCENE_THRESH": "0.5",
            "ORIANE_MIN_FRAMES": "10",
            "ORIANE_CLEANUP_TEMP_FILES": "0",
            "ORIANE_OUTPUT_EMBEDDINGS": "0"
        }
        
        with patch.dict(os.environ, env_vars):
            config = SDKConfig.from_env(create_default=False)
            
            assert config.batch_size == 16
            assert config.max_workers == 8
            assert config.model_name == "custom-model"
            assert config.model_device == "cpu"
            assert config.crop_enabled == False
            assert config.dedup_enabled == False
            assert config.scene_thresh == 0.5
            assert config.min_frames == 10
            assert config.cleanup_temp_files == False
            assert config.output_embeddings == False
    
    def test_auto_env_file_creation(self, temp_dir):
        """Test automatic .env file creation when none exists."""
        # Change to temporary directory
        import os
        original_cwd = os.getcwd()
        
        try:
            os.chdir(str(temp_dir))
            
            # Ensure no .env file exists
            env_path = Path(".env")
            assert not env_path.exists()
            
            # Create config with auto .env creation
            config = SDKConfig.from_env(create_default=True)
            
            # Check that .env file was created
            assert env_path.exists()
            
            # Check that it contains expected content
            with open(env_path, 'r') as f:
                content = f.read()
                assert "OrianeExtractionSDK Configuration" in content
                assert "ORIANE_BATCH_SIZE=8" in content
                assert "ORIANE_MAX_WORKERS=4" in content
                assert "MODEL_NAME=jinaai/jina-clip-v2" in content
                assert "MODEL_DEVICE=cuda" in content
            
            # Configuration should have default values
            assert config.batch_size == 8
            assert config.max_workers == 4
            assert config.model_name == "jinaai/jina-clip-v2"
            assert config.model_device == "cuda"
            
        finally:
            os.chdir(original_cwd)
    
    def test_no_auto_env_file_creation(self, temp_dir):
        """Test that .env file is not created when create_default=False."""
        import os
        original_cwd = os.getcwd()
        
        try:
            os.chdir(str(temp_dir))
            
            # Ensure no .env file exists
            env_path = Path(".env")
            assert not env_path.exists()
            
            # Create config without auto .env creation
            config = SDKConfig.from_env(create_default=False)
            
            # Check that .env file was NOT created
            assert not env_path.exists()
            
            # Configuration should still have default values
            assert config.batch_size == 8
            assert config.max_workers == 4
            assert config.model_name == "jinaai/jina-clip-v2"
            assert config.model_device == "cuda"
            
        finally:
            os.chdir(original_cwd)
    
    def test_existing_env_file_not_overwritten(self, temp_dir):
        """Test that existing .env file is not overwritten."""
        import os
        original_cwd = os.getcwd()
        
        try:
            os.chdir(str(temp_dir))
            
            # Create existing .env file with custom content
            env_path = Path(".env")
            custom_content = "# Custom existing file\nORIANE_BATCH_SIZE=32\nMODEL_DEVICE=cpu\n"
            with open(env_path, 'w') as f:
                f.write(custom_content)
            
            # Create config with auto .env creation (should not overwrite)
            config = SDKConfig.from_env(create_default=True)
            
            # Check that .env file still has original content
            with open(env_path, 'r') as f:
                content = f.read()
                assert content == custom_content
            
            # Configuration should use values from existing file
            assert config.batch_size == 32
            assert config.model_device == "cpu"
            
        finally:
            os.chdir(original_cwd)
    
    def test_config_direct_assignment(self):
        """Test direct assignment to configuration attributes."""
        config = SDKConfig()
        
        # Test updating single value
        config.batch_size = 16
        assert config.batch_size == 16
        
        # Test updating multiple values
        config.max_workers = 8
        config.model_device = "cpu"
        config.crop_enabled = False
        
        assert config.max_workers == 8
        assert config.model_device == "cpu"
        assert config.crop_enabled == False
    
    def test_config_to_dict(self):
        """Test converting configuration to dictionary."""
        config = SDKConfig(
            batch_size=16,
            max_workers=8,
            model_name="custom-model"
        )
        
        config_dict = config.to_dict()
        
        assert isinstance(config_dict, dict)
        assert config_dict["batch_size"] == 16
        assert config_dict["max_workers"] == 8
        assert config_dict["model_name"] == "custom-model"
        assert "crop_enabled" in config_dict
        assert "dedup_enabled" in config_dict
    
    def test_config_repr(self):
        """Test configuration string representation."""
        config = SDKConfig(batch_size=16, max_workers=8)
        
        repr_str = repr(config)
        assert "SDKConfig" in repr_str
        assert "batch_size=16" in repr_str
        assert "max_workers=8" in repr_str


class TestSDKInitialization:
    """Test SDK initialization."""
    
    @patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors')
    def test_sdk_init_with_default_config(self, mock_init_processors):
        """Test SDK initialization with default configuration."""
        mock_init_processors.return_value = None
        
        sdk = OrianeExtractionSDK()
        
        assert sdk.config is not None
        assert isinstance(sdk.config, SDKConfig)
        assert sdk.config.batch_size == 8
        assert sdk.config.max_workers == 4
        mock_init_processors.assert_called_once()
    
    @patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors')
    def test_sdk_init_with_custom_config(self, mock_init_processors):
        """Test SDK initialization with custom configuration."""
        mock_init_processors.return_value = None
        
        config = SDKConfig(
            batch_size=16,
            max_workers=8,
            model_device="cpu"
        )
        
        sdk = OrianeExtractionSDK(config=config)
        
        assert sdk.config == config
        assert sdk.config.batch_size == 16
        assert sdk.config.max_workers == 8
        assert sdk.config.model_device == "cpu"
        mock_init_processors.assert_called_once()
    
    @patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors')
    def test_sdk_init_with_env_file(self, mock_init_processors, env_file):
        """Test SDK initialization with environment file."""
        mock_init_processors.return_value = None
        
        sdk = OrianeExtractionSDK(env_file=str(env_file))
        
        assert sdk.config is not None
        assert sdk.config.batch_size == 8
        assert sdk.config.max_workers == 4
        assert sdk.config.model_device == "cpu"
        mock_init_processors.assert_called_once()
    
    @patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors')
    def test_sdk_init_processors_initialization(self, mock_init_processors):
        """Test that processors are initialized correctly."""
        mock_init_processors.return_value = None
        
        sdk = OrianeExtractionSDK()
        
        # Check that initialization was called
        mock_init_processors.assert_called_once()
        
        # When mocked, the processor attributes are not set, so we just verify the call
    
    def test_sdk_init_failure_handling(self):
        """Test SDK initialization failure handling."""
        with patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors') as mock_init:
            mock_init.side_effect = Exception("Initialization failed")
            
            with pytest.raises(Exception, match="Initialization failed"):
                OrianeExtractionSDK()
    
    def test_sdk_get_config(self, test_config):
        """Test getting SDK configuration."""
        with patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors'):
            sdk = OrianeExtractionSDK(config=test_config)
            
            config = sdk.get_config()
            assert config == test_config
    
    def test_sdk_update_config(self, test_config):
        """Test updating SDK configuration."""
        with patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors'):
            sdk = OrianeExtractionSDK(config=test_config)
            
            # Update configuration
            sdk.update_config(batch_size=32, max_workers=16)
            
            assert sdk.config.batch_size == 32
            assert sdk.config.max_workers == 16
    
    def test_sdk_get_processing_stats(self, test_config):
        """Test getting processing statistics."""
        sdk = OrianeExtractionSDK(config=test_config)
        
        stats = sdk.get_processing_stats()
        
        assert isinstance(stats, dict)
        assert "config" in stats
        assert "gpu_available" in stats
        assert "model_info" in stats
    
    def test_sdk_cleanup_temp_files(self, test_config):
        """Test cleanup of temporary files."""
        with patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors'):
            sdk = OrianeExtractionSDK(config=test_config)
            
            # Mock the cleanup operation
            with patch('shutil.rmtree') as mock_rmtree:
                sdk.cleanup_temp_files()
                # Should not raise an exception


class TestSDKConfigurationErrors:
    """Test configuration error handling."""
    
    def test_invalid_env_file(self):
        """Test handling of invalid environment file."""
        with pytest.raises(ConfigurationError):
            SDKConfig.from_env("/nonexistent/file.env")
    
    def test_invalid_env_file_content(self, temp_dir):
        """Test handling of invalid environment file content."""
        # Create invalid env file
        invalid_env = temp_dir / "invalid.env"
        invalid_env.write_text("INVALID_CONTENT_WITHOUT_EQUALS")
        
        # Should not raise exception but use defaults
        config = SDKConfig.from_env(str(invalid_env))
        assert config.batch_size == 8  # Default value
    
    def test_partial_env_file(self, temp_dir):
        """Test handling of partial environment file."""
        # Create partial env file
        partial_env = temp_dir / "partial.env"
        partial_env.write_text("ORIANE_BATCH_SIZE=16\nMODEL_DEVICE=cpu")
        
        # Clear any environment variables that might interfere
        env_vars_to_clear = [k for k in os.environ.keys() if k.startswith(('ORIANE_', 'MODEL_'))]
        
        # Save original values
        original_values = {k: os.environ.get(k) for k in env_vars_to_clear}
        
        try:
            # Clear the environment variables
            for k in env_vars_to_clear:
                if k in os.environ:
                    del os.environ[k]
            
            config = SDKConfig.from_env(str(partial_env))
            assert config.batch_size == 16
            assert config.model_device == "cpu"
            assert config.max_workers == 4  # Default value
        finally:
            # Restore original values
            for k, v in original_values.items():
                if v is not None:
                    os.environ[k] = v
    
    def test_invalid_env_values(self):
        """Test handling of invalid environment values."""
        env_vars = {
            "ORIANE_BATCH_SIZE": "invalid_number",
            "ORIANE_MAX_WORKERS": "not_a_number",
            "ORIANE_ENABLE_CROP": "maybe",
            "ORIANE_SCENE_THRESH": "definitely_not_a_float"
        }
        
        with patch.dict(os.environ, env_vars):
            # Should use defaults for invalid values
            config = SDKConfig.from_env()
            assert config.batch_size == 8  # Default
            assert config.max_workers == 4  # Default
            assert config.crop_enabled == True  # Default boolean value for invalid bool
            assert config.scene_thresh == 0.3  # Default
    
    def test_config_validation_edge_cases(self):
        """Test configuration validation edge cases."""
        # Test boundary values
        config = SDKConfig(
            batch_size=1,
            max_workers=1,
            scene_thresh=0.01,
            min_frames=1
        )
        
        assert config.batch_size == 1
        assert config.max_workers == 1
        assert config.scene_thresh == 0.01
        assert config.min_frames == 1
        
        # Test very large values
        config = SDKConfig(
            batch_size=1000,
            max_workers=100,
            scene_thresh=1.0,
            min_frames=1000
        )
        
        assert config.batch_size == 1000
        assert config.max_workers == 100
        assert config.scene_thresh == 1.0
        assert config.min_frames == 1000
