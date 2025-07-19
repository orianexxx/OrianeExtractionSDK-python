"""
Configuration management for the OrianeExtractionSDK

This module handles all configuration loading and validation,
with support for .env files and environment variables.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, field
from dotenv import load_dotenv

from .exceptions import ConfigurationError


@dataclass
class SDKConfig:
    """Configuration class for the OrianeExtractionSDK"""
    
    # Directories
    tmp_dir: Path = field(default_factory=lambda: Path("/tmp/oriane"))
    frames_dir: Path = field(default_factory=lambda: Path("/tmp/oriane/frames"))
    
    # Video processing settings
    crop_enabled: bool = True
    dedup_enabled: bool = True
    min_frames: int = 5
    max_workers: int = 4
    batch_size: int = 8
    sleep_between_batches: float = 0.5
    
    # Scene extraction settings
    scene_thresh: float = 0.3
    solid_min_dim: int = 50
    solid_std_thresh: float = 3.0
    tolerance: int = 30
    
    # GPU/CPU selection settings
    force_cpu_scene_detection: bool = False
    gpu_size_threshold_mb: float = 50.0  # Use GPU only for files larger than this
    enable_smart_gpu_selection: bool = True
    
    # Crop detection settings
    crop_probes: int = 5
    crop_clip_secs: int = 5
    crop_safe_margin: int = 4
    crop_hwaccel: Optional[str] = None
    crop_detect_args: str = "24:16:0"
    crop_encoder: str = "libx264"
    crop_preset: str = "medium"
    crop_tune: str = "film"
    crop_cq: int = 23
    
    # Processing output settings
    output_embeddings: bool = True
    output_metadata: bool = True
    cleanup_temp_files: bool = True
    
    # Model settings
    model_name: str = "jinaai/jina-clip-v2"
    model_device: str = "cuda"
    model_batch_size: int = 32
    
    # Operational settings
    local_mode: bool = False
    skip_upload: bool = False
    test_mode: bool = False
    
    @classmethod
    def from_env(cls, env_file: Optional[str] = None) -> "SDKConfig":
        """Create configuration from environment variables and .env file"""
        
        # Load .env file if specified or found
        if env_file:
            if not os.path.exists(env_file):
                raise ConfigurationError(f"Environment file not found: {env_file}")
            load_dotenv(env_file)
        else:
            # Try to load from common locations
            env_paths = [".env", "/app/.env", "/app/pipeline/.env"]
            for env_path in env_paths:
                if os.path.exists(env_path):
                    load_dotenv(env_path)
                    break
        
        # Create config from environment variables
        config = cls()
        
        # Update config with environment variables
        config._update_from_env()
        
        return config
    
    def _update_from_env(self) -> None:
        """Update configuration from environment variables"""
        
        # Helper function to get environment variable with type conversion
        def get_env(key: str, default: Any = None, type_func: callable = str) -> Any:
            value = os.getenv(key, default)
            if value is None:
                return default
            try:
                return type_func(value)
            except (ValueError, TypeError):
                return default
        
        # Directories
        self.tmp_dir = Path(get_env("ORIANE_TMP_DIR", str(self.tmp_dir)))
        self.frames_dir = Path(get_env("ORIANE_FRAMES_DIR", str(self.frames_dir)))
        
        # Video processing settings
        self.crop_enabled = get_env("ORIANE_ENABLE_CROP", self.crop_enabled, lambda x: bool(int(x)))
        self.dedup_enabled = get_env("ORIANE_ENABLE_DEDUP", self.dedup_enabled, lambda x: bool(int(x)))
        self.min_frames = get_env("ORIANE_MIN_FRAMES", self.min_frames, int)
        self.max_workers = get_env("ORIANE_MAX_WORKERS", self.max_workers, int)
        self.batch_size = get_env("ORIANE_BATCH_SIZE", self.batch_size, int)
        self.sleep_between_batches = get_env("ORIANE_SLEEP_BETWEEN_BATCHES", self.sleep_between_batches, float)
        
        # Scene extraction settings
        self.scene_thresh = get_env("ORIANE_SCENE_THRESH", self.scene_thresh, float)
        self.solid_min_dim = get_env("ORIANE_SOLID_MIN_DIM", self.solid_min_dim, int)
        self.solid_std_thresh = get_env("ORIANE_SOLID_STD_THRESH", self.solid_std_thresh, float)
        self.tolerance = get_env("ORIANE_TOLERANCE", self.tolerance, int)
        
        # GPU/CPU selection settings
        self.force_cpu_scene_detection = get_env("ORIANE_FORCE_CPU_SCENE_DETECTION", self.force_cpu_scene_detection, lambda x: bool(int(x)))
        self.gpu_size_threshold_mb = get_env("ORIANE_GPU_SIZE_THRESHOLD_MB", self.gpu_size_threshold_mb, float)
        self.enable_smart_gpu_selection = get_env("ORIANE_ENABLE_SMART_GPU_SELECTION", self.enable_smart_gpu_selection, lambda x: bool(int(x)))
        
        # Crop detection settings
        self.crop_probes = get_env("ORIANE_CROP_PROBES", self.crop_probes, int)
        self.crop_clip_secs = get_env("ORIANE_CROP_CLIP_SECS", self.crop_clip_secs, int)
        self.crop_safe_margin = get_env("ORIANE_CROP_SAFE_MARGIN", self.crop_safe_margin, int)
        self.crop_hwaccel = get_env("ORIANE_CROP_HWACCEL", self.crop_hwaccel)
        self.crop_detect_args = get_env("ORIANE_CROP_DETECT_ARGS", self.crop_detect_args)
        self.crop_encoder = get_env("ORIANE_CROP_ENCODER", self.crop_encoder)
        self.crop_preset = get_env("ORIANE_CROP_PRESET", self.crop_preset)
        self.crop_tune = get_env("ORIANE_CROP_TUNE", self.crop_tune)
        self.crop_cq = get_env("ORIANE_CROP_CQ", self.crop_cq, int)
        
        # Processing output settings
        self.output_embeddings = get_env("ORIANE_OUTPUT_EMBEDDINGS", self.output_embeddings, lambda x: bool(int(x)))
        self.output_metadata = get_env("ORIANE_OUTPUT_METADATA", self.output_metadata, lambda x: bool(int(x)))
        self.cleanup_temp_files = get_env("ORIANE_CLEANUP_TEMP_FILES", self.cleanup_temp_files, lambda x: bool(int(x)))
        
        # Model settings
        self.model_name = get_env("MODEL_NAME", self.model_name)
        self.model_device = get_env("MODEL_DEVICE", self.model_device)
        self.model_batch_size = get_env("MODEL_BATCH_SIZE", self.model_batch_size, int)
        
        # Operational settings
        self.test_mode = get_env("TEST_MODE", self.test_mode, lambda x: bool(int(x)))
    
    def validate(self) -> None:
        """Validate configuration settings"""
        
        # Validate required directories can be created
        try:
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
            self.frames_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            raise ConfigurationError(f"Cannot create required directories: {e}")
        
        # Validate numeric settings
        if self.min_frames < 1:
            raise ConfigurationError("min_frames must be at least 1")
        
        if self.max_workers < 1:
            raise ConfigurationError("max_workers must be at least 1")
        
        if self.batch_size < 1:
            raise ConfigurationError("batch_size must be at least 1")
        
        if self.sleep_between_batches < 0:
            raise ConfigurationError("sleep_between_batches must be non-negative")
        
        # All validations passed
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }
