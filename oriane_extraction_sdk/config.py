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

# Ordered list of candidate .env files to load by precedence
CANDIDATE_ENVS = (".env", ".env.gpu_optimized", ".env.sample", ".env.example")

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
    
    # Embedding settings
    embedding_dim: int = 512  # Will be overridden by EMBEDDING_DIM env var if present
    
    # Operational settings
    local_mode: bool = False
    skip_upload: bool = False
    test_mode: bool = False
    
    @classmethod
    def from_env(cls, env_file: Optional[str] = None, create_default: bool = True) -> "SDKConfig":
        """Create configuration from environment variables and .env file
        
        Args:
            env_file: Path to specific .env file to load
            create_default: If True, creates a default .env file if none exists
        """
        
        # Load .env file if specified or found
        env_file_loaded = False
        if env_file:
            if not os.path.exists(env_file):
                raise ConfigurationError(f"Environment file not found: {env_file}")
            load_dotenv(env_file)
            env_file_loaded = True
        else:
            # Locate project root (parent directory of current file's directory)
            project_root = Path(__file__).resolve().parents[1]
            # Iterate over candidate env files, loading the first one that exists
            for candidate in CANDIDATE_ENVS:
                candidate_path = project_root / candidate
                if candidate_path.exists():
                    load_dotenv(candidate_path)
                    env_file_loaded = True
                    break

            # After loading project-level env, load .env from current working directory (if present) to allow local overrides
            cwd_env_path = Path.cwd() / ".env"
            if cwd_env_path.exists():
                load_dotenv(cwd_env_path, override=True)
                # Do not mark env_file_loaded here; we use separate logic for auto-creation
        
        # Ensure a local .env file exists for user convenience if requested
        if create_default and not Path.cwd().joinpath(".env").exists():
            cls._create_default_env_file(Path.cwd() / ".env")
            load_dotenv(Path.cwd() / ".env", override=True)
        
        # Create config from environment variables
        config = cls()
        
        # Update config with environment variables
        config._update_from_env()
        
        return config
    
    @classmethod
    def _create_default_env_file(cls, env_path: Path | str = ".env") -> None:
        """Create a default .env file with all configuration options"""
        
        # Create a default config instance to get default values
        default_config = cls()
        
        env_content = '''# OrianeExtractionSDK Configuration
# This file was automatically generated with default values
# Modify these values according to your needs

# =============================================================================
# DIRECTORY SETTINGS
# =============================================================================
ORIANE_TMP_DIR={tmp_dir}
ORIANE_FRAMES_DIR={frames_dir}

# =============================================================================
# VIDEO PROCESSING SETTINGS
# =============================================================================
# Enable/disable border cropping (1=enabled, 0=disabled)
ORIANE_ENABLE_CROP={crop_enabled}

# Enable/disable frame deduplication (1=enabled, 0=disabled)
ORIANE_ENABLE_DEDUP={dedup_enabled}

# Minimum number of frames to extract per video
ORIANE_MIN_FRAMES={min_frames}

# Maximum number of worker threads for parallel processing
ORIANE_MAX_WORKERS={max_workers}

# Batch size for frame processing (affects GPU memory usage)
ORIANE_BATCH_SIZE={batch_size}

# Sleep time between batches (seconds) - helps with GPU memory recovery
ORIANE_SLEEP_BETWEEN_BATCHES={sleep_between_batches}

# =============================================================================
# SCENE EXTRACTION SETTINGS
# =============================================================================
# Scene change detection threshold (0.0-1.0, lower = more sensitive)
ORIANE_SCENE_THRESH={scene_thresh}

# Minimum dimension for solid color detection
ORIANE_SOLID_MIN_DIM={solid_min_dim}

# Standard deviation threshold for solid color detection
ORIANE_SOLID_STD_THRESH={solid_std_thresh}

# Color tolerance for border detection
ORIANE_TOLERANCE={tolerance}

# =============================================================================
# GPU/CPU SELECTION SETTINGS
# =============================================================================
# Force CPU for scene detection (0=auto, 1=force CPU)
ORIANE_FORCE_CPU_SCENE_DETECTION={force_cpu_scene_detection}

# Enable smart GPU selection based on file size (0=disabled, 1=enabled)
ORIANE_ENABLE_SMART_GPU_SELECTION={enable_smart_gpu_selection}

# GPU size threshold in MB (only use GPU for files larger than this)
ORIANE_GPU_SIZE_THRESHOLD_MB={gpu_size_threshold_mb}

# =============================================================================
# CROP DETECTION SETTINGS
# =============================================================================
# Number of probe points for crop detection
ORIANE_CROP_PROBES={crop_probes}

# Number of seconds to analyze for crop detection
ORIANE_CROP_CLIP_SECS={crop_clip_secs}

# Safe margin around detected crop area (pixels)
ORIANE_CROP_SAFE_MARGIN={crop_safe_margin}

# Hardware acceleration for crop detection (e.g., 'cuda', 'opencl', or leave empty)
ORIANE_CROP_HWACCEL={crop_hwaccel}

# Crop detection parameters (limit:round:skip)
ORIANE_CROP_DETECT_ARGS={crop_detect_args}

# FFmpeg encoder for cropping
ORIANE_CROP_ENCODER={crop_encoder}

# FFmpeg preset for cropping
ORIANE_CROP_PRESET={crop_preset}

# FFmpeg tune for cropping
ORIANE_CROP_TUNE={crop_tune}

# FFmpeg CRF value for cropping (lower = higher quality)
ORIANE_CROP_CQ={crop_cq}

# =============================================================================
# MODEL SETTINGS
# =============================================================================
# Model name for embeddings
MODEL_NAME={model_name}

# Device for model inference (cuda, cpu, mps)
MODEL_DEVICE={model_device}

# Model batch size for inference
MODEL_BATCH_SIZE={model_batch_size}

# =============================================================================
# PROCESSING OUTPUT SETTINGS
# =============================================================================
# Enable embedding output (0=disabled, 1=enabled)
ORIANE_OUTPUT_EMBEDDINGS={output_embeddings}

# Enable metadata output (0=disabled, 1=enabled)
ORIANE_OUTPUT_METADATA={output_metadata}

# Cleanup temporary files after processing (0=disabled, 1=enabled)
ORIANE_CLEANUP_TEMP_FILES={cleanup_temp_files}

# =============================================================================
# OPERATIONAL SETTINGS
# =============================================================================
# Enable test mode (uses mock processors for testing)
TEST_MODE={test_mode}
'''.format(
            tmp_dir=default_config.tmp_dir,
            frames_dir=default_config.frames_dir,
            crop_enabled=int(default_config.crop_enabled),
            dedup_enabled=int(default_config.dedup_enabled),
            min_frames=default_config.min_frames,
            max_workers=default_config.max_workers,
            batch_size=default_config.batch_size,
            sleep_between_batches=default_config.sleep_between_batches,
            scene_thresh=default_config.scene_thresh,
            solid_min_dim=default_config.solid_min_dim,
            solid_std_thresh=default_config.solid_std_thresh,
            tolerance=default_config.tolerance,
            force_cpu_scene_detection=int(default_config.force_cpu_scene_detection),
            enable_smart_gpu_selection=int(default_config.enable_smart_gpu_selection),
            gpu_size_threshold_mb=default_config.gpu_size_threshold_mb,
            crop_probes=default_config.crop_probes,
            crop_clip_secs=default_config.crop_clip_secs,
            crop_safe_margin=default_config.crop_safe_margin,
            crop_hwaccel=default_config.crop_hwaccel or "",
            crop_detect_args=default_config.crop_detect_args,
            crop_encoder=default_config.crop_encoder,
            crop_preset=default_config.crop_preset,
            crop_tune=default_config.crop_tune,
            crop_cq=default_config.crop_cq,
            model_name=default_config.model_name,
            model_device=default_config.model_device,
            model_batch_size=default_config.model_batch_size,
            output_embeddings=int(default_config.output_embeddings),
            output_metadata=int(default_config.output_metadata),
            cleanup_temp_files=int(default_config.cleanup_temp_files),
            test_mode=int(default_config.test_mode)
        )
        
        try:
            with open(env_path, 'w') as f:
                f.write(env_content)
            print(f"✅ Created default configuration file: {env_path}")
            print(f"📝 You can modify this file to customize SDK behavior")
        except Exception as e:
            print(f"⚠️  Warning: Could not create default .env file: {e}")
    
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

        # Embedding dimension setting
        self.embedding_dim = get_env("EMBEDDING_DIM", self.embedding_dim, int)
    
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
