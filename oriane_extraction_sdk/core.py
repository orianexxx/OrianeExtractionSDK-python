"""
Core SDK implementation for the OrianeExtractionSDK

This module contains the main SDK class that orchestrates all video processing operations.
Focused purely on local processing without external dependencies.
"""

import hashlib
import math
import re
import time
import uuid
import json
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import SDKConfig
from .exceptions import VideoProcessingError, EmbeddingError
from .processors import (
    BorderCropProcessor,
    SceneFrameProcessor,
    DeduplicationProcessor,
    EmbeddingProcessor
)
from .processors.embedding_mock import MockEmbeddingProcessor
from .utils import setup_logging, profile_operation

# Frame filename pattern
_FRAME_RE = re.compile(r"^(?P<idx>\d+)_(?P<sec>\d+\.\d+)\.png$")


class ProcessingResult:
    """Result of video processing operation"""
    
    def __init__(self, video_path: Path, success: bool = True, error: Optional[str] = None):
        self.video_path = video_path
        self.success = success
        self.error = error
        self.frames_extracted = 0
        self.frames_deduplicated = 0
        self.embeddings_generated = 0
        self.processing_time = 0.0
        self.metadata = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary"""
        return {
            "video_path": str(self.video_path),
            "success": self.success,
            "error": self.error,
            "frames_extracted": self.frames_extracted,
            "frames_deduplicated": self.frames_deduplicated,
            "embeddings_generated": self.embeddings_generated,
            "processing_time": self.processing_time,
            "frames_paths": [str(p) for p in getattr(self, 'frames_paths', [])],
            "metadata": self.metadata
        }
    
    def save_embeddings(self, output_path: Path) -> None:
        """Save embeddings to JSON file"""
        frame_paths = getattr(self, 'frames_paths', [])
        embeddings = getattr(self, 'embeddings', None)
        
        # Handle case where embeddings is None
        if embeddings is None:
            embeddings = [None] * len(frame_paths)
        
        output_data = {
            "video_path": str(self.video_path),
            "frames": [
                {
                    "path": str(frame_path),
                    "embedding": embedding
                }
                for frame_path, embedding in zip(frame_paths, embeddings)
            ],
            "metadata": self.metadata
        }
        
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
    
    def __repr__(self) -> str:
        """String representation of ProcessingResult"""
        return (
            f"ProcessingResult(video_path={self.video_path}, "
            f"success={self.success}, "
            f"frames_extracted={self.frames_extracted}, "
            f"processing_time={self.processing_time})"
        )


class OrianeExtractionSDK:
    """
    Main SDK class for GPU-accelerated video processing
    
    This class provides a comprehensive interface for local video processing operations including:
    - Border cropping
    - Scene frame extraction
    - Frame deduplication
    - Embedding inference
    
    All operations work with local files and return local results.
    """
    
    def __init__(self, config: Optional[SDKConfig] = None, env_file: Optional[str] = None):
        """
        Initialize the SDK
        
        Args:
            config: SDK configuration instance. If None, loads from environment
            env_file: Path to .env file for configuration
        """
        # Load configuration
        if config is None:
            config = SDKConfig.from_env(env_file)
        
        self.config = config
        self.config.validate()
        
        # Setup logging
        self.logger = setup_logging()
        
        # Initialize processors
        self._init_processors()
        
        self.logger.info(f"OrianeExtractionSDK initialized with config: {self.config.to_dict()}")
    
    def _init_processors(self) -> None:
        """Initialize processing components"""
        self.border_crop_processor = BorderCropProcessor(self.config)
        self.scene_frame_processor = SceneFrameProcessor(self.config)
        self.deduplication_processor = DeduplicationProcessor(self.config)
        
        # Use mock processor in test mode
        if self.config.test_mode:
            self.embedding_processor = MockEmbeddingProcessor(self.config)
        else:
            self.embedding_processor = EmbeddingProcessor(self.config)
    
    @profile_operation
    def process_video(
        self,
        video_path: Union[str, Path],
        output_dir: Optional[Path] = None,
        code: Optional[str] = None
    ) -> ProcessingResult:
        """
        Process a single video through the complete pipeline
        
        Args:
            video_path: Path to the video file
            output_dir: Output directory for frames (defaults to config.frames_dir)
            code: Video code/identifier (defaults to video stem)
            
        Returns:
            ProcessingResult with frames, embeddings, and metadata
        """
        video_path = Path(video_path)
        result = ProcessingResult(video_path)
        
        # Check if video file exists
        if not video_path.exists():
            result.success = False
            result.error = f"Video file not found: {video_path}"
            return result
        
        code = code or video_path.stem
        t0 = time.perf_counter()
        
        try:
            self.logger.info(f"[SDK] ▶ Processing video: {video_path.name}")
            
            # Track progress through pipeline stages
            total_steps = 4
            current_step = 0
            
            def log_step(step_name: str, step_num: int, status: str = "🔄", details: str = ""):
                progress_pct = (step_num / total_steps) * 100
                details_str = f" | {details}" if details else ""
                step_emojis = ["1️⃣", "2️⃣", "3️⃣", "4️⃣"]
                step_emoji = step_emojis[step_num - 1] if step_num <= len(step_emojis) else "🔢"
                self.logger.info(f"{step_emoji} {status} {step_name} ({progress_pct:.0f}%){details_str}")
            
            # Phase 1: Border cropping (optional)
            current_step += 1
            if self.config.crop_enabled:
                log_step("border cropping", current_step, "🔄")
                work_video = self.border_crop_processor.crop_video(video_path)
                log_step("border cropping", current_step, "✅")
            else:
                log_step("border cropping", current_step, "⏭️", "disabled")
                work_video = video_path
            
            # Phase 2: Scene frame extraction
            current_step += 1
            log_step("scene extraction", current_step, "🔄")
            frame_dir = output_dir or (self.config.frames_dir / code)
            frames = self.scene_frame_processor.extract_frames(work_video, frame_dir)
            
            if not frames:
                result.success = False
                result.error = "No frames extracted from video"
                return result
            
            result.frames_extracted = len(frames)
            log_step("scene extraction", current_step, "✅", f"{len(frames)} frames")
            
            # Phase 3: Frame deduplication (optional)
            current_step += 1
            if self.config.dedup_enabled:
                log_step("frame deduplication", current_step, "🔄", f"{len(frames)} frames")
                frames = self.deduplication_processor.remove_duplicates(frames)
                result.frames_deduplicated = len(frames)
                log_step("frame deduplication", current_step, "✅", f"{len(frames)} frames kept")
            else:
                log_step("frame deduplication", current_step, "⏭️", "disabled")
                result.frames_deduplicated = len(frames)
            
            if not frames:
                result.success = False
                result.error = "No frames remaining after deduplication"
                return result
            
            result.frames_paths = frames
            
            # Phase 4: Embedding inference (optional)
            current_step += 1
            if self.config.output_embeddings:
                log_step("embedding inference", current_step, "🔄", f"{len(frames)} frames")
                vectors = self._encode_frames_in_batches(frames)
                result.embeddings_generated = len(vectors)
                result.embeddings = vectors
                log_step("embedding inference", current_step, "✅", f"{len(vectors)} vectors")
            else:
                log_step("embedding inference", current_step, "⏭️", "disabled")
            
            result.processing_time = time.perf_counter() - t0
            result.metadata = {
                "code": code,
                "cropped": self.config.crop_enabled and (work_video != video_path),
                "deduplicated": self.config.dedup_enabled,
                "embeddings_generated": self.config.output_embeddings
            }
            
            self.logger.info(f"[SDK] ✅ {video_path.name} processed in {result.processing_time:.1f}s")
            
        except Exception as e:
            result.success = False
            result.error = str(e)
            result.processing_time = time.perf_counter() - t0
            self.logger.error(f"[SDK] ❌ Error processing {video_path.name}: {e}")
        
        return result
    
    def process_videos(
        self,
        video_paths: List[Union[str, Path]],
        output_dir: Optional[Path] = None,
        max_workers: Optional[int] = None
    ) -> List[ProcessingResult]:
        """
        Process multiple videos concurrently
        
        Args:
            video_paths: List of video file paths
            output_dir: Output directory for frames
            max_workers: Maximum number of concurrent workers
            
        Returns:
            List of ProcessingResult objects
        """
        if not video_paths:
            return []
        
        max_workers = max_workers or self.config.max_workers
        results = [None] * len(video_paths)
        
        self.logger.info(f"[SDK] Processing {len(video_paths)} videos with {max_workers} workers")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(self.process_video, Path(video_path), output_dir): idx
                for idx, video_path in enumerate(video_paths)
            }
            
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    # Create error result
                    results[idx] = ProcessingResult(
                        Path(video_paths[idx]),
                        success=False,
                        error=str(e)
                    )
        
        successful = sum(1 for r in results if r.success)
        self.logger.info(f"[SDK] Batch processing complete: {successful}/{len(results)} successful")
        
        return results
    
    
    def _encode_frames_in_batches(self, frames: List[Path]) -> List[List[float]]:
        """
        Process frames in sequential batches to avoid GPU/memory exhaustion
        
        Args:
            frames: List of frame paths to encode
            
        Returns:
            List of embedding vectors in same order as input frames
        """
        if not frames:
            return []
        
        batch_size = self.config.batch_size
        sleep_between_batches = self.config.sleep_between_batches
        total_frames = len(frames)
        num_batches = math.ceil(total_frames / batch_size)
        
        self.logger.info(
            f"[embed] Processing {total_frames} frames in {num_batches} sequential batches "
            f"(batch_size={batch_size}, sleep={sleep_between_batches}s)"
        )
        
        all_vectors = []
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, total_frames)
            batch_frames = frames[start_idx:end_idx]
            
            batch_progress = ((batch_idx + 1) / num_batches) * 100
            self.logger.info(
                f"[embed] Processing batch {batch_idx + 1}/{num_batches} "
                f"({len(batch_frames)} frames, {batch_progress:.1f}%)"
            )
            
            # Process this batch
            try:
                batch_vectors = self.embedding_processor.encode_frames(batch_frames)
                all_vectors.extend(batch_vectors)
            except Exception as e:
                raise EmbeddingError(f"Failed to encode batch {batch_idx + 1}: {e}")
            
            # Sleep between batches to allow GPU/memory recovery
            if batch_idx < num_batches - 1:  # Don't sleep after last batch
                self.logger.debug(f"[embed] Sleeping {sleep_between_batches}s before next batch...")
                time.sleep(sleep_between_batches)
        
        self.logger.info(f"[embed] Completed sequential processing of {len(all_vectors)} vectors")
        return all_vectors
    
    
    def get_frame_embeddings(
        self,
        frame_paths: List[Path],
        batch_size: Optional[int] = None
    ) -> List[List[float]]:
        """
        Generate embeddings for a list of frame images
        
        Args:
            frame_paths: List of paths to frame images
            batch_size: Batch size for processing (defaults to config.batch_size)
            
        Returns:
            List of embedding vectors
        """
        if not frame_paths:
            return []
        
        batch_size = batch_size or self.config.batch_size
        
        # Process in batches if needed
        if len(frame_paths) <= batch_size:
            return self.embedding_processor.encode_frames(frame_paths)
        else:
            return self._encode_frames_in_batches(frame_paths)
    
    def extract_frames_only(
        self,
        video_path: Union[str, Path],
        output_dir: Optional[Path] = None,
        min_frames: Optional[int] = None
    ) -> List[Path]:
        """
        Extract frames from a video without processing embeddings
        
        Args:
            video_path: Path to the video file
            output_dir: Output directory for frames
            min_frames: Minimum number of frames to extract
            
        Returns:
            List of extracted frame paths
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise VideoProcessingError(f"Video file not found: {video_path}")
        
        # Optional border cropping
        if self.config.crop_enabled:
            work_video = self.border_crop_processor.crop_video(video_path)
        else:
            work_video = video_path
        
        # Extract frames
        frame_dir = output_dir or (self.config.frames_dir / video_path.stem)
        frames = self.scene_frame_processor.extract_frames(work_video, frame_dir, min_frames)
        
        # Optional deduplication
        if self.config.dedup_enabled:
            frames = self.deduplication_processor.remove_duplicates(frames)
        
        return frames
    
    def cleanup_temp_files(self) -> None:
        """Clean up temporary files and directories"""
        try:
            # Clean up tmp directory
            if self.config.tmp_dir.exists():
                import shutil
                shutil.rmtree(self.config.tmp_dir)
                self.logger.info(f"Cleaned up temporary directory: {self.config.tmp_dir}")
        except Exception as e:
            self.logger.warning(f"Failed to cleanup temp files: {e}")
    
    def get_config(self) -> SDKConfig:
        """Get the current configuration"""
        return self.config
    
    def update_config(self, **kwargs) -> None:
        """Update configuration parameters"""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
            else:
                self.logger.warning(f"Unknown configuration parameter: {key}")
        
        # Re-validate configuration
        self.config.validate()
        self.logger.info(f"Configuration updated: {kwargs}")
    
    def crop_video(self, video_path: Union[str, Path], output_path: Optional[Path] = None) -> Path:
        """
        Crop borders from a video
        
        Args:
            video_path: Path to input video
            output_path: Path for output video (optional)
            
        Returns:
            Path to cropped video
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise VideoProcessingError(f"Video file not found: {video_path}")
        
        return self.border_crop_processor.crop_video(video_path, output_path)
    
    def encode_text(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for text
        
        Args:
            texts: List of text strings
            
        Returns:
            List of text embedding vectors
        """
        return self.embedding_processor.encode_text(texts)
    
    def compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Compute cosine similarity between two embeddings
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score
        """
        return self.embedding_processor.compute_similarity(embedding1, embedding2)
    
    def search_similar_frames(
        self, 
        query_embedding: List[float], 
        frame_embeddings: List[List[float]], 
        top_k: int = 5
    ) -> List[Tuple[int, float]]:
        """
        Search for similar frames given a query embedding
        
        Args:
            query_embedding: Query embedding vector
            frame_embeddings: List of frame embedding vectors
            top_k: Number of top results to return
            
        Returns:
            List of (index, similarity_score) tuples
        """
        return self.embedding_processor.search_similar_frames(
            query_embedding, frame_embeddings, top_k
        )
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics and system information"""
        stats = {
            "config": self.config.to_dict(),
            "gpu_available": self.embedding_processor.is_gpu_available(),
            "model_info": self.embedding_processor.get_model_info(),
            "temp_dir_size": self._get_dir_size(self.config.tmp_dir),
            "frames_dir_size": self._get_dir_size(self.config.frames_dir)
        }
        return stats
    
    def _get_dir_size(self, path: Path) -> int:
        """Get directory size in bytes"""
        if not path.exists():
            return 0
        
        total_size = 0
        try:
            for dirpath, dirnames, filenames in path.walk():
                for filename in filenames:
                    file_path = dirpath / filename
                    total_size += file_path.stat().st_size
        except Exception:
            pass
        
        return total_size
