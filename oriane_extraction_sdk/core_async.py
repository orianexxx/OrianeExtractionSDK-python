"""
Async Core SDK implementation for the OrianeExtractionSDK

This module provides asynchronous initialization and processing capabilities,
allowing models to be loaded in the background while the SDK remains responsive.
"""

import asyncio
import concurrent.futures
import threading
import time
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, Tuple, Callable
from enum import Enum

from .config import SDKConfig
from .exceptions import VideoProcessingError, EmbeddingError
from .processors import (
    BorderCropProcessor,
    SceneFrameProcessor,
    DeduplicationProcessor,
    EmbeddingProcessor
)
from .utils import setup_logging, profile_operation
from .core import ProcessingResult  # Import from existing sync core


class SDKStatus(Enum):
    """SDK initialization status"""
    INITIALIZING = "initializing"
    LOADING_MODEL = "loading_model"
    READY = "ready"
    ERROR = "error"


class AsyncOrianeExtractionSDK:
    """
    Async version of the OrianeExtractionSDK with background model loading
    
    This class provides the same functionality as the sync version but allows
    for asynchronous initialization where the model loading happens in the
    background without blocking the main thread.
    """
    
    def __init__(
        self, 
        config: Optional[SDKConfig] = None, 
        env_file: Optional[str] = None, 
        create_default_env: bool = True
    ):
        """
        Initialize the SDK asynchronously
        
        Args:
            config: SDK configuration instance. If None, loads from environment
            env_file: Path to .env file for configuration
            create_default_env: If True, creates a default .env file if none exists
        """
        # Load configuration
        if config is None:
            config = SDKConfig.from_env(env_file, create_default=create_default_env)
        
        self.config = config
        self.config.validate()
        
        # Setup logging
        self.logger = setup_logging()
        
        # Initialize status tracking
        self.status = SDKStatus.INITIALIZING
        self.initialization_error: Optional[str] = None
        self.model_load_progress: float = 0.0
        
        # Initialize processors (non-embedding ones are quick)
        self.border_crop_processor = BorderCropProcessor(self.config)
        self.scene_frame_processor = SceneFrameProcessor(self.config)
        self.deduplication_processor = DeduplicationProcessor(self.config)
        self.embedding_processor: Optional[EmbeddingProcessor] = None
        
        # Threading for background model loading
        self._model_load_thread: Optional[threading.Thread] = None
        self._model_load_future: Optional[concurrent.futures.Future] = None
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        
        # Callbacks for status updates
        self._status_callbacks: List[Callable[[SDKStatus, float], None]] = []
        
        self.logger.info("🚀 AsyncOrianeExtractionSDK initialized - starting background model loading")
    
    async def initialize_async(self, progress_callback: Optional[Callable[[SDKStatus, float], None]] = None) -> bool:
        """
        Initialize the SDK asynchronously with progress tracking
        
        Args:
            progress_callback: Optional callback function(status, progress) for status updates
            
        Returns:
            bool: True if initialization successful, False otherwise
        """
        if progress_callback:
            self._status_callbacks.append(progress_callback)
        
        try:
            # Start background model loading
            self._model_load_future = self._executor.submit(self._load_embedding_model)
            
            # Wait for completion with progress updates
            while not self._model_load_future.done():
                await asyncio.sleep(0.1)  # Check every 100ms
                self._notify_status_callbacks(self.status, self.model_load_progress)
            
            # Get the result
            self.embedding_processor = self._model_load_future.result()
            self.status = SDKStatus.READY
            self.model_load_progress = 1.0
            
            self._notify_status_callbacks(self.status, self.model_load_progress)
            self.logger.info("✅ AsyncOrianeExtractionSDK fully initialized and ready")
            return True
            
        except Exception as e:
            self.status = SDKStatus.ERROR
            self.initialization_error = str(e)
            self.logger.error(f"❌ Failed to initialize AsyncOrianeExtractionSDK: {e}")
            self._notify_status_callbacks(self.status, self.model_load_progress)
            return False
    
    def start_background_initialization(self, progress_callback: Optional[Callable[[SDKStatus, float], None]] = None) -> None:
        """
        Start background model loading without blocking
        
        Args:
            progress_callback: Optional callback function(status, progress) for status updates
        """
        if progress_callback:
            self._status_callbacks.append(progress_callback)
        
        if self._model_load_future is None:
            self._model_load_future = self._executor.submit(self._load_embedding_model)
            self.logger.info("🔄 Started background model loading")
    
    def _load_embedding_model(self) -> EmbeddingProcessor:
        """Load the embedding model in background thread"""
        try:
            self.status = SDKStatus.LOADING_MODEL
            self.model_load_progress = 0.1
            
            # Load real embedding processor
            self.logger.info(f"🔄 Loading embedding model: {self.config.model_name}")
            self.model_load_progress = 0.2
            
            # Create processor with progress tracking
            processor = EmbeddingProcessor(self.config)
            
            # Model loading is done in the EmbeddingProcessor constructor
            self.model_load_progress = 1.0
            self.logger.info("✅ Embedding model loaded successfully")
            
            return processor
            
        except Exception as e:
            self.status = SDKStatus.ERROR
            self.initialization_error = str(e)
            raise e
    
    def _notify_status_callbacks(self, status: SDKStatus, progress: float) -> None:
        """Notify all registered status callbacks"""
        for callback in self._status_callbacks:
            try:
                callback(status, progress)
            except Exception as e:
                self.logger.warning(f"Status callback error: {e}")
    
    def is_ready(self) -> bool:
        """Check if the SDK is fully initialized and ready for use"""
        return self.status == SDKStatus.READY
    
    def is_embedding_ready(self) -> bool:
        """Check if embedding functionality is ready"""
        return self.embedding_processor is not None and self.status == SDKStatus.READY
    
    def get_status(self) -> Tuple[SDKStatus, float, Optional[str]]:
        """Get current initialization status"""
        return self.status, self.model_load_progress, self.initialization_error
    
    async def wait_for_ready(self, timeout: Optional[float] = None) -> bool:
        """
        Wait for the SDK to be fully initialized
        
        Args:
            timeout: Maximum time to wait in seconds
            
        Returns:
            bool: True if ready, False if timeout or error
        """
        start_time = time.time()
        
        while self.status not in [SDKStatus.READY, SDKStatus.ERROR]:
            if timeout and (time.time() - start_time) > timeout:
                return False
            await asyncio.sleep(0.1)
        
        return self.status == SDKStatus.READY
    
    def _ensure_ready(self) -> None:
        """Ensure the SDK is ready for processing"""
        if self.status == SDKStatus.ERROR:
            raise VideoProcessingError(f"SDK initialization failed: {self.initialization_error}")
        elif self.status != SDKStatus.READY:
            raise VideoProcessingError("SDK not ready. Call await_ready() or wait_for_ready() first")
    
    def _ensure_embedding_ready(self) -> None:
        """Ensure embedding functionality is ready"""
        self._ensure_ready()
        if self.embedding_processor is None:
            raise EmbeddingError("Embedding processor not initialized")
    
    async def process_video_async(
        self,
        video_path: Union[str, Path],
        output_dir: Optional[Path] = None,
        code: Optional[str] = None,
        wait_for_ready: bool = True
    ) -> ProcessingResult:
        """
        Process a video asynchronously
        
        Args:
            video_path: Path to the video file
            output_dir: Output directory for frames
            code: Video code/identifier
            wait_for_ready: Whether to wait for SDK to be ready
            
        Returns:
            ProcessingResult with processing results
        """
        if wait_for_ready:
            ready = await self.wait_for_ready(timeout=300)  # 5 minute timeout
            if not ready:
                raise VideoProcessingError("SDK initialization timeout or failed")
        
        # Run the sync processing in executor to avoid blocking
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            self._executor,
            self._process_video_sync,
            video_path,
            output_dir,
            code
        )
        
        return result
    
    def _process_video_sync(
        self,
        video_path: Union[str, Path],
        output_dir: Optional[Path] = None,
        code: Optional[str] = None
    ) -> ProcessingResult:
        """Synchronous video processing (runs in executor)"""
        self._ensure_ready()
        
        video_path = Path(video_path)
        if not video_path.exists():
            raise VideoProcessingError(f"Video file not found: {video_path}")
        
        code = code or video_path.stem
        result = ProcessingResult(video_path)
        
        t0 = time.perf_counter()
        
        try:
            self.logger.info(f"[AsyncSDK] ▶ Processing video: {video_path.name}")
            
            # Phase 1: Border cropping (optional)
            if self.config.crop_enabled:
                work_video = self.border_crop_processor.crop_video(video_path)
            else:
                work_video = video_path
            
            # Phase 2: Scene frame extraction
            frame_dir = output_dir or (self.config.frames_dir / code)
            frames = self.scene_frame_processor.extract_frames(work_video, frame_dir)
            
            if not frames:
                result.success = False
                result.error = "No frames extracted from video"
                return result
            
            result.frames_extracted = len(frames)
            
            # Phase 3: Frame deduplication (optional)
            if self.config.dedup_enabled:
                frames = self.deduplication_processor.remove_duplicates(frames)
            
            result.frames_deduplicated = len(frames)
            
            if not frames:
                result.success = False
                result.error = "No frames remaining after deduplication"
                return result
            
            result.frames_paths = frames
            
            # Phase 4: Embedding inference (optional)
            if self.config.output_embeddings and self.embedding_processor:
                vectors = self._encode_frames_in_batches(frames)
                result.embeddings_generated = len(vectors)
                result.embeddings = vectors
            
            result.processing_time = time.perf_counter() - t0
            result.metadata = {
                "code": code,
                "cropped": self.config.crop_enabled and (work_video != video_path),
                "deduplicated": self.config.dedup_enabled,
                "embeddings_generated": self.config.output_embeddings and self.embedding_processor is not None
            }
            
            self.logger.info(f"[AsyncSDK] ✅ {video_path.name} processed in {result.processing_time:.1f}s")
            
        except Exception as e:
            result.success = False
            result.error = str(e)
            result.processing_time = time.perf_counter() - t0
            self.logger.error(f"[AsyncSDK] ❌ Error processing {video_path.name}: {e}")
        
        return result
    
    async def process_videos_async(
        self,
        video_paths: List[Union[str, Path]],
        output_dir: Optional[Path] = None,
        max_workers: Optional[int] = None,
        wait_for_ready: bool = True
    ) -> List[ProcessingResult]:
        """
        Process multiple videos asynchronously
        
        Args:
            video_paths: List of video file paths
            output_dir: Output directory for frames
            max_workers: Maximum number of concurrent workers
            wait_for_ready: Whether to wait for SDK to be ready
            
        Returns:
            List of ProcessingResult objects
        """
        if wait_for_ready:
            ready = await self.wait_for_ready(timeout=300)
            if not ready:
                raise VideoProcessingError("SDK initialization timeout or failed")
        
        if not video_paths:
            return []
        
        # Create async tasks for each video
        tasks = []
        for video_path in video_paths:
            task = self.process_video_async(video_path, output_dir, wait_for_ready=False)
            tasks.append(task)
        
        # Process videos concurrently
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Convert exceptions to error results
        final_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                error_result = ProcessingResult(
                    Path(video_paths[i]),
                    success=False,
                    error=str(result)
                )
                final_results.append(error_result)
            else:
                final_results.append(result)
        
        successful = sum(1 for r in final_results if r.success)
        self.logger.info(f"[AsyncSDK] Batch processing complete: {successful}/{len(final_results)} successful")
        
        return final_results
    
    def _encode_frames_in_batches(self, frames: List[Path]) -> List[List[float]]:
        """Process frames in batches (sync method for use in executor)"""
        self._ensure_embedding_ready()
        
        if not frames:
            return []
        
        # Delegate to the embedding processor's batch processing
        return self.embedding_processor.encode_frames(frames)
    
    # Synchronous methods for compatibility (these will block until ready)
    def process_video(
        self,
        video_path: Union[str, Path],
        output_dir: Optional[Path] = None,
        code: Optional[str] = None
    ) -> ProcessingResult:
        """
        Process a video synchronously (blocks until ready)
        
        For async processing, use process_video_async()
        """
        self._ensure_ready()
        return self._process_video_sync(video_path, output_dir, code)
    
    def get_frame_embeddings(
        self,
        frame_paths: List[Path],
        batch_size: Optional[int] = None
    ) -> List[List[float]]:
        """Generate embeddings for frame images (sync)"""
        self._ensure_embedding_ready()
        
        if not frame_paths:
            return []
        
        batch_size = batch_size or self.config.batch_size
        
        if len(frame_paths) <= batch_size:
            return self.embedding_processor.encode_frames(frame_paths)
        else:
            return self._encode_frames_in_batches(frame_paths)
    
    def encode_text(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for text (sync)"""
        self._ensure_embedding_ready()
        return self.embedding_processor.encode_text(texts)
    
    def compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Compute cosine similarity between embeddings (sync)"""
        self._ensure_embedding_ready()
        return self.embedding_processor.compute_similarity(embedding1, embedding2)
    
    def search_similar_frames(
        self, 
        query_embedding: List[float], 
        frame_embeddings: List[List[float]], 
        top_k: int = 5
    ) -> List[Tuple[int, float]]:
        """Search for similar frames (sync)"""
        self._ensure_embedding_ready()
        return self.embedding_processor.search_similar_frames(
            query_embedding, frame_embeddings, top_k
        )
    
    def crop_video(self, video_path: Union[str, Path], output_path: Optional[Path] = None) -> Path:
        """
        Crop borders from a video
        
        Args:
            video_path: Path to input video
            output_path: Path for output video (optional)
            
        Returns:
            Path to cropped video
        """
        self._ensure_ready()
        
        video_path = Path(video_path)
        if not video_path.exists():
            raise VideoProcessingError(f"Video file not found: {video_path}")
        
        return self.border_crop_processor.crop_video(video_path, output_path)
    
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
        self._ensure_ready()
        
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
    
    def get_config(self) -> SDKConfig:
        """Get the current configuration"""
        return self.config
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics and system information"""
        stats = {
            "config": self.config.to_dict(),
            "status": self.status.value,
            "initialization_progress": self.model_load_progress,
            "initialization_error": self.initialization_error,
            "embedding_ready": self.is_embedding_ready(),
            "ready": self.is_ready()
        }
        
        if self.embedding_processor:
            stats.update({
                "gpu_available": self.embedding_processor.is_gpu_available(),
                "model_info": self.embedding_processor.get_model_info()
            })
        
        return stats
    
    def cleanup_temp_files(self) -> None:
        """Clean up temporary files and directories"""
        if not self.config.cleanup_temp_files:
            return
            
        try:
            if self.config.tmp_dir.exists():
                import shutil
                shutil.rmtree(self.config.tmp_dir)
                self.logger.info(f"Cleaned up temporary directory: {self.config.tmp_dir}")
        except Exception as e:
            self.logger.warning(f"Failed to cleanup temp files: {e}")
    
    def __del__(self):
        """Cleanup when SDK is destroyed"""
        if hasattr(self, '_executor'):
            self._executor.shutdown(wait=False)
        
        if hasattr(self, 'embedding_processor') and self.embedding_processor:
            del self.embedding_processor


# Convenience factory function
async def create_async_sdk(
    config: Optional[SDKConfig] = None,
    env_file: Optional[str] = None,
    progress_callback: Optional[Callable[[SDKStatus, float], None]] = None,
    timeout: Optional[float] = 300.0
) -> AsyncOrianeExtractionSDK:
    """
    Factory function to create and initialize an AsyncOrianeExtractionSDK
    
    Args:
        config: SDK configuration
        env_file: Path to .env file
        progress_callback: Optional callback for initialization progress
        timeout: Initialization timeout in seconds
        
    Returns:
        Fully initialized AsyncOrianeExtractionSDK
    """
    sdk = AsyncOrianeExtractionSDK(config, env_file)
    success = await sdk.initialize_async(progress_callback)
    
    if not success:
        raise VideoProcessingError(f"Failed to initialize SDK: {sdk.initialization_error}")
    
    return sdk
