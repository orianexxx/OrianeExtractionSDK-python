# SDK Methods Documentation

This document provides comprehensive documentation for all methods available in both the synchronous `OrianeExtractionSDK` and asynchronous `AsyncOrianeExtractionSDK` classes.

## Table of Contents

1. [Initialization Methods](#initialization-methods)
2. [Video Processing Methods](#video-processing-methods)
3. [Frame Processing Methods](#frame-processing-methods)
4. [Embedding Methods](#embedding-methods)
5. [Similarity Methods](#similarity-methods)
6. [Utility Methods](#utility-methods)
7. [Configuration Methods](#configuration-methods)
8. [Status and Monitoring Methods](#status-and-monitoring-methods)
9. [Async-Specific Methods](#async-specific-methods)
10. [ProcessingResult Methods](#processingresult-methods)

---

## Initialization Methods

### `__init__(config=None, env_file=None, create_default_env=True)`

**Purpose**: Initialize the SDK with configuration parameters.

**Parameters**:
- `config` (Optional[SDKConfig]): SDK configuration instance. If None, loads from environment
- `env_file` (Optional[str]): Path to .env file for configuration
- `create_default_env` (bool): If True, creates a default .env file if none exists

**Returns**: None

**Example**:
```python
# Default initialization (loads from environment, creates .env if needed)
sdk = OrianeExtractionSDK()

# With custom configuration
config = SDKConfig(model_name="jinaai/jina-clip-v1", batch_size=16)
sdk = OrianeExtractionSDK(config=config)

# With environment file
sdk = OrianeExtractionSDK(env_file=".env.production")

# Without automatic .env creation
sdk = OrianeExtractionSDK(create_default_env=False)
```

**Internal Process**:
1. Loads configuration from environment or provided config
2. Validates configuration parameters
3. Sets up logging system
4. Initializes processors (border crop, scene frame, deduplication, embedding)
5. Loads AI model (blocking in sync version)

**Raises**:
- `ConfigurationError`: If configuration is invalid
- `EmbeddingError`: If AI model fails to load

---

## Video Processing Methods

### `process_video(video_path, output_dir=None, code=None)`

**Purpose**: Process a single video through the complete pipeline including border cropping, scene frame extraction, deduplication, and embedding inference.

**Parameters**:
- `video_path` (Union[str, Path]): Path to the video file
- `output_dir` (Optional[Path]): Output directory for frames (defaults to config.frames_dir)
- `code` (Optional[str]): Video code/identifier (defaults to video stem)

**Returns**: `ProcessingResult` - Complete processing results

**Example**:
```python
# Basic usage
result = sdk.process_video("video.mp4")

# With custom output directory
result = sdk.process_video("video.mp4", output_dir=Path("frames/video1"))

# With custom code
result = sdk.process_video("video.mp4", code="my_video_001")

# Check results
if result.success:
    print(f"Frames extracted: {result.frames_extracted}")
    print(f"Embeddings generated: {result.embeddings_generated}")
    print(f"Processing time: {result.processing_time:.1f}s")
else:
    print(f"Error: {result.error}")
```

**Internal Process**:
1. **Phase 1**: Border cropping (if enabled)
2. **Phase 2**: Scene frame extraction using FFmpeg
3. **Phase 3**: Frame deduplication (if enabled)
4. **Phase 4**: Embedding inference (if enabled)

**Performance**: Typical processing time for 1-minute video: 10-30 seconds

**Raises**:
- `VideoProcessingError`: If video file not found or processing fails
- `EmbeddingError`: If embedding generation fails

---

### `process_videos(video_paths, output_dir=None, max_workers=None)`

**Purpose**: Process multiple videos concurrently with thread-based parallelization.

**Parameters**:
- `video_paths` (List[Union[str, Path]]): List of video file paths
- `output_dir` (Optional[Path]): Output directory for frames
- `max_workers` (Optional[int]): Maximum number of concurrent workers (defaults to config.max_workers)

**Returns**: `List[ProcessingResult]` - List of processing results in same order as input

**Example**:
```python
# Process multiple videos
videos = ["video1.mp4", "video2.mp4", "video3.mp4"]
results = sdk.process_videos(videos)

# With custom worker count
results = sdk.process_videos(videos, max_workers=2)

# Check results
successful = sum(1 for r in results if r.success)
print(f"Successfully processed {successful}/{len(results)} videos")

for i, result in enumerate(results):
    video_name = videos[i]
    if result.success:
        print(f"✅ {video_name}: {result.frames_extracted} frames")
    else:
        print(f"❌ {video_name}: {result.error}")
```

**Internal Process**:
1. Creates ThreadPoolExecutor with specified max_workers
2. Submits each video for processing
3. Waits for all tasks to complete
4. Returns results in original order

**Performance**: Scales with available CPU cores and GPU memory

**Raises**:
- Individual video errors are captured in ProcessingResult objects

---

## Frame Processing Methods

### `extract_frames_only(video_path, output_dir=None, min_frames=None)`

**Purpose**: Extract frames from a video without generating embeddings (faster for frame-only workflows).

**Parameters**:
- `video_path` (Union[str, Path]): Path to the video file
- `output_dir` (Optional[Path]): Output directory for frames
- `min_frames` (Optional[int]): Minimum number of frames to extract

**Returns**: `List[Path]` - List of extracted frame paths

**Example**:
```python
# Extract frames only
frames = sdk.extract_frames_only("video.mp4")
print(f"Extracted {len(frames)} frames")

# With minimum frame count
frames = sdk.extract_frames_only("video.mp4", min_frames=10)

# With custom output directory
frames = sdk.extract_frames_only("video.mp4", output_dir=Path("frames"))

# Process frames
for frame_path in frames:
    print(f"Frame: {frame_path}")
```

**Internal Process**:
1. Optional border cropping (if enabled)
2. Scene frame extraction
3. Optional deduplication (if enabled)
4. Returns frame paths without embedding generation

**Performance**: 2-5x faster than full processing (no embedding inference)

**Raises**:
- `VideoProcessingError`: If video file not found or extraction fails

---

### `crop_video(video_path, output_path=None)`

**Purpose**: Crop borders from a video to remove black bars or unwanted regions.

**Parameters**:
- `video_path` (Union[str, Path]): Path to input video
- `output_path` (Optional[Path]): Path for output video (optional)

**Returns**: `Path` - Path to cropped video

**Example**:
```python
# Crop video borders
cropped_path = sdk.crop_video("input.mp4")
print(f"Cropped video saved to: {cropped_path}")

# With custom output path
cropped_path = sdk.crop_video("input.mp4", output_path=Path("cropped.mp4"))
```

**Internal Process**:
1. Analyzes video frames to detect borders
2. Calculates optimal crop parameters
3. Uses FFmpeg to crop video
4. Saves cropped video to temporary or specified location

**Performance**: Typically 10-20% of original video processing time

**Raises**:
- `VideoProcessingError`: If video file not found or cropping fails

---

## Embedding Methods

### `get_frame_embeddings(frame_paths, batch_size=None)`

**Purpose**: Generate embeddings for a list of frame images using the loaded AI model.

**Parameters**:
- `frame_paths` (List[Path]): List of paths to frame images
- `batch_size` (Optional[int]): Batch size for processing (defaults to config.batch_size)

**Returns**: `List[List[float]]` - List of embedding vectors

**Example**:
```python
# Generate embeddings for frames
frame_paths = [Path("frame1.png"), Path("frame2.png"), Path("frame3.png")]
embeddings = sdk.get_frame_embeddings(frame_paths)

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding dimension: {len(embeddings[0])}")

# With custom batch size
embeddings = sdk.get_frame_embeddings(frame_paths, batch_size=8)
```

**Internal Process**:
1. Loads images from frame paths
2. Preprocesses images for AI model
3. Processes in batches to avoid memory issues
4. Generates normalized embedding vectors
5. Returns embeddings in same order as input frames

**Performance**: ~100-500 frames per second (depends on GPU and batch size)

**Raises**:
- `EmbeddingError`: If embedding generation fails
- `FileNotFoundError`: If frame files not found

---

### `encode_text(texts)`

**Purpose**: Generate embeddings for text queries using the same AI model as frames.

**Parameters**:
- `texts` (List[str]): List of text strings to encode

**Returns**: `List[List[float]]` - List of text embedding vectors

**Example**:
```python
# Generate text embeddings
texts = ["red car", "blue sky", "green tree", "person walking"]
text_embeddings = sdk.encode_text(texts)

print(f"Generated {len(text_embeddings)} text embeddings")

# Single text
query_embedding = sdk.encode_text(["sports car"])[0]
```

**Internal Process**:
1. Tokenizes text using AI model's tokenizer
2. Processes through text encoder
3. Generates normalized embedding vectors
4. Returns embeddings in same order as input texts

**Performance**: ~1000 texts per second

**Raises**:
- `EmbeddingError`: If text encoding fails

---

## Similarity Methods

### `compute_similarity(embedding1, embedding2)`

**Purpose**: Compute cosine similarity between two embedding vectors.

**Parameters**:
- `embedding1` (List[float]): First embedding vector
- `embedding2` (List[float]): Second embedding vector

**Returns**: `float` - Cosine similarity score between -1.0 and 1.0

**Example**:
```python
# Compute similarity between two embeddings
similarity = sdk.compute_similarity(embedding1, embedding2)
print(f"Similarity: {similarity:.3f}")

# Text-to-image similarity
text_embedding = sdk.encode_text(["red car"])[0]
frame_embedding = frame_embeddings[0]
similarity = sdk.compute_similarity(text_embedding, frame_embedding)

if similarity > 0.7:
    print("High similarity - frame likely contains a red car")
elif similarity > 0.3:
    print("Moderate similarity")
else:
    print("Low similarity")
```

**Internal Process**:
1. Converts lists to NumPy arrays
2. Computes dot product of vectors
3. Computes L2 norms (magnitudes)
4. Returns dot_product / (norm1 * norm2)

**Mathematical Formula**:
```
cosine_similarity = (A · B) / (||A|| × ||B||)
```

**Performance**: ~1 million comparisons per second

**Raises**:
- Returns 0.0 if computation fails

---

### `search_similar_frames(query_embedding, frame_embeddings, top_k=5)`

**Purpose**: Search for the most similar frames to a query embedding.

**Parameters**:
- `query_embedding` (List[float]): Query embedding vector
- `frame_embeddings` (List[List[float]]): List of frame embeddings to search
- `top_k` (int): Number of top results to return (default: 5)

**Returns**: `List[Tuple[int, float]]` - List of (frame_index, similarity_score) tuples

**Example**:
```python
# Search for frames similar to text query
query_text = "red car"
query_embedding = sdk.encode_text([query_text])[0]
similar_frames = sdk.search_similar_frames(query_embedding, frame_embeddings)

print(f"Top {len(similar_frames)} similar frames for '{query_text}':")
for frame_idx, similarity in similar_frames:
    print(f"  Frame {frame_idx}: {similarity:.3f}")

# Use with frame paths
for frame_idx, similarity in similar_frames:
    frame_path = frame_paths[frame_idx]
    print(f"  {frame_path.name}: {similarity:.3f}")
```

**Internal Process**:
1. Computes similarity between query and each frame embedding
2. Sorts results by similarity score (descending)
3. Returns top K results
4. Skips None/invalid embeddings

**Performance**: ~10,000 frames searched per second

**Raises**:
- Returns empty list if search fails

---

## Utility Methods

### `cleanup_temp_files()`

**Purpose**: Clean up temporary files and directories created during processing.

**Parameters**: None

**Returns**: None

**Example**:
```python
# Clean up temporary files
sdk.cleanup_temp_files()
```

**Internal Process**:
1. Checks if cleanup is enabled in configuration
2. Removes temporary directory and contents
3. Logs cleanup actions

**Usage**: Call after processing is complete to free disk space

---

## Configuration Methods

### `get_config()`

**Purpose**: Get the current SDK configuration.

**Parameters**: None

**Returns**: `SDKConfig` - Current configuration object

**Example**:
```python
# Get current configuration
config = sdk.get_config()
print(f"Model: {config.model_name}")
print(f"Batch size: {config.batch_size}")
print(f"Output embeddings: {config.output_embeddings}")
```

---

### `update_config(**kwargs)`

**Purpose**: Update configuration parameters dynamically.

**Parameters**:
- `**kwargs`: Configuration parameters to update

**Returns**: None

**Example**:
```python
# Update configuration
sdk.update_config(batch_size=32, output_embeddings=True)

# Update multiple parameters
sdk.update_config(
    crop_enabled=False,
    dedup_enabled=True,
    scene_threshold=0.5
)
```

**Internal Process**:
1. Updates specified configuration parameters
2. Re-validates configuration
3. Logs configuration changes

**Raises**:
- Logs warnings for unknown parameters

---

## Status and Monitoring Methods

### `get_processing_stats()`

**Purpose**: Get processing statistics and system information.

**Parameters**: None

**Returns**: `Dict[str, Any]` - Dictionary with processing statistics

**Example**:
```python
# Get processing statistics
stats = sdk.get_processing_stats()
print(f"GPU Available: {stats['gpu_available']}")
print(f"Model Info: {stats['model_info']}")
print(f"Config: {stats['config']}")
```

**Returned Data**:
```python
{
    "config": dict,           # Current configuration
    "gpu_available": bool,    # GPU availability
    "model_info": dict,       # AI model information
    "temp_dir_size": int,     # Temporary directory size in bytes
    "frames_dir_size": int    # Frames directory size in bytes
}
```

---

## Async-Specific Methods

The following methods are available only in `AsyncOrianeExtractionSDK`:

### `initialize_async(progress_callback=None)`

**Purpose**: Initialize the SDK asynchronously with progress tracking.

**Parameters**:
- `progress_callback` (Optional[Callable[[SDKStatus, float], None]]): Progress callback function

**Returns**: `bool` - True if initialization successful

**Example**:
```python
def progress_callback(status, progress):
    print(f"Status: {status.value}, Progress: {progress:.1%}")

sdk = AsyncOrianeExtractionSDK()
success = await sdk.initialize_async(progress_callback)
```

---

### `start_background_initialization(progress_callback=None)`

**Purpose**: Start background model loading without blocking.

**Parameters**:
- `progress_callback` (Optional[Callable[[SDKStatus, float], None]]): Progress callback function

**Returns**: None

**Example**:
```python
sdk = AsyncOrianeExtractionSDK()
sdk.start_background_initialization(progress_callback)
# Do other work while model loads
await sdk.wait_for_ready()
```

---

### `wait_for_ready(timeout=None)`

**Purpose**: Wait for the SDK to be fully initialized.

**Parameters**:
- `timeout` (Optional[float]): Maximum time to wait in seconds

**Returns**: `bool` - True if ready, False if timeout

**Example**:
```python
# Wait indefinitely
ready = await sdk.wait_for_ready()

# Wait with timeout
ready = await sdk.wait_for_ready(timeout=120)  # 2 minutes
if not ready:
    print("SDK initialization timed out")
```

---

### `is_ready()`

**Purpose**: Check if the SDK is fully initialized and ready for use.

**Parameters**: None

**Returns**: `bool` - True if ready

**Example**:
```python
if sdk.is_ready():
    result = await sdk.process_video_async("video.mp4")
else:
    print("SDK not ready yet")
```

---

### `is_embedding_ready()`

**Purpose**: Check if embedding functionality is ready.

**Parameters**: None

**Returns**: `bool` - True if embedding processor is ready

**Example**:
```python
if sdk.is_embedding_ready():
    embeddings = sdk.encode_text(["query"])
```

---

### `get_status()`

**Purpose**: Get current initialization status.

**Parameters**: None

**Returns**: `Tuple[SDKStatus, float, Optional[str]]` - Status, progress, error

**Example**:
```python
status, progress, error = sdk.get_status()
print(f"Status: {status.value}")
print(f"Progress: {progress:.1%}")
if error:
    print(f"Error: {error}")
```

---

### `process_video_async(video_path, output_dir=None, code=None, wait_for_ready=True)`

**Purpose**: Process a video asynchronously.

**Parameters**:
- `video_path` (Union[str, Path]): Path to the video file
- `output_dir` (Optional[Path]): Output directory for frames
- `code` (Optional[str]): Video code/identifier
- `wait_for_ready` (bool): Whether to wait for SDK to be ready

**Returns**: `ProcessingResult` - Processing results

**Example**:
```python
# Process video asynchronously
result = await sdk.process_video_async("video.mp4")

# Process without waiting (raises error if not ready)
result = await sdk.process_video_async("video.mp4", wait_for_ready=False)
```

---

### `process_videos_async(video_paths, output_dir=None, max_workers=None, wait_for_ready=True)`

**Purpose**: Process multiple videos asynchronously with concurrency.

**Parameters**:
- `video_paths` (List[Union[str, Path]]): List of video file paths
- `output_dir` (Optional[Path]): Output directory for frames
- `max_workers` (Optional[int]): Maximum number of concurrent workers
- `wait_for_ready` (bool): Whether to wait for SDK to be ready

**Returns**: `List[ProcessingResult]` - List of processing results

**Example**:
```python
# Process multiple videos asynchronously
videos = ["video1.mp4", "video2.mp4", "video3.mp4"]
results = await sdk.process_videos_async(videos)
```

---

### `create_async_sdk(config=None, env_file=None, progress_callback=None, timeout=300.0)`

**Purpose**: Factory function to create and initialize an AsyncOrianeExtractionSDK.

**Parameters**:
- `config` (Optional[SDKConfig]): SDK configuration
- `env_file` (Optional[str]): Path to .env file
- `progress_callback` (Optional[Callable]): Progress callback function
- `timeout` (Optional[float]): Initialization timeout in seconds

**Returns**: `AsyncOrianeExtractionSDK` - Fully initialized SDK

**Example**:
```python
# Create and initialize SDK in one step
sdk = await create_async_sdk(progress_callback=progress_callback)
```

---

## ProcessingResult Methods

### `to_dict()`

**Purpose**: Convert processing result to dictionary format.

**Parameters**: None

**Returns**: `Dict[str, Any]` - Dictionary representation

**Example**:
```python
result = sdk.process_video("video.mp4")
result_dict = result.to_dict()
print(json.dumps(result_dict, indent=2))
```

**Returned Data**:
```python
{
    "video_path": str,
    "success": bool,
    "error": str,
    "frames_extracted": int,
    "frames_deduplicated": int,
    "embeddings_generated": int,
    "processing_time": float,
    "frames_paths": List[str],
    "metadata": dict
}
```

---

### `save_embeddings(output_path)`

**Purpose**: Save embeddings and frame paths to JSON file.

**Parameters**:
- `output_path` (Path): Path to output JSON file

**Returns**: None

**Example**:
```python
result = sdk.process_video("video.mp4")
result.save_embeddings(Path("embeddings.json"))
```

**Output Format**:
```json
{
    "video_path": "video.mp4",
    "frames": [
        {
            "path": "frame_001.png",
            "embedding": [0.1, 0.2, 0.3, ...]
        }
    ],
    "metadata": {
        "code": "video",
        "cropped": false,
        "deduplicated": true,
        "embeddings_generated": true
    }
}
```

---

## Method Comparison: Sync vs Async

| Method | Sync SDK | Async SDK | Notes |
|--------|----------|-----------|-------|
| `__init__` | ✅ Blocking | ✅ Non-blocking | Async loads model in background |
| `process_video` | ✅ | ✅ + `process_video_async` | Async version available |
| `process_videos` | ✅ | ✅ + `process_videos_async` | Async version with better concurrency |
| `get_frame_embeddings` | ✅ | ✅ | Same API in both |
| `encode_text` | ✅ | ✅ | Same API in both |
| `compute_similarity` | ✅ | ✅ | Same API in both |
| `search_similar_frames` | ✅ | ✅ | Same API in both |
| `extract_frames_only` | ✅ | ✅ | Same API in both |
| `crop_video` | ✅ | ✅ | Same API in both |
| Status methods | ❌ | ✅ | Async-only features |
| Initialization control | ❌ | ✅ | Async-only features |

---

## Error Handling

### Common Exceptions

- `VideoProcessingError`: Video file issues, processing failures
- `EmbeddingError`: AI model or embedding generation issues
- `ConfigurationError`: Invalid configuration parameters
- `StorageError`: File system or storage issues
- `OrianeExtractionError`: Base exception for all SDK errors

### Best Practices

```python
try:
    result = sdk.process_video("video.mp4")
    if result.success:
        print(f"Success: {result.frames_extracted} frames")
    else:
        print(f"Processing failed: {result.error}")
except VideoProcessingError as e:
    print(f"Video processing error: {e}")
except EmbeddingError as e:
    print(f"Embedding error: {e}")
except Exception as e:
    print(f"Unexpected error: {e}")
```

This comprehensive documentation covers all available methods in both SDK versions, providing developers with detailed information about parameters, return values, usage examples, and internal processes.
