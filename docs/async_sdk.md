# AsyncOrianeExtractionSDK Documentation

The `AsyncOrianeExtractionSDK` provides asynchronous initialization and processing capabilities, solving the issue of long model loading times by allowing the Jina CLIP model to be loaded in the background while your application remains responsive.

## The Problem

When initializing the regular `OrianeExtractionSDK`, the Jina CLIP model loading can take significant time:
- **First download**: 2-10 minutes (downloading ~2GB model)
- **Subsequent loads**: 30-60 seconds (loading into GPU memory)
- **CPU-only systems**: Even longer due to model initialization

This blocking behavior can make applications unresponsive during initialization.

## The Solution

The `AsyncOrianeExtractionSDK` provides:
- **Background model loading**: Models load in a separate thread
- **Progress tracking**: Real-time updates on loading progress
- **Non-blocking initialization**: Your application stays responsive
- **Status monitoring**: Check readiness without blocking
- **Full compatibility**: Same API as sync version once ready

---

## Quick Start

### Basic Async Usage

```python
import asyncio
from oriane_extraction_sdk import AsyncOrianeExtractionSDK

async def main():
    # Create SDK
    sdk = AsyncOrianeExtractionSDK()
    
    # Initialize with progress callback
    def progress_callback(status, progress):
        print(f"Status: {status.value}, Progress: {progress:.1%}")
    
    success = await sdk.initialize_async(progress_callback)
    
    if success:
        # Process video
        result = await sdk.process_video_async("video.mp4")
        print(f"Processed {result.frames_extracted} frames")

asyncio.run(main())
```

### Factory Function (Recommended)

```python
from oriane_extraction_sdk import create_async_sdk

async def main():
    sdk = await create_async_sdk()
    result = await sdk.process_video_async("video.mp4")

asyncio.run(main())
```

---

## Initialization Patterns

### 1. Wait for Full Initialization

```python
# Complete initialization before proceeding
sdk = AsyncOrianeExtractionSDK()
await sdk.initialize_async()

# SDK is now ready for all operations
result = await sdk.process_video_async("video.mp4")
```

### 2. Background Loading

```python
# Start loading in background
sdk = AsyncOrianeExtractionSDK()
sdk.start_background_initialization()

# Do other work while model loads
await do_other_work()

# Wait for completion when needed
await sdk.wait_for_ready()
result = await sdk.process_video_async("video.mp4")
```

### 3. Status Monitoring

```python
sdk = AsyncOrianeExtractionSDK()
sdk.start_background_initialization()

# Monitor status
while True:
    status, progress, error = sdk.get_status()
    print(f"Status: {status.value}, Progress: {progress:.1%}")
    
    if sdk.is_ready():
        break
    elif status == SDKStatus.ERROR:
        print(f"Error: {error}")
        break
    
    await asyncio.sleep(1)
```

---

## Progress Tracking

### Progress Callback

```python
def progress_callback(status: SDKStatus, progress: float):
    status_messages = {
        SDKStatus.INITIALIZING: "🔄 Initializing...",
        SDKStatus.LOADING_MODEL: "📥 Loading AI model...",
        SDKStatus.READY: "✅ Ready!",
        SDKStatus.ERROR: "❌ Error"
    }
    
    message = status_messages.get(status, str(status))
    bar = "█" * int(progress * 20) + "░" * (20 - int(progress * 20))
    print(f"\r{message} [{bar}] {progress:.1%}", end="")

sdk = AsyncOrianeExtractionSDK()
await sdk.initialize_async(progress_callback)
```

### Status Enum

```python
from oriane_extraction_sdk import SDKStatus

# Available statuses:
SDKStatus.INITIALIZING   # SDK is starting up
SDKStatus.LOADING_MODEL  # AI model is being loaded
SDKStatus.READY         # SDK is ready for processing
SDKStatus.ERROR         # An error occurred
```

---

## Video Processing

### Single Video Processing

```python
# Async processing
result = await sdk.process_video_async(
    video_path="video.mp4",
    output_dir=Path("frames"),
    wait_for_ready=True  # Wait for SDK to be ready
)

if result.success:
    print(f"Frames: {result.frames_extracted}")
    print(f"Embeddings: {result.embeddings_generated}")
```

### Batch Processing

```python
# Process multiple videos concurrently
videos = ["video1.mp4", "video2.mp4", "video3.mp4"]
results = await sdk.process_videos_async(videos)

successful = sum(1 for r in results if r.success)
print(f"Processed {successful}/{len(results)} videos")
```

### Processing Without Waiting

```python
# Process immediately if ready, otherwise raise error
try:
    result = await sdk.process_video_async(
        "video.mp4",
        wait_for_ready=False
    )
except VideoProcessingError as e:
    print(f"SDK not ready: {e}")
```

---

## Embedding and Similarity

All embedding methods work the same as the sync version once the SDK is ready:

```python
# Wait for embedding functionality
if await sdk.wait_for_ready():
    # Generate embeddings
    text_embeddings = sdk.encode_text(["red car", "blue sky"])
    
    # Compute similarity
    similarity = sdk.compute_similarity(
        text_embeddings[0], 
        text_embeddings[1]
    )
    
    # Search similar frames
    similar_frames = sdk.search_similar_frames(
        text_embeddings[0], 
        frame_embeddings, 
        top_k=5
    )
```

---

## Error Handling

### Initialization Errors

```python
try:
    sdk = await create_async_sdk(timeout=180)  # 3 minute timeout
except VideoProcessingError as e:
    print(f"SDK initialization failed: {e}")
```

### Processing Errors

```python
try:
    result = await sdk.process_video_async("video.mp4")
    if not result.success:
        print(f"Processing failed: {result.error}")
except VideoProcessingError as e:
    print(f"SDK not ready: {e}")
```

### Status Errors

```python
status, progress, error = sdk.get_status()
if status == SDKStatus.ERROR:
    print(f"Initialization error: {error}")
```

---

## Integration Patterns

### Web Application (FastAPI)

```python
from fastapi import FastAPI, BackgroundTasks
from oriane_extraction_sdk import AsyncOrianeExtractionSDK

app = FastAPI()
sdk = None

@app.on_event("startup")
async def startup_event():
    global sdk
    sdk = AsyncOrianeExtractionSDK()
    # Start background loading
    sdk.start_background_initialization()

@app.get("/status")
async def get_status():
    status, progress, error = sdk.get_status()
    return {
        "status": status.value,
        "progress": progress,
        "ready": sdk.is_ready(),
        "error": error
    }

@app.post("/process-video")
async def process_video(video_path: str):
    if not sdk.is_ready():
        return {"error": "SDK not ready yet"}
    
    result = await sdk.process_video_async(video_path)
    return result.to_dict()
```

### Background Task Processing

```python
import asyncio
from asyncio import Queue

async def video_processor(sdk: AsyncOrianeExtractionSDK, queue: Queue):
    """Background video processing worker"""
    await sdk.wait_for_ready()
    
    while True:
        try:
            video_path = await queue.get()
            result = await sdk.process_video_async(video_path)
            print(f"Processed: {video_path}")
            queue.task_done()
        except Exception as e:
            print(f"Error processing {video_path}: {e}")

async def main():
    sdk = AsyncOrianeExtractionSDK()
    queue = Queue()
    
    # Start background processing
    asyncio.create_task(video_processor(sdk, queue))
    
    # Add videos to queue
    for video in ["video1.mp4", "video2.mp4", "video3.mp4"]:
        await queue.put(video)
    
    # Wait for completion
    await queue.join()
```

### GUI Application Progress

```python
import tkinter as tk
from tkinter import ttk
import asyncio

class VideoProcessorGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.progress = ttk.Progressbar(self.root, length=300)
        self.status_label = tk.Label(self.root, text="Initializing...")
        self.sdk = None
        
    def progress_callback(self, status, progress):
        self.status_label.config(text=f"Status: {status.value}")
        self.progress.config(value=progress * 100)
        
    async def initialize_sdk(self):
        self.sdk = AsyncOrianeExtractionSDK()
        await self.sdk.initialize_async(self.progress_callback)
        self.status_label.config(text="Ready!")
        
    async def process_video(self, video_path):
        if self.sdk and self.sdk.is_ready():
            result = await self.sdk.process_video_async(video_path)
            return result
```

---

## Performance Considerations

### Memory Usage

```python
# Monitor memory usage
stats = sdk.get_processing_stats()
print(f"GPU Available: {stats['gpu_available']}")
print(f"Model Info: {stats['model_info']}")
```

### Concurrency Limits

```python
# Limit concurrent processing
results = await sdk.process_videos_async(
    videos,
    max_workers=2  # Process 2 videos at once
)
```

### Cleanup

```python
# Clean up resources
sdk.cleanup_temp_files()

# SDK automatically cleans up on deletion
del sdk
```

---

## Migration from Sync SDK

### Before (Sync)

```python
from oriane_extraction_sdk import OrianeExtractionSDK

# Blocks for 30-60 seconds
sdk = OrianeExtractionSDK()

# Process video
result = sdk.process_video("video.mp4")
```

### After (Async)

```python
from oriane_extraction_sdk import AsyncOrianeExtractionSDK

async def main():
    # Non-blocking initialization
    sdk = AsyncOrianeExtractionSDK()
    await sdk.initialize_async()
    
    # Async processing
    result = await sdk.process_video_async("video.mp4")

asyncio.run(main())
```

### Hybrid Approach

```python
# Use async for initialization, sync for processing
sdk = AsyncOrianeExtractionSDK()
await sdk.initialize_async()

# Now use sync methods (no more blocking)
result = sdk.process_video("video.mp4")  # Sync method
embeddings = sdk.encode_text(["query"])  # Sync method
```

---

## Best Practices

### 1. Use Factory Function for Simple Cases

```python
# Recommended for simple applications
sdk = await create_async_sdk()
```

### 2. Start Background Loading Early

```python
# Start loading as early as possible
sdk = AsyncOrianeExtractionSDK()
sdk.start_background_initialization()

# Do other initialization work
await setup_database()
await load_config()

# SDK should be ready by now
await sdk.wait_for_ready()
```

### 3. Handle Timeouts Gracefully

```python
ready = await sdk.wait_for_ready(timeout=120)
if not ready:
    print("SDK initialization timed out")
    # Fall back to sync SDK or retry
```

### 4. Provide User Feedback

```python
def progress_callback(status, progress):
    if status == SDKStatus.LOADING_MODEL:
        print(f"Loading AI model: {progress:.1%}")
    elif status == SDKStatus.READY:
        print("✅ Ready to process videos!")
```

### 5. Check Readiness Before Processing

```python
if sdk.is_ready():
    result = await sdk.process_video_async("video.mp4")
else:
    print("SDK not ready, please wait...")
```

---

## Troubleshooting

### Common Issues

1. **SDK Not Ready Error**
   ```python
   # Always check or wait for readiness
   await sdk.wait_for_ready()
   # or
   if not sdk.is_ready():
       return "SDK not ready"
   ```

2. **Timeout Issues**
   ```python
   # Increase timeout for slow systems
   ready = await sdk.wait_for_ready(timeout=300)  # 5 minutes
   ```

3. **Memory Issues**
   ```python
   # Monitor system resources
   stats = sdk.get_processing_stats()
   print(f"GPU Available: {stats['gpu_available']}")
   ```

### Debug Information

```python
# Get detailed status
status, progress, error = sdk.get_status()
print(f"Status: {status.value}")
print(f"Progress: {progress:.1%}")
print(f"Error: {error}")

# Get processing stats
stats = sdk.get_processing_stats()
print(f"Stats: {stats}")
```

The async SDK provides a much better user experience by eliminating the blocking model loading time while maintaining full compatibility with the sync API once initialized.
