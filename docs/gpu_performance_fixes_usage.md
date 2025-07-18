# GPU Performance Fixes - Usage Guide

This guide explains how to use the new GPU performance fixes that resolve the issues where GPU was slower than CPU for scene frame extraction.

## 🚀 Quick Start

### Option 1: Use CPU for Small Files (Recommended)
```python
from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig

# Configuration optimized for small files
config = SDKConfig(
    force_cpu_scene_detection=True,  # Use CPU for all videos
    output_embeddings=True,
    min_frames=5
)

sdk = OrianeExtractionSDK(config=config)
result = sdk.process_video("your_video.mp4")
```

### Option 2: Smart GPU/CPU Selection (Recommended)
```python
from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig

# Configuration with smart selection
config = SDKConfig(
    force_cpu_scene_detection=False,
    enable_smart_gpu_selection=True,
    gpu_size_threshold_mb=50.0,  # Use GPU only for files > 50MB
    output_embeddings=True,
    min_frames=5
)

sdk = OrianeExtractionSDK(config=config)
result = sdk.process_video("your_video.mp4")
```

### Option 3: Environment Variables
```bash
# Copy the optimized configuration
cp .env.gpu_optimized .env

# Edit as needed
export VP_FORCE_CPU_SCENE_DETECTION=0
export VP_ENABLE_SMART_GPU_SELECTION=1
export VP_GPU_SIZE_THRESHOLD_MB=50.0
```

## 📊 Configuration Options

### GPU/CPU Selection Settings

| Setting | Environment Variable | Default | Description |
|---------|---------------------|---------|-------------|
| `force_cpu_scene_detection` | `VP_FORCE_CPU_SCENE_DETECTION` | `False` | Force CPU mode for all videos |
| `enable_smart_gpu_selection` | `VP_ENABLE_SMART_GPU_SELECTION` | `True` | Enable size-based selection |
| `gpu_size_threshold_mb` | `VP_GPU_SIZE_THRESHOLD_MB` | `50.0` | Minimum file size for GPU |

### Performance Tuning

**For Small Videos (< 50MB):**
```python
config = SDKConfig(
    force_cpu_scene_detection=True,
    gpu_size_threshold_mb=100.0,  # Higher threshold
    min_frames=3
)
```

**For Large Videos (> 100MB):**
```python
config = SDKConfig(
    force_cpu_scene_detection=False,
    enable_smart_gpu_selection=True,
    gpu_size_threshold_mb=20.0,  # Lower threshold
    min_frames=5
)
```

**For Mixed Workloads:**
```python
config = SDKConfig(
    enable_smart_gpu_selection=True,
    gpu_size_threshold_mb=50.0,  # Default threshold
    min_frames=5
)
```

## 🔧 Advanced Usage

### Manual GPU/CPU Selection
```python
from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig
from pathlib import Path

def process_with_smart_selection(video_path: str):
    video_path = Path(video_path)
    file_size_mb = video_path.stat().st_size / (1024 * 1024)
    
    if file_size_mb < 20:
        # Force CPU for small files
        config = SDKConfig(force_cpu_scene_detection=True)
    elif file_size_mb < 100:
        # Smart selection for medium files
        config = SDKConfig(
            enable_smart_gpu_selection=True,
            gpu_size_threshold_mb=50.0
        )
    else:
        # Always try GPU for large files
        config = SDKConfig(
            force_cpu_scene_detection=False,
            enable_smart_gpu_selection=False
        )
    
    sdk = OrianeExtractionSDK(config=config)
    return sdk.process_video(video_path)
```

### Batch Processing with Different Strategies
```python
from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig
from pathlib import Path

def process_video_batch(video_paths: list, size_threshold_mb: float = 50.0):
    """Process videos with optimized GPU/CPU selection"""
    
    results = []
    
    for video_path in video_paths:
        video_path = Path(video_path)
        file_size_mb = video_path.stat().st_size / (1024 * 1024)
        
        # Create optimized configuration based on file size
        if file_size_mb < size_threshold_mb:
            config = SDKConfig(
                force_cpu_scene_detection=True,
                output_embeddings=True,
                min_frames=3
            )
        else:
            config = SDKConfig(
                force_cpu_scene_detection=False,
                enable_smart_gpu_selection=True,
                gpu_size_threshold_mb=size_threshold_mb,
                output_embeddings=True,
                min_frames=3
            )
        
        sdk = OrianeExtractionSDK(config=config)
        result = sdk.process_video(video_path)
        results.append(result)
        
        print(f"{'✅' if result.success else '❌'} {video_path.name} "
              f"({file_size_mb:.1f}MB) - {result.processing_time:.2f}s - "
              f"{result.frames_extracted} frames")
    
    return results
```

## 🧪 Testing and Benchmarking

### Run Performance Tests
```bash
# Test with your video files
python test_gpu_fix.py

# Or test with specific configuration
python -c "
from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig
import time

# Test CPU vs GPU performance
for name, config in [
    ('CPU Only', SDKConfig(force_cpu_scene_detection=True)),
    ('Smart GPU', SDKConfig(enable_smart_gpu_selection=True, gpu_size_threshold_mb=50.0)),
    ('Always GPU', SDKConfig(force_cpu_scene_detection=False, enable_smart_gpu_selection=False))
]:
    sdk = OrianeExtractionSDK(config=config)
    start = time.time()
    result = sdk.process_video('your_video.mp4')
    end = time.time()
    print(f'{name}: {end-start:.2f}s, {result.frames_extracted} frames')
"
```

### Custom Benchmark Script
```python
import time
from pathlib import Path
from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig

def benchmark_configurations(video_path: str, runs: int = 3):
    """Benchmark different GPU/CPU configurations"""
    
    video_path = Path(video_path)
    file_size_mb = video_path.stat().st_size / (1024 * 1024)
    
    configs = [
        ("CPU Only", SDKConfig(force_cpu_scene_detection=True)),
        ("Smart GPU (50MB)", SDKConfig(enable_smart_gpu_selection=True, gpu_size_threshold_mb=50.0)),
        ("Smart GPU (20MB)", SDKConfig(enable_smart_gpu_selection=True, gpu_size_threshold_mb=20.0)),
        ("Always GPU", SDKConfig(force_cpu_scene_detection=False, enable_smart_gpu_selection=False))
    ]
    
    print(f"Benchmarking {video_path.name} ({file_size_mb:.1f}MB)")
    print("-" * 60)
    
    for name, config in configs:
        times = []
        frames_extracted = 0
        
        for run in range(runs):
            sdk = OrianeExtractionSDK(config=config)
            start = time.perf_counter()
            result = sdk.process_video(video_path)
            end = time.perf_counter()
            
            if result.success:
                times.append(end - start)
                frames_extracted = result.frames_extracted
            else:
                print(f"❌ {name} failed: {result.error}")
                break
        
        if times:
            avg_time = sum(times) / len(times)
            print(f"✅ {name:<20} {avg_time:.2f}s avg ({frames_extracted} frames)")
    
    return True

# Usage
benchmark_configurations("your_video.mp4", runs=3)
```

## 🔍 Debugging

### Enable Debug Logging
```python
import logging
from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig

# Enable debug logging to see GPU/CPU selection decisions
logging.basicConfig(level=logging.DEBUG)

sdk = OrianeExtractionSDK(config=SDKConfig(
    enable_smart_gpu_selection=True,
    gpu_size_threshold_mb=50.0
))

result = sdk.process_video("your_video.mp4")
```

### Check GPU Availability
```python
from oriane_extraction_sdk.processors.scene_frame import SceneFrameProcessor
from oriane_extraction_sdk.config import SDKConfig

processor = SceneFrameProcessor(SDKConfig())
print(f"GPU Available: {processor.gpu_available}")
print(f"FFmpeg Available: {processor.is_available()}")
```

## 📈 Performance Recommendations

### Based on File Size
- **< 5MB**: Always use CPU (`force_cpu_scene_detection=True`)
- **5-50MB**: Use smart selection with 50MB threshold
- **> 50MB**: Use smart selection with 20MB threshold or always GPU

### Based on Hardware
- **GPU with < 4GB VRAM**: Use CPU for most files
- **GPU with 4-8GB VRAM**: Use smart selection with 50MB threshold
- **GPU with > 8GB VRAM**: Use smart selection with 20MB threshold

### Based on Workload
- **Single large files**: Try GPU first
- **Batch of small files**: Use CPU
- **Mixed workloads**: Use smart selection

## 🚨 Troubleshooting

### GPU Command Failures
If you see GPU command failures in the logs:
```python
# Force CPU mode
config = SDKConfig(force_cpu_scene_detection=True)
```

### Performance Issues
If GPU is still slower than expected:
```python
# Increase the threshold
config = SDKConfig(
    enable_smart_gpu_selection=True,
    gpu_size_threshold_mb=100.0  # Higher threshold
)
```

### Memory Issues
If you encounter CUDA out of memory errors:
```python
# Use CPU for scene detection, GPU for other tasks
config = SDKConfig(
    force_cpu_scene_detection=True,
    model_device="cuda"  # Still use GPU for embeddings
)
```

## 🎯 Best Practices

1. **Start with CPU-only** for initial testing
2. **Use smart selection** for production workloads
3. **Monitor performance** with different file sizes
4. **Test with your specific video formats** and sizes
5. **Adjust thresholds** based on your hardware and workload

The fixes provide multiple strategies to ensure optimal performance regardless of your video sizes and hardware configuration.
