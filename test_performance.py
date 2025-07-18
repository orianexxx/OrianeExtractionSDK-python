#!/usr/bin/env python3
"""
Performance test script for scene frame extraction optimizations
"""

import time
import tempfile
from pathlib import Path
from oriane_extraction_sdk import OrianeExtractionSDK
from oriane_extraction_sdk.config import SDKConfig

def run_performance_test():
    """Run performance tests comparing GPU vs CPU scene detection"""
    
    # Find a test video
    test_videos = list(Path("tests/assets/videos").glob("*.mp4"))
    if not test_videos:
        print("❌ No test videos found in tests/assets/videos/")
        return
    
    video_path = test_videos[0]
    print(f"🎥 Testing with video: {video_path.name}")
    
    # Test configurations
    configs = [
        ("GPU Optimized", {
            "tmp_dir": Path(tempfile.mkdtemp()),
            "scene_thresh": 0.3,
            "min_frames": 5,
            "test_mode": True
        }),
        ("CPU Fallback", {
            "tmp_dir": Path(tempfile.mkdtemp()),
            "scene_thresh": 0.3,
            "min_frames": 5,
            "test_mode": True
        })
    ]
    
    results = []
    
    for config_name, config_dict in configs:
        print(f"\n🚀 Testing {config_name}...")
        
        # Create SDK instance
        config = SDKConfig(**config_dict)
        sdk = OrianeExtractionSDK(config)
        
        # Force GPU availability for first test
        if config_name == "GPU Optimized":
            sdk.scene_frame_processor.gpu_available = True
        else:
            sdk.scene_frame_processor.gpu_available = False
        
        # Run test
        start_time = time.time()
        try:
            result = sdk.process_video(video_path)
            end_time = time.time()
            
            processing_time = end_time - start_time
            frame_count = len(result.frames_paths)
            
            results.append({
                "config": config_name,
                "time": processing_time,
                "frames": frame_count,
                "fps": frame_count / processing_time if processing_time > 0 else 0
            })
            
            print(f"✅ {config_name}: {processing_time:.2f}s, {frame_count} frames, {frame_count/processing_time:.2f} fps")
            
        except Exception as e:
            print(f"❌ {config_name} failed: {e}")
            results.append({
                "config": config_name,
                "time": float('inf'),
                "frames": 0,
                "fps": 0,
                "error": str(e)
            })
    
    # Print summary
    print("\n" + "="*50)
    print("📊 PERFORMANCE SUMMARY")
    print("="*50)
    
    for result in results:
        if "error" in result:
            print(f"{result['config']}: FAILED - {result['error']}")
        else:
            print(f"{result['config']}: {result['time']:.2f}s | {result['frames']} frames | {result['fps']:.2f} fps")
    
    # Calculate improvement
    if len(results) >= 2 and "error" not in results[0] and "error" not in results[1]:
        gpu_time = results[0]["time"]
        cpu_time = results[1]["time"]
        
        if gpu_time < cpu_time:
            improvement = ((cpu_time - gpu_time) / cpu_time) * 100
            print(f"\n🚀 GPU acceleration is {improvement:.1f}% faster than CPU!")
        else:
            slowdown = ((gpu_time - cpu_time) / cpu_time) * 100
            print(f"\n⚠️  GPU acceleration is {slowdown:.1f}% slower than CPU")
            print("   This can happen with small videos due to GPU initialization overhead")

def test_different_thresholds():
    """Test different scene detection thresholds"""
    print("\n" + "="*50)
    print("🔍 TESTING DIFFERENT THRESHOLDS")
    print("="*50)
    
    test_videos = list(Path("tests/assets/videos").glob("*.mp4"))
    if not test_videos:
        print("❌ No test videos found")
        return
    
    video_path = test_videos[0]
    thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
    
    for thresh in thresholds:
        config = SDKConfig(
            tmp_dir=Path(tempfile.mkdtemp()),
            scene_thresh=thresh,
            min_frames=5,
            test_mode=True
        )
        
        sdk = OrianeExtractionSDK(config)
        
        start_time = time.time()
        try:
            result = sdk.process_video(video_path)
            end_time = time.time()
            
            processing_time = end_time - start_time
            frame_count = len(result.frames_paths)
            
            print(f"Threshold {thresh}: {processing_time:.2f}s, {frame_count} frames")
            
        except Exception as e:
            print(f"Threshold {thresh}: FAILED - {e}")

if __name__ == "__main__":
    print("🎬 Scene Frame Extraction Performance Test")
    print("="*50)
    
    run_performance_test()
    test_different_thresholds()
    
    print("\n✅ Performance testing complete!")
