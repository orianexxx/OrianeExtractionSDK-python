#!/usr/bin/env python3
"""
Detailed analysis of SceneFrameProcessor CPU vs GPU performance
"""

import time
import tempfile
import subprocess
from pathlib import Path
from oriane_extraction_sdk.processors.scene_frame import SceneFrameProcessor
from oriane_extraction_sdk.config import SDKConfig
import shutil


def analyze_gpu_vs_cpu_performance():
    """Analyze why GPU is slower than CPU for scene frame processing"""
    
    print("🔍 ANALYZING SCENE FRAME PROCESSOR PERFORMANCE")
    print("=" * 60)
    
    # Find test video
    test_videos = list(Path("tests/assets/videos").glob("*.mp4"))
    if not test_videos:
        print("❌ No test videos found")
        return
    
    video_path = test_videos[0]
    print(f"📹 Test Video: {video_path.name}")
    print(f"📏 Video Size: {video_path.stat().st_size / (1024**2):.1f} MB")
    
    # Create config
    config = SDKConfig(
        tmp_dir=Path(tempfile.mkdtemp()),
        scene_thresh=0.3,
        min_frames=5,
        test_mode=True
    )
    
    # Test both CPU and GPU
    results = {}
    
    for mode in ["CPU", "GPU"]:
        print(f"\n🔧 Testing {mode} Mode")
        print("-" * 40)
        
        processor = SceneFrameProcessor(config)
        processor.gpu_available = (mode == "GPU")
        
        output_dir = config.tmp_dir / f"frames_{mode.lower()}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Profile individual components
        results[mode] = profile_scene_processing(processor, video_path, output_dir)
        
        # Show results
        print(f"📊 {mode} Results:")
        for component, timing in results[mode].items():
            print(f"  {component}: {timing:.2f}s")
    
    # Compare results
    print(f"\n📈 PERFORMANCE COMPARISON")
    print("=" * 60)
    
    for component in results["CPU"].keys():
        cpu_time = results["CPU"][component]
        gpu_time = results["GPU"][component]
        
        if cpu_time > 0:
            speedup = cpu_time / gpu_time if gpu_time > 0 else float('inf')
            improvement = ((cpu_time - gpu_time) / cpu_time) * 100 if cpu_time > 0 else 0
            
            winner = "🚀 GPU" if gpu_time < cpu_time else "🖥️ CPU"
            print(f"{component:<25} CPU: {cpu_time:>6.2f}s  GPU: {gpu_time:>6.2f}s  {winner} ({improvement:+.1f}%)")
    
    # Analyze the bottlenecks
    analyze_bottlenecks(results)
    
    # Test different strategies
    test_optimization_strategies(video_path)


def profile_scene_processing(processor, video_path, output_dir):
    """Profile individual components of scene processing"""
    timings = {}
    
    print("  📊 Profiling components...")
    
    # 1. FFmpeg scene detection
    start_time = time.time()
    tmp_scene = output_dir / "_scene_tmp"
    scene_paths = processor._ffmpeg_scene_frames(video_path, tmp_scene, 0.3)
    timings["FFmpeg Scene Detection"] = time.time() - start_time
    
    # 2. Video properties
    start_time = time.time()
    fps, total_frames = processor._get_video_properties(video_path)
    timings["Video Properties"] = time.time() - start_time
    
    # 3. Frame processing
    start_time = time.time()
    kept_frames = []
    seq_idx = 1
    
    for scene_path in scene_paths:
        pts = int(scene_path.stem)
        timestamp = pts / fps if fps > 0 else 0
        
        # Read frame
        import cv2
        img = cv2.imread(str(scene_path))
        if img is None:
            continue
        
        # Process and save frame
        if processor._process_and_save_frame(img, output_dir, timestamp, seq_idx):
            kept_frames.append(output_dir / f"{seq_idx}_{timestamp:.2f}.png")
            seq_idx += 1
    
    timings["Frame Processing"] = time.time() - start_time
    
    # 4. Uniform sampling fallback (if needed)
    if len(kept_frames) < 5:
        start_time = time.time()
        kept_frames = processor._uniform_sampling_fallback(
            video_path, output_dir, 5, existing_count=len(kept_frames)
        )
        timings["Uniform Sampling"] = time.time() - start_time
    else:
        timings["Uniform Sampling"] = 0.0
    
    # Clean up
    if tmp_scene.exists():
        shutil.rmtree(tmp_scene)
    
    print(f"  ✅ Extracted {len(kept_frames)} frames")
    return timings


def analyze_bottlenecks(results):
    """Analyze performance bottlenecks"""
    print(f"\n🔍 BOTTLENECK ANALYSIS")
    print("=" * 60)
    
    cpu_total = sum(results["CPU"].values())
    gpu_total = sum(results["GPU"].values())
    
    print(f"Total CPU Time: {cpu_total:.2f}s")
    print(f"Total GPU Time: {gpu_total:.2f}s")
    print(f"GPU Overhead: {gpu_total - cpu_total:.2f}s ({((gpu_total - cpu_total) / cpu_total) * 100:+.1f}%)")
    
    # Find the biggest bottleneck
    biggest_bottleneck = ""
    biggest_overhead = 0
    
    for component in results["CPU"].keys():
        cpu_time = results["CPU"][component]
        gpu_time = results["GPU"][component]
        overhead = gpu_time - cpu_time
        
        if overhead > biggest_overhead:
            biggest_overhead = overhead
            biggest_bottleneck = component
    
    print(f"\n🚨 Biggest Bottleneck: {biggest_bottleneck}")
    print(f"   Overhead: {biggest_overhead:.2f}s")
    
    # Analyze GPU-specific issues
    analyze_gpu_issues(results)


def analyze_gpu_issues(results):
    """Analyze specific GPU performance issues"""
    print(f"\n🔧 GPU PERFORMANCE ISSUES")
    print("=" * 60)
    
    # Check if GPU initialization is the problem
    ffmpeg_gpu_time = results["GPU"]["FFmpeg Scene Detection"]
    ffmpeg_cpu_time = results["CPU"]["FFmpeg Scene Detection"]
    
    if ffmpeg_gpu_time > ffmpeg_cpu_time:
        print("❌ GPU FFmpeg is slower than CPU FFmpeg")
        print("   Possible causes:")
        print("   - GPU initialization overhead")
        print("   - Memory transfer overhead (GPU ↔ CPU)")
        print("   - Suboptimal GPU filter implementation")
        print("   - Small video size doesn't justify GPU usage")
    
    # Check GPU memory usage
    print(f"\n🧠 GPU Memory Analysis:")
    try:
        import GPUtil
        gpus = GPUtil.getGPUs()
        if gpus:
            gpu = gpus[0]
            print(f"   GPU Memory Total: {gpu.memoryTotal} MB")
            print(f"   GPU Memory Used: {gpu.memoryUsed} MB")
            print(f"   GPU Utilization: {gpu.load * 100:.1f}%")
        else:
            print("   ❌ No GPU information available")
    except:
        print("   ❌ Could not get GPU information")


def test_optimization_strategies(video_path):
    """Test different optimization strategies"""
    print(f"\n🚀 TESTING OPTIMIZATION STRATEGIES")
    print("=" * 60)
    
    strategies = [
        ("Current GPU", ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-vf", "hwdownload,format=nv12,select='gt(scene\\,0.3)'"]),
        ("GPU No Download", ["-hwaccel", "cuda", "-vf", "select='gt(scene\\,0.3)'"]),
        ("CPU Multi-thread", ["-threads", "0", "-vf", "select='gt(scene\\,0.3)'"]),
        ("GPU Different Format", ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-vf", "hwdownload,format=bgr0,select='gt(scene\\,0.3)'"]),
    ]
    
    for strategy_name, ffmpeg_args in strategies:
        print(f"\n🔧 Testing: {strategy_name}")
        
        tmp_dir = Path(tempfile.mkdtemp())
        pattern = str(tmp_dir / "%d.png")
        
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(video_path),
            *ffmpeg_args,
            "-vsync", "vfr",
            "-frame_pts", "1",
            "-q:v", "2",
            pattern
        ]
        
        try:
            start_time = time.time()
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            execution_time = time.time() - start_time
            
            if result.returncode == 0:
                frame_count = len(list(tmp_dir.glob("*.png")))
                print(f"   ✅ {execution_time:.2f}s - {frame_count} frames")
            else:
                print(f"   ❌ Failed: {result.stderr}")
                
        except subprocess.TimeoutExpired:
            print(f"   ⏱️ Timeout (>60s)")
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        # Cleanup
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)


def test_video_size_impact():
    """Test how video size affects GPU vs CPU performance"""
    print(f"\n📏 VIDEO SIZE IMPACT ANALYSIS")
    print("=" * 60)
    
    test_videos = list(Path("tests/assets/videos").glob("*.mp4"))
    
    for video_path in test_videos:
        size_mb = video_path.stat().st_size / (1024**2)
        print(f"\n📹 {video_path.name} ({size_mb:.1f} MB)")
        
        # Quick test of CPU vs GPU
        for mode in ["CPU", "GPU"]:
            config = SDKConfig(
                tmp_dir=Path(tempfile.mkdtemp()),
                scene_thresh=0.3,
                min_frames=5,
                test_mode=True
            )
            
            processor = SceneFrameProcessor(config)
            processor.gpu_available = (mode == "GPU")
            
            output_dir = config.tmp_dir / "frames"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            try:
                start_time = time.time()
                frame_paths = processor.extract_frames(video_path, output_dir)
                execution_time = time.time() - start_time
                
                print(f"   {mode}: {execution_time:.2f}s ({len(frame_paths)} frames)")
                
            except Exception as e:
                print(f"   {mode}: FAILED - {e}")
            
            # Cleanup
            if config.tmp_dir.exists():
                shutil.rmtree(config.tmp_dir)


if __name__ == "__main__":
    analyze_gpu_vs_cpu_performance()
    test_video_size_impact()
