#!/usr/bin/env python3
"""
Comprehensive Performance Test Suite for OrianeExtractionSDK
Tests each processor individually with CPU vs GPU performance comparison
"""

import time
import json
import tempfile
import statistics
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import psutil
import GPUtil

from oriane_extraction_sdk import OrianeExtractionSDK
from oriane_extraction_sdk.config import SDKConfig
from oriane_extraction_sdk.processors import (
    BorderCropProcessor,
    SceneFrameProcessor, 
    DeduplicationProcessor,
    EmbeddingProcessor
)
from oriane_extraction_sdk.processors.embedding_mock import MockEmbeddingProcessor


@dataclass
class ProcessorTestResult:
    """Individual processor test result"""
    processor_name: str
    test_type: str  # 'CPU' or 'GPU'
    execution_time: float
    success: bool
    error: Optional[str] = None
    frames_processed: int = 0
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    gpu_usage: float = 0.0
    gpu_memory_usage: float = 0.0
    additional_metrics: Dict[str, Any] = None


@dataclass
class PerformanceReport:
    """Complete performance report for all processors"""
    video_file: str
    video_size_mb: float
    video_duration_sec: float
    test_timestamp: str
    system_info: Dict[str, Any]
    processor_results: List[ProcessorTestResult]
    summary: Dict[str, Any]


class PerformanceTestSuite:
    """Comprehensive performance testing suite"""
    
    def __init__(self, test_video_path: Path, output_dir: Path):
        self.test_video_path = test_video_path
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # System info
        self.system_info = self._get_system_info()
        
        # Test results
        self.results = []
        
    def _get_system_info(self) -> Dict[str, Any]:
        """Get system information"""
        import platform
        info = {
            "cpu_count": psutil.cpu_count(),
            "cpu_freq": psutil.cpu_freq()._asdict() if psutil.cpu_freq() else None,
            "memory_total_gb": psutil.virtual_memory().total / (1024**3),
            "platform": {
                "system": platform.system(),
                "node": platform.node(),
                "release": platform.release(),
                "version": platform.version(),
                "machine": platform.machine(),
                "processor": platform.processor()
            },
        }
        
        # GPU info
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                info["gpu_info"] = [{
                    "name": gpu.name,
                    "memory_total_mb": gpu.memoryTotal,
                    "driver": gpu.driver
                } for gpu in gpus]
            else:
                info["gpu_info"] = []
        except:
            info["gpu_info"] = []
            
        return info
    
    def _monitor_resources(self, duration: float = 1.0) -> Dict[str, float]:
        """Monitor system resources during test"""
        cpu_samples = []
        memory_samples = []
        gpu_samples = []
        gpu_memory_samples = []
        
        start_time = time.time()
        while time.time() - start_time < duration:
            # CPU and memory
            cpu_samples.append(psutil.cpu_percent(interval=0.1))
            memory_samples.append(psutil.virtual_memory().percent)
            
            # GPU
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu_samples.append(gpus[0].load * 100)
                    gpu_memory_samples.append(gpus[0].memoryUtil * 100)
                else:
                    gpu_samples.append(0.0)
                    gpu_memory_samples.append(0.0)
            except:
                gpu_samples.append(0.0)
                gpu_memory_samples.append(0.0)
                
            time.sleep(0.1)
        
        return {
            "cpu_usage": statistics.mean(cpu_samples) if cpu_samples else 0.0,
            "memory_usage": statistics.mean(memory_samples) if memory_samples else 0.0,
            "gpu_usage": statistics.mean(gpu_samples) if gpu_samples else 0.0,
            "gpu_memory_usage": statistics.mean(gpu_memory_samples) if gpu_memory_samples else 0.0,
        }
    
    def test_border_crop_processor(self) -> List[ProcessorTestResult]:
        """Test BorderCropProcessor with CPU vs GPU"""
        print("\n🔲 Testing BorderCropProcessor...")
        results = []
        
        # Test configurations
        configs = [
            ("CPU", {"crop_hwaccel": None}),
            ("GPU", {"crop_hwaccel": "cuda"}),
        ]
        
        for test_type, config_opts in configs:
            print(f"  Testing {test_type} mode...")
            
            try:
                # Create config
                config = SDKConfig(
                    tmp_dir=Path(tempfile.mkdtemp()),
                    crop_enabled=True,
                    test_mode=True,
                    **config_opts
                )
                
                processor = BorderCropProcessor(config)
                
                # Start monitoring
                start_time = time.time()
                
                # Run test
                try:
                    output_path = processor.crop_video(self.test_video_path)
                    execution_time = time.time() - start_time
                    
                    # Get resource usage
                    resources = self._monitor_resources(0.5)
                    
                    result = ProcessorTestResult(
                        processor_name="BorderCropProcessor",
                        test_type=test_type,
                        execution_time=execution_time,
                        success=True,
                        frames_processed=0,  # Not applicable for video processing
                        **resources,
                        additional_metrics={
                            "output_path": str(output_path),
                            "output_exists": output_path.exists(),
                            "output_size_mb": output_path.stat().st_size / (1024**2) if output_path.exists() else 0
                        }
                    )
                    
                except Exception as e:
                    execution_time = time.time() - start_time
                    result = ProcessorTestResult(
                        processor_name="BorderCropProcessor",
                        test_type=test_type,
                        execution_time=execution_time,
                        success=False,
                        error=str(e)
                    )
                
                results.append(result)
                print(f"    {test_type}: {result.execution_time:.2f}s {'✅' if result.success else '❌'}")
                
            except Exception as e:
                result = ProcessorTestResult(
                    processor_name="BorderCropProcessor",
                    test_type=test_type,
                    execution_time=0.0,
                    success=False,
                    error=str(e)
                )
                results.append(result)
                print(f"    {test_type}: FAILED - {e}")
        
        return results
    
    def test_scene_frame_processor(self) -> List[ProcessorTestResult]:
        """Test SceneFrameProcessor with CPU vs GPU"""
        print("\n🎬 Testing SceneFrameProcessor...")
        results = []
        
        for test_type in ["CPU", "GPU"]:
            print(f"  Testing {test_type} mode...")
            
            try:
                # Create config
                config = SDKConfig(
                    tmp_dir=Path(tempfile.mkdtemp()),
                    scene_thresh=0.3,
                    min_frames=5,
                    test_mode=True
                )
                
                processor = SceneFrameProcessor(config)
                
                # Force GPU availability
                if test_type == "GPU":
                    processor.gpu_available = True
                else:
                    processor.gpu_available = False
                
                # Create output directory
                output_dir = config.tmp_dir / "frames"
                output_dir.mkdir(parents=True, exist_ok=True)
                
                # Start monitoring
                start_time = time.time()
                
                try:
                    frame_paths = processor.extract_frames(self.test_video_path, output_dir)
                    execution_time = time.time() - start_time
                    
                    # Get resource usage
                    resources = self._monitor_resources(0.5)
                    
                    result = ProcessorTestResult(
                        processor_name="SceneFrameProcessor",
                        test_type=test_type,
                        execution_time=execution_time,
                        success=True,
                        frames_processed=len(frame_paths),
                        **resources,
                        additional_metrics={
                            "frames_extracted": len(frame_paths),
                            "avg_frame_size_kb": sum(p.stat().st_size for p in frame_paths if p.exists()) / (1024 * len(frame_paths)) if frame_paths else 0
                        }
                    )
                    
                except Exception as e:
                    execution_time = time.time() - start_time
                    result = ProcessorTestResult(
                        processor_name="SceneFrameProcessor",
                        test_type=test_type,
                        execution_time=execution_time,
                        success=False,
                        error=str(e)
                    )
                
                results.append(result)
                print(f"    {test_type}: {result.execution_time:.2f}s, {result.frames_processed} frames {'✅' if result.success else '❌'}")
                
            except Exception as e:
                result = ProcessorTestResult(
                    processor_name="SceneFrameProcessor",
                    test_type=test_type,
                    execution_time=0.0,
                    success=False,
                    error=str(e)
                )
                results.append(result)
                print(f"    {test_type}: FAILED - {e}")
        
        return results
    
    def test_deduplication_processor(self) -> List[ProcessorTestResult]:
        """Test DeduplicationProcessor (CPU-only, but test with different frame sets)"""
        print("\n🗂️ Testing DeduplicationProcessor...")
        results = []
        
        # First extract some frames to test deduplication
        config = SDKConfig(
            tmp_dir=Path(tempfile.mkdtemp()),
            test_mode=True
        )
        
        scene_processor = SceneFrameProcessor(config)
        output_dir = config.tmp_dir / "frames"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # Extract frames first
            frame_paths = scene_processor.extract_frames(self.test_video_path, output_dir)
            
            if not frame_paths:
                print("    No frames to test deduplication")
                return results
            
            # Test different scenarios
            test_scenarios = [
                ("Small Set", frame_paths[:5]),
                ("Large Set", frame_paths),
            ]
            
            for scenario_name, test_frames in test_scenarios:
                print(f"  Testing {scenario_name} ({len(test_frames)} frames)...")
                
                try:
                    processor = DeduplicationProcessor(config)
                    
                    # Start monitoring
                    start_time = time.time()
                    resources = self._monitor_resources(0.1)
                    
                    # Run deduplication
                    deduplicated_frames = processor.remove_duplicates(test_frames)
                    execution_time = time.time() - start_time
                    
                    result = ProcessorTestResult(
                        processor_name="DeduplicationProcessor",
                        test_type=scenario_name,
                        execution_time=execution_time,
                        success=True,
                        frames_processed=len(test_frames),
                        **resources,
                        additional_metrics={
                            "input_frames": len(test_frames),
                            "output_frames": len(deduplicated_frames),
                            "duplicates_removed": len(test_frames) - len(deduplicated_frames),
                            "deduplication_rate": (len(test_frames) - len(deduplicated_frames)) / len(test_frames) * 100
                        }
                    )
                    
                    results.append(result)
                    print(f"    {scenario_name}: {result.execution_time:.2f}s, {result.additional_metrics['duplicates_removed']} duplicates removed ✅")
                    
                except Exception as e:
                    execution_time = time.time() - start_time
                    result = ProcessorTestResult(
                        processor_name="DeduplicationProcessor",
                        test_type=scenario_name,
                        execution_time=execution_time,
                        success=False,
                        error=str(e)
                    )
                    results.append(result)
                    print(f"    {scenario_name}: FAILED - {e}")
                    
        except Exception as e:
            print(f"    Could not extract frames for deduplication test: {e}")
        
        return results
    
    def test_embedding_processor(self) -> List[ProcessorTestResult]:
        """Test EmbeddingProcessor with CPU vs GPU"""
        print("\n🧠 Testing EmbeddingProcessor...")
        results = []
        
        # First extract some frames to test embedding
        config = SDKConfig(
            tmp_dir=Path(tempfile.mkdtemp()),
            test_mode=True
        )
        
        scene_processor = SceneFrameProcessor(config)
        output_dir = config.tmp_dir / "frames"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # Extract frames first
            frame_paths = scene_processor.extract_frames(self.test_video_path, output_dir)[:5]  # Limit to 5 frames
            
            if not frame_paths:
                print("    No frames to test embedding")
                return results
            
            # Test configurations
            test_configs = [
                ("CPU Mock", {"model_device": "cpu", "test_mode": True}),
                ("GPU Mock", {"model_device": "cuda", "test_mode": True}),
            ]
            
            for test_type, config_opts in test_configs:
                print(f"  Testing {test_type}...")
                
                try:
                    # Create config
                    config = SDKConfig(
                        tmp_dir=Path(tempfile.mkdtemp()),
                        **config_opts
                    )
                    
                    # Use mock processor for testing
                    processor = MockEmbeddingProcessor(config)
                    
                    # Start monitoring
                    start_time = time.time()
                    
                    # Run embedding
                    embeddings = processor.encode_frames(frame_paths)
                    execution_time = time.time() - start_time
                    
                    # Get resource usage
                    resources = self._monitor_resources(0.5)
                    
                    result = ProcessorTestResult(
                        processor_name="EmbeddingProcessor",
                        test_type=test_type,
                        execution_time=execution_time,
                        success=True,
                        frames_processed=len(frame_paths),
                        **resources,
                        additional_metrics={
                            "embeddings_generated": len(embeddings),
                            "embedding_dimension": len(embeddings[0]) if embeddings else 0,
                            "avg_processing_time_per_frame": execution_time / len(frame_paths) if frame_paths else 0
                        }
                    )
                    
                    results.append(result)
                    print(f"    {test_type}: {result.execution_time:.2f}s, {len(embeddings)} embeddings ✅")
                    
                except Exception as e:
                    execution_time = time.time() - start_time
                    result = ProcessorTestResult(
                        processor_name="EmbeddingProcessor",
                        test_type=test_type,
                        execution_time=execution_time,
                        success=False,
                        error=str(e)
                    )
                    results.append(result)
                    print(f"    {test_type}: FAILED - {e}")
                    
        except Exception as e:
            print(f"    Could not extract frames for embedding test: {e}")
        
        return results
    
    def run_all_tests(self) -> PerformanceReport:
        """Run all processor tests and generate comprehensive report"""
        print("🚀 Starting Comprehensive Performance Test Suite")
        print(f"📹 Test Video: {self.test_video_path.name}")
        print(f"💾 Video Size: {self.test_video_path.stat().st_size / (1024**2):.1f} MB")
        print("="*60)
        
        start_time = time.time()
        
        # Run all tests
        all_results = []
        
        # Test each processor
        all_results.extend(self.test_border_crop_processor())
        all_results.extend(self.test_scene_frame_processor())
        all_results.extend(self.test_deduplication_processor())
        all_results.extend(self.test_embedding_processor())
        
        total_time = time.time() - start_time
        
        # Generate report
        report = PerformanceReport(
            video_file=self.test_video_path.name,
            video_size_mb=self.test_video_path.stat().st_size / (1024**2),
            video_duration_sec=0.0,  # Could be extracted with ffprobe
            test_timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            system_info=self.system_info,
            processor_results=all_results,
            summary=self._generate_summary(all_results, total_time)
        )
        
        return report
    
    def _generate_summary(self, results: List[ProcessorTestResult], total_time: float) -> Dict[str, Any]:
        """Generate performance summary"""
        summary = {
            "total_test_time": total_time,
            "tests_run": len(results),
            "successful_tests": sum(1 for r in results if r.success),
            "failed_tests": sum(1 for r in results if not r.success),
            "processor_comparison": {}
        }
        
        # Group by processor
        by_processor = {}
        for result in results:
            if result.processor_name not in by_processor:
                by_processor[result.processor_name] = []
            by_processor[result.processor_name].append(result)
        
        # Compare CPU vs GPU for each processor
        for processor_name, processor_results in by_processor.items():
            successful_results = [r for r in processor_results if r.success]
            
            if len(successful_results) >= 2:
                # Find CPU and GPU results
                cpu_results = [r for r in successful_results if 'CPU' in r.test_type]
                gpu_results = [r for r in successful_results if 'GPU' in r.test_type]
                
                if cpu_results and gpu_results:
                    cpu_time = min(r.execution_time for r in cpu_results)
                    gpu_time = min(r.execution_time for r in gpu_results)
                    
                    if cpu_time > 0:
                        speedup = cpu_time / gpu_time
                        improvement = ((cpu_time - gpu_time) / cpu_time) * 100
                        
                        summary["processor_comparison"][processor_name] = {
                            "cpu_time": cpu_time,
                            "gpu_time": gpu_time,
                            "speedup": speedup,
                            "improvement_percent": improvement,
                            "winner": "GPU" if gpu_time < cpu_time else "CPU"
                        }
        
        return summary
    
    def generate_html_report(self, report: PerformanceReport) -> Path:
        """Generate HTML performance report"""
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>OrianeExtractionSDK Performance Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        .header {{ background: #f0f0f0; padding: 20px; border-radius: 8px; }}
        .processor {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 8px; }}
        .success {{ background: #e8f5e8; }}
        .failure {{ background: #ffeaea; }}
        .comparison {{ background: #e6f3ff; padding: 10px; border-radius: 5px; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background: #f2f2f2; }}
        .metric {{ display: inline-block; margin: 5px 10px; }}
        .winner {{ font-weight: bold; color: #00aa00; }}
        .loser {{ color: #666; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🚀 OrianeExtractionSDK Performance Report</h1>
        <p><strong>Video:</strong> {report.video_file} ({report.video_size_mb:.1f} MB)</p>
        <p><strong>Test Date:</strong> {report.test_timestamp}</p>
        <p><strong>Total Test Time:</strong> {report.summary['total_test_time']:.2f}s</p>
        <p><strong>Tests:</strong> {report.summary['successful_tests']}/{report.summary['tests_run']} successful</p>
    </div>
    
    <h2>📊 Performance Comparison Summary</h2>
    <div class="comparison">
        <table>
            <tr>
                <th>Processor</th>
                <th>CPU Time</th>
                <th>GPU Time</th>
                <th>Speedup</th>
                <th>Improvement</th>
                <th>Winner</th>
            </tr>
"""
        
        for processor, comparison in report.summary.get('processor_comparison', {}).items():
            winner_class = "winner" if comparison['winner'] == 'GPU' else "loser"
            html_content += f"""
            <tr>
                <td>{processor}</td>
                <td>{comparison['cpu_time']:.2f}s</td>
                <td>{comparison['gpu_time']:.2f}s</td>
                <td>{comparison['speedup']:.2f}x</td>
                <td>{comparison['improvement_percent']:+.1f}%</td>
                <td class="{winner_class}">{comparison['winner']}</td>
            </tr>
"""
        
        html_content += """
        </table>
    </div>
    
    <h2>🔍 Detailed Results</h2>
"""
        
        # Group results by processor
        by_processor = {}
        for result in report.processor_results:
            if result.processor_name not in by_processor:
                by_processor[result.processor_name] = []
            by_processor[result.processor_name].append(result)
        
        for processor_name, processor_results in by_processor.items():
            html_content += f"""
    <div class="processor">
        <h3>{processor_name}</h3>
        <table>
            <tr>
                <th>Test Type</th>
                <th>Time</th>
                <th>Status</th>
                <th>Frames</th>
                <th>CPU Usage</th>
                <th>GPU Usage</th>
                <th>Details</th>
            </tr>
"""
            
            for result in processor_results:
                status_class = "success" if result.success else "failure"
                status_text = "✅ Success" if result.success else f"❌ Failed: {result.error}"
                
                html_content += f"""
            <tr class="{status_class}">
                <td>{result.test_type}</td>
                <td>{result.execution_time:.2f}s</td>
                <td>{status_text}</td>
                <td>{result.frames_processed}</td>
                <td>{result.cpu_usage:.1f}%</td>
                <td>{result.gpu_usage:.1f}%</td>
                <td>{str(result.additional_metrics) if result.additional_metrics else '-'}</td>
            </tr>
"""
            
            html_content += """
        </table>
    </div>
"""
        
        html_content += """
    <h2>🖥️ System Information</h2>
    <div class="processor">
        <ul>
"""
        
        for key, value in report.system_info.items():
            html_content += f"<li><strong>{key}:</strong> {value}</li>"
        
        html_content += """
        </ul>
    </div>
</body>
</html>
"""
        
        # Save HTML report
        html_file = self.output_dir / f"performance_report_{int(time.time())}.html"
        html_file.write_text(html_content)
        
        return html_file
    
    def save_json_report(self, report: PerformanceReport) -> Path:
        """Save detailed JSON report"""
        json_file = self.output_dir / f"performance_report_{int(time.time())}.json"
        
        # Convert to dict for JSON serialization
        report_dict = {
            "video_file": report.video_file,
            "video_size_mb": report.video_size_mb,
            "video_duration_sec": report.video_duration_sec,
            "test_timestamp": report.test_timestamp,
            "system_info": report.system_info,
            "processor_results": [
                {
                    "processor_name": r.processor_name,
                    "test_type": r.test_type,
                    "execution_time": r.execution_time,
                    "success": r.success,
                    "error": r.error,
                    "frames_processed": r.frames_processed,
                    "cpu_usage": r.cpu_usage,
                    "memory_usage": r.memory_usage,
                    "gpu_usage": r.gpu_usage,
                    "gpu_memory_usage": r.gpu_memory_usage,
                    "additional_metrics": r.additional_metrics
                }
                for r in report.processor_results
            ],
            "summary": report.summary
        }
        
        with open(json_file, 'w') as f:
            json.dump(report_dict, f, indent=2)
        
        return json_file


def main():
    """Main function to run performance tests"""
    # Find test video
    test_videos = list(Path("tests/assets/videos").glob("*.mp4"))
    if not test_videos:
        print("❌ No test videos found in tests/assets/videos/")
        return
    
    video_path = test_videos[0]
    output_dir = Path("performance_reports")
    
    # Create test suite
    suite = PerformanceTestSuite(video_path, output_dir)
    
    # Run tests
    report = suite.run_all_tests()
    
    # Generate reports
    html_file = suite.generate_html_report(report)
    json_file = suite.save_json_report(report)
    
    print("\n" + "="*60)
    print("📋 PERFORMANCE TEST COMPLETE")
    print("="*60)
    print(f"📄 HTML Report: {html_file}")
    print(f"📊 JSON Report: {json_file}")
    print(f"🎯 Total Test Time: {report.summary['total_test_time']:.2f}s")
    print(f"✅ Successful: {report.summary['successful_tests']}/{report.summary['tests_run']} tests")
    
    # Print summary
    if report.summary.get('processor_comparison'):
        print("\n🏆 PERFORMANCE WINNERS:")
        for processor, comparison in report.summary['processor_comparison'].items():
            winner = comparison['winner']
            improvement = comparison['improvement_percent']
            print(f"  {processor}: {winner} ({improvement:+.1f}%)")


if __name__ == "__main__":
    main()
