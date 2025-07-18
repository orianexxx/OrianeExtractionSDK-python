#!/usr/bin/env python3
"""
Comprehensive Test Controller for OrianeExtractionSDK
Runs all tests from tests/ directory and processes all video assets to generate detailed reports.
"""

import os
import sys
import json
import time
import tempfile
import logging
import traceback
import subprocess
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import psutil

# Add the project root to the Python path
sys.path.insert(0, str(Path(__file__).parent))

from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig
from oriane_extraction_sdk.processors import (
    BorderCropProcessor,
    SceneFrameProcessor, 
    DeduplicationProcessor,
    EmbeddingProcessor
)

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class TestResult:
    """Individual test result"""
    name: str
    success: bool
    execution_time: float
    details: Dict[str, Any]
    error: Optional[str] = None


@dataclass
class VideoProcessingResult:
    """Result of processing a single video"""
    video_path: str
    video_size_mb: float
    success: bool
    execution_time: float
    frames_extracted: int
    config_name: str
    error: Optional[str] = None
    gpu_used: bool = False
    cpu_usage: float = 0.0
    memory_usage: float = 0.0


class ComprehensiveTestController:
    """Comprehensive test controller for OrianeExtractionSDK"""
    
    def __init__(self):
        self.timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        self.test_results = []
        self.video_results = []
        self.test_videos = list(Path("tests/assets/videos").glob("*.mp4"))
        self.system_info = self._get_system_info()
        
    def _get_system_info(self) -> Dict[str, Any]:
        """Get system information"""
        import platform
        info = {
            "timestamp": self.timestamp,
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_count": psutil.cpu_count(),
            "memory_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "working_directory": str(Path.cwd()),
            "test_videos_count": len(self.test_videos),
            "test_videos": [v.name for v in self.test_videos]
        }
        
        # Check GPU availability
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                gpu_info = []
                for line in result.stdout.strip().split('\n'):
                    if line.strip():
                        name, memory = line.split(', ')
                        gpu_info.append({"name": name, "memory_mb": int(memory)})
                info["gpu_info"] = gpu_info
            else:
                info["gpu_info"] = []
        except:
            info["gpu_info"] = []
            
        return info
    
    def run_unit_tests(self) -> TestResult:
        """Run unit tests from tests/ directory"""
        logger.info("Running unit tests...")
        start_time = time.time()
        
        try:
            # Run pytest on tests directory
            result = subprocess.run([
                "python", "-m", "pytest", 
                "tests/", 
                "-v", 
                "--tb=short",
                "--json-report",
                f"--json-report-file=test_results_{self.timestamp}.json"
            ], capture_output=True, text=True, timeout=300)
            
            execution_time = time.time() - start_time
            
            # Parse pytest results
            details = {
                "command": " ".join(result.args),
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "execution_time": execution_time
            }
            
            # Try to load JSON report if it exists
            json_report_path = Path(f"test_results_{self.timestamp}.json")
            if json_report_path.exists():
                with open(json_report_path) as f:
                    pytest_report = json.load(f)
                    details["pytest_summary"] = pytest_report.get("summary", {})
                    details["pytest_tests"] = pytest_report.get("tests", [])
            
            success = result.returncode == 0
            error = None if success else f"Unit tests failed with code {result.returncode}"
            
            return TestResult(
                name="Unit Tests",
                success=success,
                execution_time=execution_time,
                details=details,
                error=error
            )
            
        except subprocess.TimeoutExpired:
            return TestResult(
                name="Unit Tests",
                success=False,
                execution_time=300,
                details={"error": "Test timeout"},
                error="Tests timed out after 5 minutes"
            )
        except Exception as e:
            return TestResult(
                name="Unit Tests",
                success=False,
                execution_time=time.time() - start_time,
                details={"error": str(e), "traceback": traceback.format_exc()},
                error=str(e)
            )
    
    def test_video_processing(self) -> List[VideoProcessingResult]:
        """Test video processing with all assets"""
        logger.info(f"Testing video processing with {len(self.test_videos)} videos...")
        results = []
        
        # Test configurations
        test_configs = [
            {
                "name": "CPU Only",
                "config": SDKConfig(
                    force_cpu_scene_detection=True,
                    enable_smart_gpu_selection=False,
                    output_embeddings=False,
                    min_frames=3,
                    test_mode=True
                )
            },
            {
                "name": "Smart GPU Selection",
                "config": SDKConfig(
                    force_cpu_scene_detection=False,
                    enable_smart_gpu_selection=True,
                    gpu_size_threshold_mb=5.0,
                    output_embeddings=False,
                    min_frames=3,
                    test_mode=True
                )
            },
            {
                "name": "GPU Preferred",
                "config": SDKConfig(
                    force_cpu_scene_detection=False,
                    enable_smart_gpu_selection=False,
                    output_embeddings=False,
                    min_frames=3,
                    test_mode=True
                )
            }
        ]
        
        for video_path in self.test_videos:
            video_size_mb = video_path.stat().st_size / (1024 * 1024)
            logger.info(f"Testing {video_path.name} ({video_size_mb:.1f} MB)...")
            
            for config_info in test_configs:
                result = self._process_single_video(
                    video_path, 
                    config_info["config"], 
                    config_info["name"]
                )
                results.append(result)
                
                # Brief pause between tests
                time.sleep(1)
        
        return results
    
    def _process_single_video(self, video_path: Path, config: SDKConfig, config_name: str) -> VideoProcessingResult:
        """Process a single video with given configuration"""
        video_size_mb = video_path.stat().st_size / (1024 * 1024)
        
        # Create output directory
        output_dir = Path(f"/tmp/test_output_{config_name.replace(' ', '_').lower()}_{video_path.stem}")
        output_dir.mkdir(parents=True, exist_ok=True)
        config.tmp_dir = output_dir
        config.frames_dir = output_dir / "frames"
        
        start_time = time.time()
        initial_cpu = psutil.cpu_percent()
        initial_memory = psutil.virtual_memory().percent
        
        try:
            # Initialize SDK
            sdk = OrianeExtractionSDK(config=config)
            
            # Process video
            result = sdk.process_video(video_path, output_dir)
            
            execution_time = time.time() - start_time
            final_cpu = psutil.cpu_percent()
            final_memory = psutil.virtual_memory().percent
            
            success = result.success if hasattr(result, 'success') else True
            frames_extracted = result.frames_extracted if hasattr(result, 'frames_extracted') else 0
            
            # Try to count frames from output directory
            if frames_extracted == 0:
                frame_files = list(output_dir.glob("**/*.jpg")) + list(output_dir.glob("**/*.png"))
                frames_extracted = len(frame_files)
            
            # Cleanup
            if config.cleanup_temp_files:
                try:
                    import shutil
                    shutil.rmtree(output_dir, ignore_errors=True)
                except:
                    pass
            
            return VideoProcessingResult(
                video_path=str(video_path),
                video_size_mb=video_size_mb,
                success=success,
                execution_time=execution_time,
                frames_extracted=frames_extracted,
                config_name=config_name,
                gpu_used=not config.force_cpu_scene_detection,
                cpu_usage=final_cpu - initial_cpu,
                memory_usage=final_memory - initial_memory
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            
            # Cleanup on error
            try:
                import shutil
                shutil.rmtree(output_dir, ignore_errors=True)
            except:
                pass
            
            return VideoProcessingResult(
                video_path=str(video_path),
                video_size_mb=video_size_mb,
                success=False,
                execution_time=execution_time,
                frames_extracted=0,
                config_name=config_name,
                error=str(e),
                gpu_used=not config.force_cpu_scene_detection
            )
    
    def run_configuration_tests(self) -> TestResult:
        """Test configuration loading and validation"""
        logger.info("Testing configuration...")
        start_time = time.time()
        
        try:
            details = {}
            
            # Test default configuration
            config = SDKConfig()
            details["default_config"] = config.to_dict()
            
            # Test environment variable loading
            test_env_vars = {
                "ORIANE_TMP_DIR": "/tmp/test_oriane",
                "ORIANE_MIN_FRAMES": "10",
                "ORIANE_BATCH_SIZE": "16",
                "ORIANE_FORCE_CPU_SCENE_DETECTION": "1"
            }
            
            # Set test environment variables
            for key, value in test_env_vars.items():
                os.environ[key] = value
            
            # Create config from environment
            env_config = SDKConfig()
            env_config._update_from_env()
            details["env_config"] = env_config.to_dict()
            
            # Clean up test environment variables
            for key in test_env_vars:
                del os.environ[key]
            
            # Test validation
            try:
                config.validate()
                details["validation_passed"] = True
            except Exception as e:
                details["validation_error"] = str(e)
                details["validation_passed"] = False
            
            execution_time = time.time() - start_time
            
            return TestResult(
                name="Configuration Tests",
                success=True,
                execution_time=execution_time,
                details=details
            )
            
        except Exception as e:
            return TestResult(
                name="Configuration Tests",
                success=False,
                execution_time=time.time() - start_time,
                details={"error": str(e), "traceback": traceback.format_exc()},
                error=str(e)
            )
    
    def run_all_tests(self) -> Dict[str, Any]:
        """Run all tests and return comprehensive results"""
        logger.info("Starting comprehensive test suite...")
        start_time = time.time()
        
        # Run different test categories
        logger.info("\n" + "="*50)
        logger.info("CONFIGURATION TESTS")
        logger.info("="*50)
        config_test = self.run_configuration_tests()
        self.test_results.append(config_test)
        
        logger.info("\n" + "="*50)
        logger.info("UNIT TESTS")
        logger.info("="*50)
        unit_test = self.run_unit_tests()
        self.test_results.append(unit_test)
        
        logger.info("\n" + "="*50)
        logger.info("VIDEO PROCESSING TESTS")
        logger.info("="*50)
        self.video_results = self.test_video_processing()
        
        total_time = time.time() - start_time
        
        # Compile comprehensive results
        results = {
            "system_info": self.system_info,
            "test_summary": {
                "total_execution_time": total_time,
                "total_tests": len(self.test_results),
                "passed_tests": sum(1 for t in self.test_results if t.success),
                "failed_tests": sum(1 for t in self.test_results if not t.success),
                "videos_processed": len(self.video_results),
                "successful_video_processing": sum(1 for v in self.video_results if v.success),
                "failed_video_processing": sum(1 for v in self.video_results if not v.success)
            },
            "test_results": [{
                "name": t.name,
                "success": t.success,
                "execution_time": t.execution_time,
                "details": t.details,
                "error": t.error
            } for t in self.test_results],
            "video_processing_results": [{
                "video_path": v.video_path,
                "video_size_mb": v.video_size_mb,
                "success": v.success,
                "execution_time": v.execution_time,
                "frames_extracted": v.frames_extracted,
                "config_name": v.config_name,
                "gpu_used": v.gpu_used,
                "cpu_usage": v.cpu_usage,
                "memory_usage": v.memory_usage,
                "error": v.error
            } for v in self.video_results]
        }
        
        return results
    
    def generate_reports(self, results: Dict[str, Any]):
        """Generate comprehensive JSON and Markdown reports"""
        
        # Generate JSON report
        json_path = Path(f"comprehensive_test_report_{self.timestamp}.json")
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Generate Markdown report
        md_path = Path(f"comprehensive_test_report_{self.timestamp}.md")
        with open(md_path, 'w') as f:
            self._write_markdown_report(f, results)
        
        logger.info(f"\n📊 Reports generated:")
        logger.info(f"   JSON: {json_path}")
        logger.info(f"   Markdown: {md_path}")
        
        return json_path, md_path
    
    def _write_markdown_report(self, f, results):
        """Write detailed markdown report"""
        f.write(f"# Comprehensive Test Report\n\n")
        f.write(f"**Generated:** {results['system_info']['timestamp']}\n\n")
        
        # System Information
        f.write("## System Information\n\n")
        sys_info = results['system_info']
        f.write(f"- **Platform:** {sys_info['platform']}\n")
        f.write(f"- **Python Version:** {sys_info['python_version']}\n")
        f.write(f"- **CPU Count:** {sys_info['cpu_count']}\n")
        f.write(f"- **Memory:** {sys_info['memory_total_gb']} GB\n")
        f.write(f"- **GPU Info:** {len(sys_info['gpu_info'])} GPU(s) detected\n")
        f.write(f"- **Test Videos:** {sys_info['test_videos_count']}\n\n")
        
        # Test Summary
        f.write("## Test Summary\n\n")
        summary = results['test_summary']
        f.write(f"- **Total Execution Time:** {summary['total_execution_time']:.2f} seconds\n")
        f.write(f"- **Unit Tests:** {summary['passed_tests']}/{summary['total_tests']} passed\n")
        f.write(f"- **Video Processing:** {summary['successful_video_processing']}/{summary['videos_processed']} successful\n\n")
        
        # Test Results
        f.write("## Test Results\n\n")
        for test in results['test_results']:
            status = "✅ PASS" if test['success'] else "❌ FAIL"
            f.write(f"### {test['name']} {status}\n\n")
            f.write(f"- **Execution Time:** {test['execution_time']:.2f}s\n")
            if test['error']:
                f.write(f"- **Error:** {test['error']}\n")
            f.write("\n")
        
        # Video Processing Results
        f.write("## Video Processing Results\n\n")
        
        # Performance Summary
        successful_videos = [v for v in results['video_processing_results'] if v['success']]
        if successful_videos:
            avg_time = sum(v['execution_time'] for v in successful_videos) / len(successful_videos)
            avg_frames = sum(v['frames_extracted'] for v in successful_videos) / len(successful_videos)
            f.write(f"### Performance Summary\n\n")
            f.write(f"- **Average Processing Time:** {avg_time:.2f}s\n")
            f.write(f"- **Average Frames Extracted:** {avg_frames:.1f}\n\n")
        
        # Detailed Results
        f.write("### Detailed Results\n\n")
        f.write("| Video | Size (MB) | Config | Status | Time (s) | Frames | GPU Used |\n")
        f.write("|-------|-----------|--------|--------|----------|--------|----------|\n")
        
        for video in results['video_processing_results']:
            video_name = Path(video['video_path']).name
            status = "✅" if video['success'] else "❌"
            gpu_used = "Yes" if video['gpu_used'] else "No"
            f.write(f"| {video_name} | {video['video_size_mb']:.1f} | {video['config_name']} | {status} | {video['execution_time']:.2f} | {video['frames_extracted']} | {gpu_used} |\n")
        
        # Errors
        failed_videos = [v for v in results['video_processing_results'] if not v['success']]
        if failed_videos:
            f.write("\n### Errors\n\n")
            for video in failed_videos:
                video_name = Path(video['video_path']).name
                f.write(f"**{video_name} ({video['config_name']}):** {video['error']}\n\n")


def main():
    """Main function to run comprehensive tests"""
    controller = ComprehensiveTestController()
    
    try:
        # Run all tests
        results = controller.run_all_tests()
        
        # Generate reports
        json_path, md_path = controller.generate_reports(results)
        
        # Print summary
        print("\n" + "="*60)
        print("COMPREHENSIVE TEST SUMMARY")
        print("="*60)
        
        summary = results['test_summary']
        print(f"📊 Total Tests: {summary['total_tests']}")
        print(f"✅ Passed: {summary['passed_tests']}")
        print(f"❌ Failed: {summary['failed_tests']}")
        print(f"🎬 Videos Processed: {summary['videos_processed']}")
        print(f"⏱️  Total Time: {summary['total_execution_time']:.2f}s")
        
        print(f"\n📋 Reports:")
        print(f"   JSON: {json_path}")
        print(f"   Markdown: {md_path}")
        
        # Exit with appropriate code
        failed_tests = summary['failed_tests'] + summary['failed_video_processing']
        sys.exit(0 if failed_tests == 0 else 1)
        
    except KeyboardInterrupt:
        print("\n⚠️  Tests interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Critical error: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

