"""
Production-ready tests for the full OrianeExtractionSDK pipeline.

This test suite provides comprehensive coverage for:
- Full video processing pipeline
- Frame extraction and processing
- Embedding generation and similarity
- Performance benchmarking
- Error handling
- Resource management
- Production scenarios
"""

import pytest
import json
import time
import shutil
from pathlib import Path
from typing import List, Dict, Any
import numpy as np

from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig
from oriane_extraction_sdk.exceptions import VideoProcessingError, EmbeddingError
from conftest import assert_processing_result_valid, assert_sdk_config_valid


@pytest.mark.integration
class TestFullPipelineProcessing:
    """Test complete video processing pipeline with real assets."""
    
    def test_single_video_complete_pipeline(self, sdk_instance, sample_video_path):
        """Test complete processing of a single video with all features enabled."""
        # Ensure output directory exists
        output_dir = Path("tests/.output/single_video")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Process video with all features enabled
        result = sdk_instance.process_video(
            video_path=sample_video_path,
            output_dir=output_dir
        )
        
        # Validate processing result
        assert_processing_result_valid(result, sample_video_path)
        
        if result.success:
            # Verify frame extraction
            assert result.frames_extracted > 0, "Should extract at least one frame"
            assert len(result.frames_paths) > 0, "Should have frame paths"
            
            # Verify all frame files exist
            for frame_path in result.frames_paths:
                assert frame_path.exists(), f"Frame file missing: {frame_path}"
                assert frame_path.stat().st_size > 0, f"Frame file empty: {frame_path}"
            
            # Verify deduplication (if enabled)
            if sdk_instance.config.dedup_enabled:
                assert result.frames_deduplicated <= result.frames_extracted
            
            # Verify embedding generation (if enabled)
            if sdk_instance.config.output_embeddings:
                assert result.embeddings_generated > 0
                assert hasattr(result, 'embeddings')
                assert len(result.embeddings) == len(result.frames_paths)
                
                # Verify embedding structure
                for embedding in result.embeddings:
                    assert isinstance(embedding, list)
                    assert len(embedding) > 0
                    assert all(isinstance(x, (int, float)) for x in embedding)
            
            # Verify metadata
            assert 'code' in result.metadata
            assert 'cropped' in result.metadata
            assert 'deduplicated' in result.metadata
            assert 'embeddings_generated' in result.metadata
            
            # Verify processing time is reasonable
            assert result.processing_time > 0
            assert result.processing_time < 300  # Should complete within 5 minutes
            
            self._log_test_result("Single video processing", result)
            
        else:
            pytest.fail(f"Video processing failed: {result.error}")
    
    def test_batch_video_processing(self, sdk_instance, multiple_video_paths):
        """Test batch processing of multiple videos."""
        # Filter existing videos
        existing_videos = [v for v in multiple_video_paths if v.exists()]
        if len(existing_videos) < 2:
            pytest.skip("Need at least 2 videos for batch processing")
        
        # Use first 3 videos for testing
        test_videos = existing_videos[:3]
        
        # Prepare output directory
        output_dir = Path("tests/.output/batch_videos")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Process videos in batch
        start_time = time.time()
        results = sdk_instance.process_videos(test_videos, output_dir=output_dir)
        batch_time = time.time() - start_time
        
        # Validate results
        assert len(results) == len(test_videos)
        
        successful_results = [r for r in results if r.success]
        failed_results = [r for r in results if not r.success]
        
        # At least some videos should succeed
        assert len(successful_results) > 0, "At least one video should process successfully"
        
        # Validate each result
        for result, video_path in zip(results, test_videos):
            assert_processing_result_valid(result, video_path)
        
        # Calculate batch processing efficiency
        total_processing_time = sum(r.processing_time for r in results)
        efficiency = total_processing_time / batch_time if batch_time > 0 else 0
        
        print(f"✅ Batch processing completed:")
        print(f"   Total videos: {len(test_videos)}")
        print(f"   Successful: {len(successful_results)}")
        print(f"   Failed: {len(failed_results)}")
        print(f"   Batch time: {batch_time:.2f}s")
        print(f"   Total processing time: {total_processing_time:.2f}s")
        print(f"   Efficiency: {efficiency:.2f}x")
        
        # Verify output files exist
        for result in successful_results:
            assert len(result.frames_paths) > 0
            for frame_path in result.frames_paths:
                assert frame_path.exists()
    
    def test_frame_extraction_only(self, sdk_instance, sample_video_path):
        """Test frame extraction without full pipeline."""
        output_dir = Path("tests/.output/frames_only")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract frames only
        frame_paths = sdk_instance.extract_frames_only(
            video_path=sample_video_path,
            output_dir=output_dir
        )
        
        # Validate results
        assert isinstance(frame_paths, list)
        assert len(frame_paths) > 0, "Should extract at least one frame"
        
        # Verify all frame files exist and are valid
        for frame_path in frame_paths:
            assert isinstance(frame_path, Path)
            assert frame_path.exists(), f"Frame file missing: {frame_path}"
            assert frame_path.suffix.lower() in ['.png', '.jpg', '.jpeg']
            assert frame_path.stat().st_size > 0, f"Frame file empty: {frame_path}"
        
        print(f"✅ Frame extraction: {len(frame_paths)} frames from {sample_video_path.name}")
        print(f"   Output directory: {output_dir}")
        print(f"   First frame: {frame_paths[0].name}")
        print(f"   Last frame: {frame_paths[-1].name}")
    
    def test_embedding_generation_and_similarity(self, sdk_instance, sample_video_path):
        """Test embedding generation and similarity computation."""
        output_dir = Path("tests/.output/embeddings")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract frames first
        frame_paths = sdk_instance.extract_frames_only(
            video_path=sample_video_path,
            output_dir=output_dir
        )
        
        # Limit to first 10 frames for testing
        test_frames = frame_paths[:10]
        
        # Generate embeddings
        embeddings = sdk_instance.get_frame_embeddings(test_frames)
        
        # Validate embeddings
        assert isinstance(embeddings, list)
        assert len(embeddings) == len(test_frames)
        
        for i, embedding in enumerate(embeddings):
            assert isinstance(embedding, list)
            assert len(embedding) > 0, f"Embedding {i} is empty"
            assert all(isinstance(x, (int, float)) for x in embedding)
        
        # Test similarity computation
        if len(embeddings) >= 2:
            # Test similarity between different embeddings
            similarity = sdk_instance.compute_similarity(embeddings[0], embeddings[1])
            assert isinstance(similarity, (int, float))
            assert -1.0 <= similarity <= 1.0
            
            # Test self-similarity (should be 1.0)
            self_similarity = sdk_instance.compute_similarity(embeddings[0], embeddings[0])
            assert abs(self_similarity - 1.0) < 0.001
            
            print(f"✅ Embedding generation and similarity:")
            print(f"   Embeddings generated: {len(embeddings)}")
            print(f"   Embedding dimension: {len(embeddings[0])}")
            print(f"   Cross-similarity: {similarity:.4f}")
            print(f"   Self-similarity: {self_similarity:.4f}")
        
        # Test similar frame search
        if len(embeddings) >= 3:
            query_embedding = embeddings[0]
            frame_embeddings = embeddings[1:]
            
            similar_frames = sdk_instance.search_similar_frames(
                query_embedding, frame_embeddings, top_k=3
            )
            
            assert isinstance(similar_frames, list)
            assert len(similar_frames) <= 3
            assert len(similar_frames) <= len(frame_embeddings)
            
            for frame_idx, similarity in similar_frames:
                assert isinstance(frame_idx, int)
                assert 0 <= frame_idx < len(frame_embeddings)
                assert isinstance(similarity, (int, float))
                assert -1.0 <= similarity <= 1.0
            
            print(f"   Similar frames found: {len(similar_frames)}")
            for i, (frame_idx, sim) in enumerate(similar_frames):
                print(f"     #{i+1}: Frame {frame_idx} (similarity: {sim:.4f})")
    
    def test_text_encoding_and_search(self, sdk_instance):
        """Test text encoding and cross-modal search."""
        # Test text queries
        test_queries = [
            "red car driving",
            "blue sky with clouds",
            "person walking in street",
            "green trees in park",
            "building architecture",
            "sunset over water"
        ]
        
        # Generate text embeddings
        text_embeddings = sdk_instance.encode_text(test_queries)
        
        # Validate text embeddings
        assert isinstance(text_embeddings, list)
        assert len(text_embeddings) == len(test_queries)
        
        for i, embedding in enumerate(text_embeddings):
            assert isinstance(embedding, list)
            assert len(embedding) > 0, f"Text embedding {i} is empty"
            assert all(isinstance(x, (int, float)) for x in embedding)
        
        # Test cross-modal similarity (if we have frame embeddings)
        if len(text_embeddings) >= 2:
            # Test text-text similarity
            text_similarity = sdk_instance.compute_similarity(
                text_embeddings[0], text_embeddings[1]
            )
            assert isinstance(text_similarity, (int, float))
            assert -1.0 <= text_similarity <= 1.0
            
            print(f"✅ Text encoding:")
            print(f"   Text embeddings generated: {len(text_embeddings)}")
            print(f"   Embedding dimension: {len(text_embeddings[0])}")
            print(f"   Sample text-text similarity: {text_similarity:.4f}")
            
            # Print sample queries
            for i, query in enumerate(test_queries[:3]):
                print(f"   Query {i+1}: '{query}'")
    
    def test_result_serialization_and_persistence(self, sdk_instance, sample_video_path):
        """Test result serialization and saving capabilities."""
        output_dir = Path("tests/.output/serialization")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Process video
        result = sdk_instance.process_video(
            video_path=sample_video_path,
            output_dir=output_dir
        )
        
        if result.success:
            # Test to_dict method
            result_dict = result.to_dict()
            assert isinstance(result_dict, dict)
            
            # Validate dictionary structure
            expected_keys = [
                "video_path", "success", "error", "frames_extracted",
                "frames_deduplicated", "embeddings_generated",
                "processing_time", "frames_paths", "metadata"
            ]
            for key in expected_keys:
                assert key in result_dict, f"Missing key in result dict: {key}"
            
            # Save result as JSON
            result_file = output_dir / "result.json"
            with open(result_file, 'w') as f:
                json.dump(result_dict, f, indent=2)
            
            assert result_file.exists()
            
            # Load and validate saved result
            with open(result_file, 'r') as f:
                loaded_result = json.load(f)
            
            assert loaded_result["video_path"] == str(sample_video_path)
            assert loaded_result["success"] == True
            assert loaded_result["frames_extracted"] > 0
            
            # Test save_embeddings method
            if hasattr(result, 'embeddings') and result.embeddings:
                embeddings_file = output_dir / "embeddings.json"
                result.save_embeddings(embeddings_file)
                
                assert embeddings_file.exists()
                
                # Validate saved embeddings
                with open(embeddings_file, 'r') as f:
                    saved_data = json.load(f)
                
                assert "video_path" in saved_data
                assert "frames" in saved_data
                assert "metadata" in saved_data
                assert len(saved_data["frames"]) == len(result.frames_paths)
                
                print(f"✅ Result serialization:")
                print(f"   Result saved to: {result_file}")
                print(f"   Embeddings saved to: {embeddings_file}")
    
    def _log_test_result(self, test_name: str, result):
        """Log test result details."""
        print(f"✅ {test_name}:")
        print(f"   Video: {result.video_path.name}")
        print(f"   Frames extracted: {result.frames_extracted}")
        print(f"   Frames deduplicated: {result.frames_deduplicated}")
        print(f"   Embeddings generated: {result.embeddings_generated}")
        print(f"   Processing time: {result.processing_time:.2f}s")
        print(f"   Success: {result.success}")


@pytest.mark.integration
class TestPerformanceAndOptimization:
    """Test performance characteristics and optimization."""
    
    def test_processing_performance_benchmarks(self, sdk_instance, sample_video_path):
        """Benchmark processing performance."""
        output_dir = Path("tests/.output/performance")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Run multiple processing iterations
        iterations = 3
        times = []
        
        for i in range(iterations):
            start_time = time.time()
            result = sdk_instance.process_video(
                video_path=sample_video_path,
                output_dir=output_dir / f"iter_{i}"
            )
            end_time = time.time()
            
            if result.success:
                times.append(end_time - start_time)
        
        if times:
            avg_time = sum(times) / len(times)
            min_time = min(times)
            max_time = max(times)
            
            print(f"✅ Performance benchmarks (n={len(times)}):")
            print(f"   Average time: {avg_time:.2f}s")
            print(f"   Min time: {min_time:.2f}s")
            print(f"   Max time: {max_time:.2f}s")
            print(f"   Variance: {max_time - min_time:.2f}s")
            
            # Performance should be consistent
            assert max_time - min_time < avg_time * 0.5, "Performance variance too high"
    
    def test_memory_usage_monitoring(self, sdk_instance, sample_video_path):
        """Monitor memory usage during processing."""
        try:
            import psutil
            import os
        except ImportError:
            pytest.skip("psutil not available for memory monitoring")
        
        output_dir = Path("tests/.output/memory_test")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Process video
        result = sdk_instance.process_video(
            video_path=sample_video_path,
            output_dir=output_dir
        )
        
        peak_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = peak_memory - initial_memory
        
        print(f"✅ Memory usage monitoring:")
        print(f"   Initial memory: {initial_memory:.2f} MB")
        print(f"   Peak memory: {peak_memory:.2f} MB")
        print(f"   Memory increase: {memory_increase:.2f} MB")
        
        # Memory increase should be reasonable (less than 2GB)
        assert memory_increase < 2048, f"Memory increase too high: {memory_increase:.2f} MB"
    
    def test_concurrent_processing_efficiency(self, sdk_instance, multiple_video_paths):
        """Test concurrent processing efficiency."""
        existing_videos = [v for v in multiple_video_paths if v.exists()]
        if len(existing_videos) < 2:
            pytest.skip("Need at least 2 videos for concurrent processing")
        
        test_videos = existing_videos[:2]
        output_dir = Path("tests/.output/concurrent")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Test sequential processing
        start_time = time.time()
        results_seq = []
        for video in test_videos:
            result = sdk_instance.process_video(video, output_dir / "sequential")
            results_seq.append(result)
        sequential_time = time.time() - start_time
        
        # Test concurrent processing
        start_time = time.time()
        results_conc = sdk_instance.process_videos(
            test_videos, 
            output_dir=output_dir / "concurrent",
            max_workers=2
        )
        concurrent_time = time.time() - start_time
        
        # Validate results
        assert len(results_seq) == len(test_videos)
        assert len(results_conc) == len(test_videos)
        
        # Concurrent should be faster or at least not significantly slower
        speedup = sequential_time / concurrent_time if concurrent_time > 0 else 0
        
        print(f"✅ Concurrent processing efficiency:")
        print(f"   Sequential time: {sequential_time:.2f}s")
        print(f"   Concurrent time: {concurrent_time:.2f}s")
        print(f"   Speedup: {speedup:.2f}x")
        
        # Concurrent processing should provide some benefit
        assert concurrent_time <= sequential_time * 1.2, "Concurrent processing too slow"


@pytest.mark.integration
class TestErrorHandlingAndEdgeCases:
    """Test error handling and edge cases."""
    
    def test_invalid_video_file_handling(self, sdk_instance):
        """Test handling of invalid video files."""
        output_dir = Path("tests/.output/error_handling")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Test non-existent file
        result = sdk_instance.process_video(
            "nonexistent_video.mp4", 
            output_dir=output_dir
        )
        
        assert result.success == False
        assert result.error is not None
        assert "not found" in result.error.lower() or "no such file" in result.error.lower()
        
        print(f"✅ Non-existent file error: {result.error}")
    
    def test_corrupted_video_handling(self, sdk_instance):
        """Test handling of corrupted video files."""
        output_dir = Path("tests/.output/corrupted")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create a fake video file
        fake_video = output_dir / "fake_video.mp4"
        fake_video.write_text("This is not a video file")
        
        result = sdk_instance.process_video(fake_video, output_dir=output_dir)
        
        assert result.success == False
        assert result.error is not None
        
        print(f"✅ Corrupted video error: {result.error}")
    
    def test_permission_and_access_errors(self, sdk_instance, sample_video_path):
        """Test handling of permission and access errors."""
        # Try to write to an invalid directory
        invalid_output_dir = Path("/root/invalid_directory_12345")
        
        result = sdk_instance.process_video(
            sample_video_path, 
            output_dir=invalid_output_dir
        )
        
        # Should either fail gracefully or succeed with fallback
        if not result.success:
            assert result.error is not None
            print(f"✅ Permission error handled: {result.error}")
        else:
            print(f"✅ Permission error handled with fallback")
    
    def test_empty_video_list_handling(self, sdk_instance):
        """Test handling of empty video list."""
        output_dir = Path("tests/.output/empty_list")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = sdk_instance.process_videos([], output_dir=output_dir)
        
        assert isinstance(results, list)
        assert len(results) == 0
        
        print(f"✅ Empty video list handled correctly")
    
    def test_mixed_valid_invalid_videos(self, sdk_instance, sample_video_path):
        """Test handling of mixed valid and invalid videos."""
        output_dir = Path("tests/.output/mixed_videos")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create list with valid and invalid videos
        video_list = [
            sample_video_path,  # Valid
            "nonexistent_video.mp4",  # Invalid
            sample_video_path,  # Valid again
        ]
        
        results = sdk_instance.process_videos(video_list, output_dir=output_dir)
        
        assert len(results) == 3
        
        # First and third should succeed, second should fail
        assert results[0].success == True
        assert results[1].success == False
        assert results[2].success == True
        
        print(f"✅ Mixed valid/invalid videos handled correctly")
        print(f"   Valid results: {sum(1 for r in results if r.success)}")
        print(f"   Invalid results: {sum(1 for r in results if not r.success)}")


@pytest.mark.integration
class TestConfigurationScenarios:
    """Test various configuration scenarios."""
    
    def test_minimal_configuration(self, sample_video_path):
        """Test processing with minimal configuration."""
        output_dir = Path("tests/.output/minimal_config")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        config = SDKConfig(
            crop_enabled=False,
            dedup_enabled=False,
            output_embeddings=False,
            batch_size=2,
            max_workers=1,
            frames_dir=output_dir / "frames",
            tmp_dir=output_dir / "tmp",
            test_mode=True
        )
        
        sdk = OrianeExtractionSDK(config=config)
        result = sdk.process_video(sample_video_path, output_dir=output_dir)
        
        if result.success:
            assert result.frames_extracted > 0
            assert result.frames_deduplicated == result.frames_extracted  # No dedup
            assert result.embeddings_generated == 0  # No embeddings
            
            print(f"✅ Minimal configuration test passed")
            print(f"   Frames extracted: {result.frames_extracted}")
            print(f"   Processing time: {result.processing_time:.2f}s")
    
    def test_high_performance_configuration(self, sample_video_path):
        """Test high-performance configuration."""
        output_dir = Path("tests/.output/high_perf")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        config = SDKConfig(
            batch_size=16,
            max_workers=4,
            crop_enabled=True,
            dedup_enabled=True,
            output_embeddings=True,
            frames_dir=output_dir / "frames",
            tmp_dir=output_dir / "tmp",
            test_mode=True
        )
        
        sdk = OrianeExtractionSDK(config=config)
        result = sdk.process_video(sample_video_path, output_dir=output_dir)
        
        if result.success:
            print(f"✅ High-performance configuration test passed")
            print(f"   Config batch size: {config.batch_size}")
            print(f"   Config max workers: {config.max_workers}")
            print(f"   Processing time: {result.processing_time:.2f}s")
    
    def test_dynamic_configuration_updates(self, sdk_instance):
        """Test dynamic configuration updates."""
        # Get initial configuration
        initial_config = sdk_instance.get_config()
        initial_batch_size = initial_config.batch_size
        
        # Update configuration
        sdk_instance.update_config(batch_size=8, max_workers=2)
        
        # Verify updates
        updated_config = sdk_instance.get_config()
        assert updated_config.batch_size == 8
        assert updated_config.max_workers == 2
        
        print(f"✅ Dynamic configuration updates:")
        print(f"   Initial batch size: {initial_batch_size}")
        print(f"   Updated batch size: {updated_config.batch_size}")
        print(f"   Updated max workers: {updated_config.max_workers}")


@pytest.mark.integration
class TestResourceManagement:
    """Test resource management and cleanup."""
    
    def test_temporary_file_cleanup(self, sdk_instance, sample_video_path):
        """Test temporary file cleanup."""
        output_dir = Path("tests/.output/cleanup_test")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Process video
        result = sdk_instance.process_video(sample_video_path, output_dir=output_dir)
        
        # Check temp directory exists
        temp_dir = sdk_instance.config.tmp_dir
        if temp_dir.exists():
            initial_files = list(temp_dir.rglob("*"))
            initial_count = len(initial_files)
            
            # Run cleanup
            sdk_instance.cleanup_temp_files()
            
            # Check cleanup effectiveness
            if temp_dir.exists():
                remaining_files = list(temp_dir.rglob("*"))
                remaining_count = len(remaining_files)
                
                print(f"✅ Temporary file cleanup:")
                print(f"   Initial files: {initial_count}")
                print(f"   Remaining files: {remaining_count}")
                print(f"   Cleanup effectiveness: {((initial_count - remaining_count) / max(initial_count, 1)) * 100:.1f}%")
            else:
                print(f"✅ Temporary file cleanup: Directory removed completely")
    
    def test_processing_statistics(self, sdk_instance):
        """Test processing statistics retrieval."""
        stats = sdk_instance.get_processing_stats()
        
        # Validate stats structure
        assert isinstance(stats, dict)
        assert "config" in stats
        assert "gpu_available" in stats
        assert "model_info" in stats
        
        # Validate config in stats
        assert isinstance(stats["config"], dict)
        assert "batch_size" in stats["config"]
        assert "max_workers" in stats["config"]
        
        # Validate GPU info
        assert isinstance(stats["gpu_available"], bool)
        
        print(f"✅ Processing statistics:")
        print(f"   GPU available: {stats['gpu_available']}")
        print(f"   Model info: {stats.get('model_info', 'N/A')}")
        print(f"   Batch size: {stats['config']['batch_size']}")
        print(f"   Max workers: {stats['config']['max_workers']}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
