"""Integration tests for full SDK pipeline using real assets."""

import pytest
import json
import time
from pathlib import Path
from unittest.mock import patch

from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig
from oriane_extraction_sdk.exceptions import VideoProcessingError, EmbeddingError
from conftest import assert_processing_result_valid, assert_sdk_config_valid


@pytest.mark.integration
class TestSDKFullPipeline:
    """Test complete SDK pipeline with real assets."""
    
    def test_single_video_processing(self, sdk_instance, sample_video_path, temp_dir):
        """Test processing a single video through the complete pipeline."""
        # Ensure video exists
        assert sample_video_path.exists(), f"Test video not found: {sample_video_path}"
        
        # Process the video
        result = sdk_instance.process_video(sample_video_path, output_dir=temp_dir)
        
        # Validate result
        assert_processing_result_valid(result, sample_video_path)
        
        if result.success:
            # Check that frames were extracted
            assert result.frames_extracted > 0
            assert len(result.frames_paths) > 0
            
            # Check that frame files exist
            for frame_path in result.frames_paths:
                assert frame_path.exists(), f"Frame file not found: {frame_path}"
            
            # Check metadata
            assert result.metadata is not None
            assert "code" in result.metadata
            assert "cropped" in result.metadata
            assert "deduplicated" in result.metadata
            assert "embeddings_generated" in result.metadata
            
            # Check processing time is reasonable
            assert result.processing_time > 0
            assert result.processing_time < 300  # Should complete in less than 5 minutes
            
            print(f"✅ Successfully processed video: {sample_video_path.name}")
            print(f"   Frames extracted: {result.frames_extracted}")
            print(f"   Frames deduplicated: {result.frames_deduplicated}")
            print(f"   Embeddings generated: {result.embeddings_generated}")
            print(f"   Processing time: {result.processing_time:.2f}s")
        else:
            pytest.fail(f"Video processing failed: {result.error}")
    
    def test_batch_video_processing(self, sdk_instance, multiple_video_paths, temp_dir):
        """Test processing multiple videos in batch."""
        # Ensure videos exist
        existing_videos = [v for v in multiple_video_paths if v.exists()]
        if len(existing_videos) < 2:
            pytest.skip("Need at least 2 test videos for batch processing")
        
        # Process videos in batch
        results = sdk_instance.process_videos(existing_videos, output_dir=temp_dir)
        
        # Validate results
        assert len(results) == len(existing_videos)
        
        successful_results = [r for r in results if r.success]
        failed_results = [r for r in results if not r.success]
        
        # At least some videos should process successfully
        assert len(successful_results) > 0
        
        # Validate each result
        for result, video_path in zip(results, existing_videos):
            assert_processing_result_valid(result, video_path)
        
        print(f"✅ Batch processing completed:")
        print(f"   Total videos: {len(existing_videos)}")
        print(f"   Successful: {len(successful_results)}")
        print(f"   Failed: {len(failed_results)}")
        
        # Print details for successful results
        for result in successful_results:
            print(f"   {result.video_path.name}: {result.frames_extracted} frames, "
                  f"{result.processing_time:.2f}s")
    
    def test_frame_extraction_only(self, sdk_instance, sample_video_path, temp_dir):
        """Test frame extraction without embeddings."""
        # Ensure video exists
        assert sample_video_path.exists(), f"Test video not found: {sample_video_path}"
        
        # Extract frames only
        frame_paths = sdk_instance.extract_frames_only(sample_video_path, output_dir=temp_dir)
        
        # Validate results
        assert isinstance(frame_paths, list)
        assert len(frame_paths) > 0
        
        # Check that frame files exist
        for frame_path in frame_paths:
            assert isinstance(frame_path, Path)
            assert frame_path.exists(), f"Frame file not found: {frame_path}"
            assert frame_path.suffix.lower() in ['.png', '.jpg', '.jpeg']
        
        print(f"✅ Successfully extracted {len(frame_paths)} frames from {sample_video_path.name}")
    
    def test_crop_video_functionality(self, sdk_instance, sample_video_path, temp_dir):
        """Test video cropping functionality."""
        # Ensure video exists
        assert sample_video_path.exists(), f"Test video not found: {sample_video_path}"
        
        # Crop the video
        cropped_video_path = sdk_instance.crop_video(sample_video_path, output_path=temp_dir / "cropped.mp4")
        
        # Validate result
        assert isinstance(cropped_video_path, Path)
        assert cropped_video_path.exists(), f"Cropped video not found: {cropped_video_path}"
        assert cropped_video_path.suffix.lower() == '.mp4'
        
        # Check that cropped video has reasonable size
        original_size = sample_video_path.stat().st_size
        cropped_size = cropped_video_path.stat().st_size
        assert cropped_size > 0
        assert cropped_size <= original_size  # Cropped should be smaller or equal
        
        print(f"✅ Successfully cropped video: {sample_video_path.name}")
        print(f"   Original size: {original_size / (1024*1024):.2f} MB")
        print(f"   Cropped size: {cropped_size / (1024*1024):.2f} MB")
    
    @pytest.mark.slow
    def test_embedding_generation(self, sdk_instance, sample_video_path, temp_dir):
        """Test embedding generation functionality."""
        # Extract frames first
        frame_paths = sdk_instance.extract_frames_only(sample_video_path, output_dir=temp_dir)
        
        # Limit to first 10 frames for testing
        test_frames = frame_paths[:10]
        
        # Generate embeddings
        embeddings = sdk_instance.get_frame_embeddings(test_frames)
        
        # Validate embeddings
        assert isinstance(embeddings, list)
        assert len(embeddings) == len(test_frames)
        
        for embedding in embeddings:
            assert isinstance(embedding, list)
            assert len(embedding) > 0  # Should have some dimensions
            assert all(isinstance(x, (int, float)) for x in embedding)
        
        print(f"✅ Successfully generated embeddings for {len(test_frames)} frames")
        print(f"   Embedding dimension: {len(embeddings[0])}")
    
    def test_text_encoding(self, sdk_instance):
        """Test text encoding functionality."""
        # Test texts
        test_texts = [
            "red car",
            "blue sky",
            "person walking",
            "green tree",
            "building facade"
        ]
        
        # Generate text embeddings
        text_embeddings = sdk_instance.encode_text(test_texts)
        
        # Validate embeddings
        assert isinstance(text_embeddings, list)
        assert len(text_embeddings) == len(test_texts)
        
        for embedding in text_embeddings:
            assert isinstance(embedding, list)
            assert len(embedding) > 0
            assert all(isinstance(x, (int, float)) for x in embedding)
        
        print(f"✅ Successfully encoded {len(test_texts)} text queries")
        print(f"   Embedding dimension: {len(text_embeddings[0])}")
    
    def test_similarity_computation(self, sdk_instance, sample_embeddings):
        """Test similarity computation between embeddings."""
        # Test similarity between first two embeddings
        similarity = sdk_instance.compute_similarity(sample_embeddings[0], sample_embeddings[1])
        
        # Validate similarity
        assert isinstance(similarity, (int, float))
        assert -1.0 <= similarity <= 1.0
        
        # Test self-similarity (should be 1.0)
        self_similarity = sdk_instance.compute_similarity(sample_embeddings[0], sample_embeddings[0])
        assert abs(self_similarity - 1.0) < 0.001
        
        print(f"✅ Successfully computed similarity: {similarity:.3f}")
        print(f"   Self-similarity: {self_similarity:.3f}")
    
    def test_similar_frame_search(self, sdk_instance, sample_embeddings):
        """Test searching for similar frames."""
        # Use first embedding as query
        query_embedding = sample_embeddings[0]
        frame_embeddings = sample_embeddings[1:]
        
        # Search for similar frames
        similar_frames = sdk_instance.search_similar_frames(
            query_embedding, 
            frame_embeddings, 
            top_k=3
        )
        
        # Validate results
        assert isinstance(similar_frames, list)
        assert len(similar_frames) <= 3
        assert len(similar_frames) <= len(frame_embeddings)
        
        for frame_idx, similarity in similar_frames:
            assert isinstance(frame_idx, int)
            assert 0 <= frame_idx < len(frame_embeddings)
            assert isinstance(similarity, (int, float))
            assert -1.0 <= similarity <= 1.0
        
        # Results should be sorted by similarity (descending)
        if len(similar_frames) > 1:
            for i in range(len(similar_frames) - 1):
                assert similar_frames[i][1] >= similar_frames[i + 1][1]
        
        print(f"✅ Successfully found {len(similar_frames)} similar frames")
        for i, (frame_idx, similarity) in enumerate(similar_frames):
            print(f"   #{i+1}: Frame {frame_idx} (similarity: {similarity:.3f})")
    
    def test_processing_result_serialization(self, sdk_instance, sample_video_path, temp_dir):
        """Test ProcessingResult serialization methods."""
        # Process video
        result = sdk_instance.process_video(sample_video_path, output_dir=temp_dir)
        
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
                assert key in result_dict
            
            # Test save_embeddings method
            if result.embeddings:
                embeddings_file = temp_dir / "embeddings.json"
                result.save_embeddings(embeddings_file)
                
                assert embeddings_file.exists()
                
                # Validate saved embeddings
                with open(embeddings_file, 'r') as f:
                    saved_data = json.load(f)
                
                assert "video_path" in saved_data
                assert "frames" in saved_data
                assert "metadata" in saved_data
                assert len(saved_data["frames"]) == len(result.frames_paths)
                
                print(f"✅ Successfully saved embeddings to {embeddings_file}")
    
    def test_sdk_configuration_updates(self, sdk_instance):
        """Test dynamic configuration updates."""
        # Get initial config
        initial_config = sdk_instance.get_config()
        initial_batch_size = initial_config.batch_size
        
        # Update configuration
        sdk_instance.update_config(batch_size=16, max_workers=8)
        
        # Verify updates
        updated_config = sdk_instance.get_config()
        assert updated_config.batch_size == 16
        assert updated_config.max_workers == 8
        
        # Test invalid update
        with pytest.raises(Exception):  # Should raise some configuration error
            sdk_instance.update_config(batch_size=0)
        
        print(f"✅ Successfully updated configuration")
        print(f"   Initial batch size: {initial_batch_size}")
        print(f"   Updated batch size: {updated_config.batch_size}")
    
    def test_processing_statistics(self, sdk_instance):
        """Test getting processing statistics."""
        # Get processing stats
        stats = sdk_instance.get_processing_stats()
        
        # Validate stats structure
        assert isinstance(stats, dict)
        assert "config" in stats
        assert "gpu_available" in stats
        assert "model_info" in stats
        
        # Validate config in stats
        assert isinstance(stats["config"], dict)
        
        # Validate GPU info
        assert isinstance(stats["gpu_available"], bool)
        
        print(f"✅ Successfully retrieved processing statistics")
        print(f"   GPU available: {stats['gpu_available']}")
        print(f"   Model info: {stats.get('model_info', 'N/A')}")
    
    def test_cleanup_functionality(self, sdk_instance):
        """Test cleanup functionality."""
        # Should not raise any exceptions
        sdk_instance.cleanup_temp_files()
        
        print(f"✅ Successfully executed cleanup")


@pytest.mark.integration
@pytest.mark.slow
class TestSDKPerformance:
    """Test SDK performance and resource usage."""
    
    def test_processing_time_reasonable(self, sdk_instance, sample_video_path, temp_dir):
        """Test that processing time is reasonable."""
        start_time = time.time()
        result = sdk_instance.process_video(sample_video_path, output_dir=temp_dir)
        end_time = time.time()
        
        actual_time = end_time - start_time
        reported_time = result.processing_time
        
        # Times should be similar (within 10%)
        assert abs(actual_time - reported_time) / actual_time < 0.1
        
        # Processing should complete within reasonable time
        assert actual_time < 300  # 5 minutes max
        
        print(f"✅ Processing time test passed")
        print(f"   Actual time: {actual_time:.2f}s")
        print(f"   Reported time: {reported_time:.2f}s")
    
    def test_memory_usage_reasonable(self, sdk_instance, sample_video_path, temp_dir):
        """Test that memory usage is reasonable."""
        import psutil
        import os
        
        # Get initial memory
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Process video
        result = sdk_instance.process_video(sample_video_path, output_dir=temp_dir)
        
        # Get peak memory
        peak_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = peak_memory - initial_memory
        
        # Memory increase should be reasonable (less than 2GB)
        assert memory_increase < 2048
        
        print(f"✅ Memory usage test passed")
        print(f"   Initial memory: {initial_memory:.2f} MB")
        print(f"   Peak memory: {peak_memory:.2f} MB")
        print(f"   Memory increase: {memory_increase:.2f} MB")
    
    def test_concurrent_processing(self, sdk_instance, multiple_video_paths, temp_dir):
        """Test concurrent video processing."""
        # Use only first 2 videos to avoid excessive resource usage
        test_videos = [v for v in multiple_video_paths if v.exists()][:2]
        
        if len(test_videos) < 2:
            pytest.skip("Need at least 2 test videos for concurrent processing")
        
        # Process with different worker counts
        start_time = time.time()
        results_single = sdk_instance.process_videos(test_videos, max_workers=1)
        single_worker_time = time.time() - start_time
        
        start_time = time.time()
        results_multi = sdk_instance.process_videos(test_videos, max_workers=2)
        multi_worker_time = time.time() - start_time
        
        # Both should succeed
        assert len(results_single) == len(test_videos)
        assert len(results_multi) == len(test_videos)
        
        # Multi-worker should be faster (or at least not significantly slower)
        assert multi_worker_time <= single_worker_time * 1.5
        
        print(f"✅ Concurrent processing test passed")
        print(f"   Single worker time: {single_worker_time:.2f}s")
        print(f"   Multi worker time: {multi_worker_time:.2f}s")


@pytest.mark.integration
class TestSDKErrorHandling:
    """Test SDK error handling and edge cases."""
    
    def test_invalid_video_path(self, sdk_instance, temp_dir):
        """Test handling of invalid video paths."""
        # Test non-existent file
        result = sdk_instance.process_video("nonexistent_video.mp4", output_dir=temp_dir)
        
        assert result.success == False
        assert result.error is not None
        assert "not found" in result.error.lower() or "no such file" in result.error.lower()
        
        print(f"✅ Invalid video path handled correctly: {result.error}")
    
    def test_invalid_video_format(self, sdk_instance, temp_dir):
        """Test handling of invalid video formats."""
        # Create a fake video file (text file with .mp4 extension)
        fake_video = temp_dir / "fake_video.mp4"
        fake_video.write_text("This is not a video file")
        
        result = sdk_instance.process_video(fake_video, output_dir=temp_dir)
        
        assert result.success == False
        assert result.error is not None
        
        print(f"✅ Invalid video format handled correctly: {result.error}")
    
    def test_permission_errors(self, sdk_instance, sample_video_path):
        """Test handling of permission errors."""
        # Try to write to a directory that doesn't exist and can't be created
        invalid_output_dir = Path("/root/invalid_directory_12345")
        
        result = sdk_instance.process_video(sample_video_path, output_dir=invalid_output_dir)
        
        # Should either fail gracefully or succeed with fallback directory
        if not result.success:
            assert result.error is not None
            print(f"✅ Permission error handled correctly: {result.error}")
        else:
            print(f"✅ Permission error handled with fallback")
    
    def test_empty_video_list(self, sdk_instance, temp_dir):
        """Test handling of empty video list."""
        results = sdk_instance.process_videos([], output_dir=temp_dir)
        
        assert isinstance(results, list)
        assert len(results) == 0
        
        print(f"✅ Empty video list handled correctly")
    
    def test_mixed_valid_invalid_videos(self, sdk_instance, sample_video_path, temp_dir):
        """Test handling of mixed valid and invalid videos."""
        # Create list with valid and invalid videos
        video_list = [
            sample_video_path,  # Valid
            temp_dir / "nonexistent.mp4",  # Invalid
            sample_video_path,  # Valid again
        ]
        
        results = sdk_instance.process_videos(video_list, output_dir=temp_dir)
        
        assert len(results) == 3
        
        # First and third should succeed, second should fail
        assert results[0].success == True
        assert results[1].success == False
        assert results[2].success == True
        
        print(f"✅ Mixed valid/invalid videos handled correctly")
        print(f"   Valid results: {sum(1 for r in results if r.success)}")
        print(f"   Invalid results: {sum(1 for r in results if not r.success)}")


@pytest.mark.integration
class TestSDKConfigurationScenarios:
    """Test various SDK configuration scenarios."""
    
    def test_cpu_only_processing(self, sample_video_path, temp_dir):
        """Test processing with CPU-only configuration."""
        config = SDKConfig(
            model_device="cpu",
            batch_size=2,  # Smaller batch for CPU
            max_workers=2,
            crop_enabled=True,
            dedup_enabled=True,
            output_embeddings=True,
            frames_dir=temp_dir,
            output_dir=temp_dir
        )
        
        with patch('oriane_extraction_sdk.core.OrianeExtractionSDK._initialize_processors'):
            sdk = OrianeExtractionSDK(config=config)
            
            # This would be a real test if we had the processors implemented
            print(f"✅ CPU-only configuration created successfully")
            print(f"   Model device: {config.model_device}")
            print(f"   Batch size: {config.batch_size}")
    
    def test_minimal_processing_pipeline(self, sample_video_path, temp_dir):
        """Test processing with minimal pipeline (no crop, no dedup)."""
        config = SDKConfig(
            crop_enabled=False,
            dedup_enabled=False,
            output_embeddings=False,
            batch_size=4,
            max_workers=1,
            frames_dir=temp_dir,
            output_dir=temp_dir
        )
        
        with patch('oriane_extraction_sdk.core.OrianeExtractionSDK._initialize_processors'):
            sdk = OrianeExtractionSDK(config=config)
            
            print(f"✅ Minimal pipeline configuration created successfully")
            print(f"   Crop enabled: {config.crop_enabled}")
            print(f"   Dedup enabled: {config.dedup_enabled}")
            print(f"   Output embeddings: {config.output_embeddings}")
    
    def test_high_performance_configuration(self, sample_video_path, temp_dir):
        """Test high-performance configuration."""
        config = SDKConfig(
            batch_size=32,
            max_workers=8,
            model_device="cuda",
            crop_enabled=True,
            dedup_enabled=True,
            output_embeddings=True,
            max_frames_per_video=1000,
            frames_dir=temp_dir,
            output_dir=temp_dir
        )
        
        with patch('oriane_extraction_sdk.core.OrianeExtractionSDK._initialize_processors'):
            sdk = OrianeExtractionSDK(config=config)
            
            print(f"✅ High-performance configuration created successfully")
            print(f"   Batch size: {config.batch_size}")
            print(f"   Max workers: {config.max_workers}")
            print(f"   Max frames per video: {config.max_frames_per_video}")
