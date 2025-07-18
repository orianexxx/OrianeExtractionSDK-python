"""
GPU Performance Tests for Jina CLIP Model

This test suite demonstrates and benchmarks GPU acceleration with the Jina CLIP model.
"""

import pytest
import time
import torch
from pathlib import Path
from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig


@pytest.mark.gpu
class TestGPUPerformance:
    """Test GPU acceleration and performance for Jina CLIP model."""
    
    def test_gpu_availability(self):
        """Test GPU availability detection."""
        print(f"\n🔥 GPU Information:")
        print(f"   CUDA Available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"   CUDA Device Count: {torch.cuda.device_count()}")
            print(f"   Current Device: {torch.cuda.current_device()}")
            print(f"   Device Name: {torch.cuda.get_device_name()}")
            print(f"   Memory Allocated: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
            print(f"   Memory Cached: {torch.cuda.memory_reserved() / 1024**2:.1f} MB")
        else:
            print("   No CUDA GPU detected")
        
        assert torch.cuda.is_available(), "GPU not available for testing"
    
    def test_gpu_vs_cpu_performance(self, sample_video_path):
        """Compare GPU vs CPU performance for video processing."""
        if not torch.cuda.is_available():
            pytest.skip("GPU not available for performance comparison")
        
        output_dir = Path("tests/.output/gpu_performance")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Test with CPU
        cpu_config = SDKConfig(
            model_device="cpu",
            model_batch_size=8,
            batch_size=4,
            max_workers=1,
            crop_enabled=True,
            dedup_enabled=True,
            output_embeddings=True,
            frames_dir=output_dir / "cpu_frames",
            tmp_dir=output_dir / "cpu_tmp",
            test_mode=False  # Use real model for performance test
        )
        
        # Test with GPU
        gpu_config = SDKConfig(
            model_device="cuda",
            model_batch_size=32,  # Larger batch size for GPU
            batch_size=4,
            max_workers=1,
            crop_enabled=True,
            dedup_enabled=True,
            output_embeddings=True,
            frames_dir=output_dir / "gpu_frames",
            tmp_dir=output_dir / "gpu_tmp",
            test_mode=False  # Use real model for performance test
        )
        
        # CPU Performance Test
        print(f"\n🖥️  CPU Performance Test:")
        cpu_sdk = OrianeExtractionSDK(config=cpu_config)
        
        cpu_start = time.time()
        cpu_result = cpu_sdk.process_video(sample_video_path, output_dir / "cpu_output")
        cpu_time = time.time() - cpu_start
        
        print(f"   CPU Processing Time: {cpu_time:.2f}s")
        print(f"   CPU Frames Processed: {cpu_result.frames_extracted}")
        print(f"   CPU Embeddings Generated: {cpu_result.embeddings_generated}")
        
        # GPU Performance Test
        print(f"\n🚀 GPU Performance Test:")
        gpu_sdk = OrianeExtractionSDK(config=gpu_config)
        
        gpu_start = time.time()
        gpu_result = gpu_sdk.process_video(sample_video_path, output_dir / "gpu_output")
        gpu_time = time.time() - gpu_start
        
        print(f"   GPU Processing Time: {gpu_time:.2f}s")
        print(f"   GPU Frames Processed: {gpu_result.frames_extracted}")
        print(f"   GPU Embeddings Generated: {gpu_result.embeddings_generated}")
        
        # Performance Comparison
        if cpu_time > 0 and gpu_time > 0:
            speedup = cpu_time / gpu_time
            print(f"\n⚡ Performance Comparison:")
            print(f"   GPU Speedup: {speedup:.2f}x")
            print(f"   Time Saved: {cpu_time - gpu_time:.2f}s ({((cpu_time - gpu_time) / cpu_time * 100):.1f}%)")
            
            # GPU should be faster for embedding generation
            if gpu_result.embeddings_generated > 0:
                assert speedup > 1.0, f"GPU should be faster than CPU (speedup: {speedup:.2f}x)"
        
        # Verify both results are successful
        assert cpu_result.success, f"CPU processing failed: {cpu_result.error}"
        assert gpu_result.success, f"GPU processing failed: {gpu_result.error}"
        
        # Verify both produced the same number of frames
        assert cpu_result.frames_extracted == gpu_result.frames_extracted
        assert cpu_result.embeddings_generated == gpu_result.embeddings_generated
    
    def test_gpu_embedding_generation(self, sample_video_path):
        """Test GPU-accelerated embedding generation."""
        if not torch.cuda.is_available():
            pytest.skip("GPU not available for embedding test")
        
        output_dir = Path("tests/.output/gpu_embeddings")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # GPU Configuration
        config = SDKConfig(
            model_device="cuda",
            model_batch_size=32,
            batch_size=4,
            max_workers=1,
            crop_enabled=True,
            dedup_enabled=True,
            output_embeddings=True,
            frames_dir=output_dir / "frames",
            tmp_dir=output_dir / "tmp",
            test_mode=False
        )
        
        sdk = OrianeExtractionSDK(config=config)
        
        # Check GPU usage
        stats = sdk.get_processing_stats()
        print(f"\n🚀 GPU Embedding Generation:")
        print(f"   GPU Available: {stats['gpu_available']}")
        print(f"   Model Info: {stats['model_info']}")
        
        # Extract frames first
        frame_paths = sdk.extract_frames_only(sample_video_path, output_dir)
        print(f"   Frames Extracted: {len(frame_paths)}")
        
        # Test batch embedding generation
        start_time = time.time()
        embeddings = sdk.get_frame_embeddings(frame_paths)
        embedding_time = time.time() - start_time
        
        print(f"   Embeddings Generated: {len(embeddings)}")
        print(f"   Embedding Time: {embedding_time:.2f}s")
        print(f"   Embeddings per Second: {len(embeddings) / embedding_time:.1f}")
        
        # Verify embeddings
        assert len(embeddings) == len(frame_paths)
        assert all(len(emb) > 0 for emb in embeddings)
        
        # Test text embeddings
        test_texts = ["red car", "blue sky", "green tree", "white building"]
        text_embeddings = sdk.encode_text(test_texts)
        
        print(f"   Text Embeddings Generated: {len(text_embeddings)}")
        print(f"   Embedding Dimension: {len(embeddings[0])}")
        
        # Test cross-modal similarity
        if len(embeddings) > 0 and len(text_embeddings) > 0:
            similarity = sdk.compute_similarity(embeddings[0], text_embeddings[0])
            print(f"   Cross-modal Similarity: {similarity:.4f}")
            
            assert -1.0 <= similarity <= 1.0, "Similarity should be in range [-1, 1]"
    
    def test_gpu_memory_management(self, sample_video_path):
        """Test GPU memory management during processing."""
        if not torch.cuda.is_available():
            pytest.skip("GPU not available for memory test")
        
        output_dir = Path("tests/.output/gpu_memory")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Configuration with large batch size to test memory
        config = SDKConfig(
            model_device="cuda",
            model_batch_size=16,
            batch_size=4,
            max_workers=1,
            crop_enabled=True,
            dedup_enabled=True,
            output_embeddings=True,
            frames_dir=output_dir / "frames",
            tmp_dir=output_dir / "tmp",
            test_mode=False
        )
        
        print(f"\n🧠 GPU Memory Management Test:")
        
        # Initial memory
        torch.cuda.empty_cache()
        initial_memory = torch.cuda.memory_allocated()
        print(f"   Initial GPU Memory: {initial_memory / 1024**2:.1f} MB")
        
        # Create SDK and process video
        sdk = OrianeExtractionSDK(config=config)
        
        # Memory after model loading
        model_memory = torch.cuda.memory_allocated()
        print(f"   After Model Loading: {model_memory / 1024**2:.1f} MB")
        print(f"   Model Memory Usage: {(model_memory - initial_memory) / 1024**2:.1f} MB")
        
        # Process video
        result = sdk.process_video(sample_video_path, output_dir)
        
        # Memory after processing
        processing_memory = torch.cuda.memory_allocated()
        print(f"   After Processing: {processing_memory / 1024**2:.1f} MB")
        print(f"   Processing Memory Usage: {(processing_memory - model_memory) / 1024**2:.1f} MB")
        
        # Verify processing was successful
        assert result.success, f"Processing failed: {result.error}"
        assert result.embeddings_generated > 0, "No embeddings generated"
        
        # Test cleanup
        del sdk
        torch.cuda.empty_cache()
        final_memory = torch.cuda.memory_allocated()
        print(f"   After Cleanup: {final_memory / 1024**2:.1f} MB")
        print(f"   Memory Freed: {(processing_memory - final_memory) / 1024**2:.1f} MB")
        
        # Memory should be mostly freed
        memory_increase = final_memory - initial_memory
        print(f"   Net Memory Increase: {memory_increase / 1024**2:.1f} MB")
        
        # Allow for some memory overhead but shouldn't be excessive
        assert memory_increase < 100 * 1024**2, f"Memory leak detected: {memory_increase / 1024**2:.1f} MB"
    
    def test_gpu_batch_processing(self, multiple_video_paths):
        """Test GPU performance with batch processing."""
        if not torch.cuda.is_available():
            pytest.skip("GPU not available for batch test")
        
        # Filter existing videos
        existing_videos = [v for v in multiple_video_paths if v.exists()]
        if len(existing_videos) < 2:
            pytest.skip("Need at least 2 videos for batch processing")
        
        # Use first 2 videos
        test_videos = existing_videos[:2]
        
        output_dir = Path("tests/.output/gpu_batch")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # GPU Configuration optimized for batch processing
        config = SDKConfig(
            model_device="cuda",
            model_batch_size=32,
            batch_size=8,
            max_workers=2,
            crop_enabled=True,
            dedup_enabled=True,
            output_embeddings=True,
            frames_dir=output_dir / "frames",
            tmp_dir=output_dir / "tmp",
            test_mode=False
        )
        
        sdk = OrianeExtractionSDK(config=config)
        
        print(f"\n🚀 GPU Batch Processing Test:")
        print(f"   Videos to Process: {len(test_videos)}")
        print(f"   GPU Batch Size: {config.model_batch_size}")
        print(f"   Max Workers: {config.max_workers}")
        
        # Process videos in batch
        start_time = time.time()
        results = sdk.process_videos(test_videos, output_dir=output_dir)
        batch_time = time.time() - start_time
        
        # Analyze results
        successful_results = [r for r in results if r.success]
        total_frames = sum(r.frames_extracted for r in successful_results)
        total_embeddings = sum(r.embeddings_generated for r in successful_results)
        
        print(f"   Batch Processing Time: {batch_time:.2f}s")
        print(f"   Successful Videos: {len(successful_results)}/{len(test_videos)}")
        print(f"   Total Frames Processed: {total_frames}")
        print(f"   Total Embeddings Generated: {total_embeddings}")
        print(f"   Throughput: {total_frames / batch_time:.1f} frames/sec")
        print(f"   Embedding Throughput: {total_embeddings / batch_time:.1f} embeddings/sec")
        
        # Verify all videos processed successfully
        assert len(successful_results) == len(test_videos), "Some videos failed to process"
        assert total_embeddings > 0, "No embeddings generated"
        
        # Performance should be reasonable
        assert batch_time < 60, f"Batch processing too slow: {batch_time:.2f}s"
        assert total_frames / batch_time > 1, "Throughput too low"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "--tb=short"])
