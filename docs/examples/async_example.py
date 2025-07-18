#!/usr/bin/env python3
"""
Example usage of the AsyncOrianeExtractionSDK

This script demonstrates how to use the async SDK with progress tracking
and background model loading.
"""

import asyncio
import time
from pathlib import Path
from typing import Optional

# Add the SDK to the path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from oriane_extraction_sdk.core_async import AsyncOrianeExtractionSDK, SDKStatus, create_async_sdk
from oriane_extraction_sdk.config import SDKConfig


def progress_callback(status: SDKStatus, progress: float) -> None:
    """Progress callback for SDK initialization"""
    status_messages = {
        SDKStatus.INITIALIZING: "🔄 Initializing SDK...",
        SDKStatus.LOADING_MODEL: "📥 Loading AI model...",
        SDKStatus.READY: "✅ SDK ready!",
        SDKStatus.ERROR: "❌ Error occurred"
    }
    
    message = status_messages.get(status, str(status))
    progress_bar = "█" * int(progress * 20) + "░" * (20 - int(progress * 20))
    print(f"\r{message} [{progress_bar}] {progress:.1%}", end="", flush=True)
    
    if status in [SDKStatus.READY, SDKStatus.ERROR]:
        print()  # New line when done


async def example_1_basic_async_usage():
    """Example 1: Basic async SDK usage"""
    print("=== Example 1: Basic Async Usage ===\n")
    
    # Create SDK with progress callback
    print("Creating AsyncOrianeExtractionSDK...")
    sdk = AsyncOrianeExtractionSDK()
    
    # Initialize with progress tracking
    print("Initializing SDK asynchronously...")
    success = await sdk.initialize_async(progress_callback)
    
    if success:
        print("✅ SDK initialized successfully!")
        
        # Check status
        status, progress, error = sdk.get_status()
        print(f"Status: {status.value}, Progress: {progress:.1%}")
        
        # Get processing stats
        stats = sdk.get_processing_stats()
        print(f"GPU Available: {stats.get('gpu_available', 'Unknown')}")
        print(f"Model Info: {stats.get('model_info', {}).get('model_name', 'Unknown')}")
        
        return sdk
    else:
        print(f"❌ SDK initialization failed: {sdk.initialization_error}")
        return None


async def example_2_factory_function():
    """Example 2: Using the factory function"""
    print("\n=== Example 2: Factory Function ===\n")
    
    try:
        # Use factory function with progress callback
        sdk = await create_async_sdk(progress_callback=progress_callback)
        print("✅ SDK created and initialized using factory function!")
        return sdk
    except Exception as e:
        print(f"❌ Factory function failed: {e}")
        return None


async def example_3_background_loading():
    """Example 3: Background loading while doing other work"""
    print("\n=== Example 3: Background Loading ===\n")
    
    # Create SDK and start background loading
    print("Creating SDK and starting background loading...")
    sdk = AsyncOrianeExtractionSDK()
    sdk.start_background_initialization(progress_callback)
    
    # Do other work while model loads
    print("Doing other work while model loads in background...")
    for i in range(10):
        print(f"Working... {i+1}/10")
        await asyncio.sleep(0.5)
        
        # Check if ready
        if sdk.is_ready():
            print("🎉 SDK became ready while we were working!")
            break
    
    # Wait for completion
    ready = await sdk.wait_for_ready(timeout=120)
    if ready:
        print("✅ SDK is ready!")
        return sdk
    else:
        print("❌ SDK initialization timed out")
        return None


async def example_4_video_processing(sdk: AsyncOrianeExtractionSDK):
    """Example 4: Process videos with the async SDK"""
    print("\n=== Example 4: Video Processing ===\n")
    
    # Create a dummy video file for testing
    test_video = Path("test_video.mp4")
    if not test_video.exists():
        print(f"⚠️  Test video {test_video} not found, skipping processing example")
        return
    
    try:
        # Process video asynchronously
        print(f"Processing video: {test_video}")
        result = await sdk.process_video_async(test_video)
        
        if result.success:
            print(f"✅ Video processed successfully!")
            print(f"  - Frames extracted: {result.frames_extracted}")
            print(f"  - Frames deduplicated: {result.frames_deduplicated}")
            print(f"  - Embeddings generated: {result.embeddings_generated}")
            print(f"  - Processing time: {result.processing_time:.1f}s")
        else:
            print(f"❌ Video processing failed: {result.error}")
    
    except Exception as e:
        print(f"❌ Error processing video: {e}")


async def example_5_concurrent_processing(sdk: AsyncOrianeExtractionSDK):
    """Example 5: Process multiple videos concurrently"""
    print("\n=== Example 5: Concurrent Processing ===\n")
    
    # List of test videos
    test_videos = [
        Path("video1.mp4"),
        Path("video2.mp4"),
        Path("video3.mp4")
    ]
    
    # Check if test videos exist
    existing_videos = [v for v in test_videos if v.exists()]
    if not existing_videos:
        print("⚠️  No test videos found, skipping concurrent processing example")
        return
    
    try:
        print(f"Processing {len(existing_videos)} videos concurrently...")
        results = await sdk.process_videos_async(existing_videos)
        
        successful = sum(1 for r in results if r.success)
        print(f"✅ Batch processing complete: {successful}/{len(results)} successful")
        
        for i, result in enumerate(results):
            video_name = existing_videos[i].name
            if result.success:
                print(f"  ✅ {video_name}: {result.frames_extracted} frames, {result.processing_time:.1f}s")
            else:
                print(f"  ❌ {video_name}: {result.error}")
    
    except Exception as e:
        print(f"❌ Error in concurrent processing: {e}")


async def example_6_similarity_search(sdk: AsyncOrianeExtractionSDK):
    """Example 6: Similarity search functionality"""
    print("\n=== Example 6: Similarity Search ===\n")
    
    if not sdk.is_embedding_ready():
        print("⚠️  Embedding functionality not ready, skipping similarity search")
        return
    
    try:
        # Generate text embeddings
        queries = ["red car", "blue sky", "green tree"]
        print(f"Generating embeddings for queries: {queries}")
        
        text_embeddings = sdk.encode_text(queries)
        print(f"✅ Generated {len(text_embeddings)} text embeddings")
        
        # Example similarity computation
        if len(text_embeddings) >= 2:
            similarity = sdk.compute_similarity(text_embeddings[0], text_embeddings[1])
            print(f"Similarity between '{queries[0]}' and '{queries[1]}': {similarity:.3f}")
        
        # If we have frame embeddings from previous processing, we could search
        # frame_embeddings = [...]  # From previous video processing
        # similar_frames = sdk.search_similar_frames(text_embeddings[0], frame_embeddings)
        # print(f"Found {len(similar_frames)} similar frames")
        
    except Exception as e:
        print(f"❌ Error in similarity search: {e}")


async def example_7_status_monitoring():
    """Example 7: Status monitoring and error handling"""
    print("\n=== Example 7: Status Monitoring ===\n")
    
    # Create SDK without initializing
    sdk = AsyncOrianeExtractionSDK()
    
    # Monitor status changes
    print("Monitoring SDK status...")
    
    # Start background loading
    sdk.start_background_initialization()
    
    # Poll status
    while True:
        status, progress, error = sdk.get_status()
        print(f"Status: {status.value}, Progress: {progress:.1%}")
        
        if status == SDKStatus.READY:
            print("✅ SDK is ready!")
            break
        elif status == SDKStatus.ERROR:
            print(f"❌ SDK error: {error}")
            break
        
        await asyncio.sleep(1)
    
    return sdk


async def main():
    """Main async function demonstrating all examples"""
    print("🚀 AsyncOrianeExtractionSDK Examples\n")
    
    # Example 1: Basic usage
    sdk = await example_1_basic_async_usage()
    
    if sdk is None:
        # Try factory function
        sdk = await example_2_factory_function()
    
    if sdk is None:
        # Try background loading
        sdk = await example_3_background_loading()
    
    if sdk is None:
        # Try status monitoring
        sdk = await example_7_status_monitoring()
    
    if sdk is None:
        print("❌ Failed to initialize SDK in any example")
        return
    
    # Run processing examples
    await example_4_video_processing(sdk)
    await example_5_concurrent_processing(sdk)
    await example_6_similarity_search(sdk)
    
    print("\n🎉 All examples completed!")


def sync_example():
    """Example showing sync compatibility"""
    print("\n=== Sync Compatibility Example ===\n")
    
    # Create async SDK
    sdk = AsyncOrianeExtractionSDK()
    
    # This will block until ready (not recommended for async applications)
    print("Waiting for SDK to be ready (blocking)...")
    
    # Check if ready without blocking
    if not sdk.is_ready():
        print("SDK not ready yet, this would block in sync mode")
        return
    
    # Use sync methods (after async initialization)
    try:
        # These work like the regular SDK once initialized
        stats = sdk.get_processing_stats()
        print(f"✅ Got processing stats: {stats['status']}")
        
        if sdk.is_embedding_ready():
            text_embeddings = sdk.encode_text(["test query"])
            print(f"✅ Generated text embedding: {len(text_embeddings[0])} dimensions")
    
    except Exception as e:
        print(f"❌ Sync example error: {e}")


if __name__ == "__main__":
    # Run async examples
    asyncio.run(main())
    
    # Run sync compatibility example
    sync_example()
