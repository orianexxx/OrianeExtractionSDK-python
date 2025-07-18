#!/usr/bin/env python3

"""
Basic usage example for the OrianeExtractionSDK

This example demonstrates how to use the SDK to process videos.
"""

import os
import sys
from pathlib import Path

# Add the SDK to the Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig


def main():
    print("🚀 OrianeExtractionSDK Basic Usage Example")
    print("=" * 50)
    
    # Example 1: Initialize SDK with default configuration
    print("\n1. Initialize SDK with default configuration")
    try:
        # Set local mode to avoid external dependencies
        os.environ['LOCAL_MODE'] = '1'
        os.environ['SKIP_UPLOAD'] = '1'
        
        sdk = OrianeExtractionSDK()
        print("✅ SDK initialized successfully")
        
        # Get configuration info
        config = sdk.get_config()
        print(f"📁 Working directory: {config.tmp_dir}")
        print(f"📁 Frames directory: {config.frames_dir}")
        print(f"🔧 Local mode: {config.local_mode}")
        
    except Exception as e:
        print(f"❌ Failed to initialize SDK: {e}")
        return
    
    # Example 2: Custom configuration
    print("\n2. Custom configuration example")
    try:
        custom_config = SDKConfig(
            tmp_dir=Path("/tmp/custom_oriane"),
            frames_dir=Path("/tmp/custom_oriane/frames"),
            batch_size=4,
            max_workers=2,
            local_mode=True,
            skip_upload=True
        )
        
        custom_sdk = OrianeExtractionSDK(config=custom_config)
        print("✅ Custom SDK initialized successfully")
        
    except Exception as e:
        print(f"❌ Failed to initialize custom SDK: {e}")
        return
    
    # Example 3: Get processing statistics
    print("\n3. Get processing statistics")
    try:
        stats = sdk.get_processing_stats()
        print(f"📊 Processing statistics:")
        for key, value in stats.items():
            print(f"   {key}: {value}")
            
    except Exception as e:
        print(f"❌ Failed to get statistics: {e}")
    
    # Example 4: Process a video (if available)
    print("\n4. Video processing example")
    
    # Look for sample video files
    sample_videos = []
    possible_locations = [
        Path("/tmp/sample_video.mp4"),
        Path("./sample_video.mp4"),
        Path("../sample_video.mp4"),
    ]
    
    for location in possible_locations:
        if location.exists():
            sample_videos.append(location)
    
    if sample_videos:
        print(f"📹 Found sample video: {sample_videos[0]}")
        try:
            result = sdk.process_video(sample_videos[0])
            
            if result.success:
                print("✅ Video processed successfully!")
                print(f"   Frames extracted: {result.frames_extracted}")
                print(f"   Frames after deduplication: {result.frames_deduplicated}")
                print(f"   Embeddings generated: {result.embeddings_generated}")
                print(f"   Processing time: {result.processing_time:.2f}s")
            else:
                print(f"❌ Video processing failed: {result.error}")
                
        except Exception as e:
            print(f"❌ Error processing video: {e}")
    else:
        print("⚠️ No sample video found. To test video processing:")
        print("   1. Place a video file at /tmp/sample_video.mp4")
        print("   2. Run this script again")
    
    # Example 5: Frame extraction only
    print("\n5. Frame extraction example")
    if sample_videos:
        try:
            frames = sdk.extract_frames_only(sample_videos[0])
            print(f"🎬 Extracted {len(frames)} frames without embedding processing")
            
            # Show first few frame paths
            for i, frame_path in enumerate(frames[:3]):
                print(f"   Frame {i+1}: {frame_path}")
                
        except Exception as e:
            print(f"❌ Error extracting frames: {e}")
    
    # Example 6: Configuration update
    print("\n6. Configuration update example")
    try:
        sdk.update_config(batch_size=16, max_workers=8)
        print("✅ Configuration updated successfully")
        
        updated_config = sdk.get_config()
        print(f"🔧 New batch size: {updated_config.batch_size}")
        print(f"🔧 New max workers: {updated_config.max_workers}")
        
    except Exception as e:
        print(f"❌ Failed to update configuration: {e}")
    
    # Example 7: Cleanup
    print("\n7. Cleanup")
    try:
        sdk.cleanup_temp_files()
        print("✅ Temporary files cleaned up")
        
    except Exception as e:
        print(f"❌ Failed to cleanup: {e}")
    
    print("\n🎉 Example completed!")
    print("\nFor more advanced usage, check the documentation and other examples.")


if __name__ == "__main__":
    main()
