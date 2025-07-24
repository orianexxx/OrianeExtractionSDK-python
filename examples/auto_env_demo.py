#!/usr/bin/env python3
"""
Demo script showing how the SDK automatically creates a default .env file

This script demonstrates the new functionality where the SDK will:
1. Check for an existing .env file
2. If none exists, create one with default values
3. Initialize with those default values

Run this script in any directory without a .env file to see the automatic creation.
"""

import os
import sys
from pathlib import Path

# Add the SDK to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig


def demo_auto_env_creation():
    """Demonstrate automatic .env file creation"""
    
    print("🚀 OrianeExtractionSDK - Automatic .env Creation Demo")
    print("=" * 60)
    
    # Check if .env already exists
    env_exists_before = os.path.exists(".env")
    print(f"📄 .env file exists before initialization: {env_exists_before}")
    
    if env_exists_before:
        print("📝 Found existing .env file, contents:")
        with open(".env", "r") as f:
            lines = f.readlines()[:10]  # Show first 10 lines
            for i, line in enumerate(lines, 1):
                print(f"   {i:2d}: {line.rstrip()}")
            if len(lines) == 10:
                print("   ... (truncated)")
    
    print("\n🔧 Initializing SDK...")
    
    try:
        # Initialize SDK - it will create .env if it doesn't exist
        sdk = OrianeExtractionSDK(create_default_env=True)
        
        print("✅ SDK initialized successfully!")
        
        # Check if .env was created
        env_exists_after = os.path.exists(".env")
        print(f"📄 .env file exists after initialization: {env_exists_after}")
        
        if not env_exists_before and env_exists_after:
            print("🎉 .env file was automatically created!")
            print("\n📝 Contents of the newly created .env file (first 15 lines):")
            with open(".env", "r") as f:
                lines = f.readlines()[:15]
                for i, line in enumerate(lines, 1):
                    print(f"   {i:2d}: {line.rstrip()}")
                if len(lines) == 15:
                    print("   ... (file contains more configuration options)")
        
        print("\n⚙️  Current SDK Configuration:")
        config = sdk.get_config()
        print(f"   Model Name: {config.model_name}")
        print(f"   Model Device: {config.model_device}")
        print(f"   Batch Size: {config.batch_size}")
        print(f"   Max Workers: {config.max_workers}")
        print(f"   Crop Enabled: {config.crop_enabled}")
        print(f"   Dedup Enabled: {config.dedup_enabled}")
        print(f"   Output Embeddings: {config.output_embeddings}")
        print(f"   Temp Directory: {config.tmp_dir}")
        print(f"   Frames Directory: {config.frames_dir}")
        
        print("\n💡 You can now modify the .env file to customize SDK behavior!")
        print("💡 Changes will take effect the next time you initialize the SDK.")
        
    except Exception as e:
        print(f"❌ Error initializing SDK: {e}")
        return False
    
    return True


def demo_custom_env_file():
    """Demonstrate creating SDK with specific .env file"""
    
    print("\n" + "=" * 60)
    print("🔧 Creating SDK with custom .env file...")
    
    # Create a custom .env file
    custom_env = ".env.demo"
    custom_config = """# Custom Demo Configuration
ORIANE_BATCH_SIZE=16
ORIANE_MAX_WORKERS=2
MODEL_DEVICE=cpu
ORIANE_ENABLE_CROP=0
ORIANE_OUTPUT_EMBEDDINGS=0
"""
    
    with open(custom_env, "w") as f:
        f.write(custom_config)
    
    print(f"📄 Created custom env file: {custom_env}")
    
    try:
        # Initialize SDK with custom env file
        sdk = OrianeExtractionSDK(env_file=custom_env)
        
        print("✅ SDK initialized with custom configuration!")
        
        config = sdk.get_config()
        print(f"   Batch Size: {config.batch_size} (should be 16)")
        print(f"   Max Workers: {config.max_workers} (should be 2)")
        print(f"   Model Device: {config.model_device} (should be cpu)")
        print(f"   Crop Enabled: {config.crop_enabled} (should be False)")
        print(f"   Output Embeddings: {config.output_embeddings} (should be False)")
        
        # Clean up
        os.remove(custom_env)
        print(f"🧹 Cleaned up {custom_env}")
        
    except Exception as e:
        print(f"❌ Error with custom env: {e}")
        # Clean up on error
        if os.path.exists(custom_env):
            os.remove(custom_env)
        return False
    
    return True


def demo_no_env_creation():
    """Demonstrate SDK initialization without automatic .env creation"""
    
    print("\n" + "=" * 60)
    print("🚫 Creating SDK without automatic .env creation...")
    
    try:
        # Initialize SDK without creating default .env
        sdk = OrianeExtractionSDK(create_default_env=False)
        
        print("✅ SDK initialized with defaults (no .env file created)!")
        
        config = sdk.get_config()
        print(f"   Using default configuration:")
        print(f"   Model Name: {config.model_name}")
        print(f"   Batch Size: {config.batch_size}")
        print(f"   Max Workers: {config.max_workers}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    
    return True


if __name__ == "__main__":
    print("OrianeExtractionSDK - Environment Configuration Demo\n")
    
    # Run demonstrations
    success1 = demo_auto_env_creation()
    success2 = demo_custom_env_file()
    success3 = demo_no_env_creation()
    
    print("\n" + "=" * 60)
    if all([success1, success2, success3]):
        print("🎉 All demos completed successfully!")
        print("\n💡 Key Benefits:")
        print("   • SDK automatically creates .env file with sensible defaults")
        print("   • No manual configuration required to get started")
        print("   • Easy to customize by editing the generated .env file")
        print("   • Consistent behavior across different environments")
    else:
        print("❌ Some demonstrations failed. Check the error messages above.")
    
    print("\n📚 Next Steps:")
    print("   1. Modify the .env file to suit your needs")
    print("   2. Use the SDK in your applications")
    print("   3. Share the .env file template with your team")
