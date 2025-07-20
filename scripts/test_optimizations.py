#!/usr/bin/env python3

"""
Test script to verify Jina CLIP model optimizations
Author: Alex Colls
"""

import sys
import warnings
from pathlib import Path

# Add the SDK to path
sys.path.insert(0, str(Path(__file__).parent.parent))

def test_model_loading():
    """Test loading Jina CLIP model with optimizations"""
    
    print("🔧 Testing Jina CLIP model optimizations...")
    print("=" * 50)
    
    # Test torch and CUDA availability
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        print(f"✅ CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"✅ CUDA device: {torch.cuda.get_device_name()}")
        print()
    except ImportError:
        print("❌ PyTorch not installed!")
        return False
    
    # Test Flash Attention
    try:
        import flash_attn
        print("✅ Flash Attention installed")
    except ImportError:
        print("⚠️  Flash Attention not installed")
    
    # Test xFormers
    try:
        import xformers
        print("✅ xFormers installed")
    except ImportError:
        print("⚠️  xFormers not installed")
    
    # Test Accelerate
    try:
        import accelerate
        print("✅ Accelerate installed")
    except ImportError:
        print("⚠️  Accelerate not installed")
    
    print()
    
    # Test model loading with minimal warnings
    print("🔄 Testing Jina CLIP model loading...")
    try:
        from transformers import AutoModel, AutoProcessor
        
        model_name = "jinaai/jina-clip-v1"
        
        # Capture warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            
            # Load model
            model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            )
            
            # Load processor with fast=True
            processor = AutoProcessor.from_pretrained(
                model_name,
                trust_remote_code=True,
                use_fast=True
            )
            
            print("✅ Model and processor loaded successfully!")
            
            # Check for warnings
            if w:
                print(f"\n⚠️  Captured {len(w)} warning(s):")
                for warning in w:
                    print(f"   - {warning.message}")
            else:
                print("✅ No warnings detected!")
            
        # Test basic functionality
        print("\n🔄 Testing basic functionality...")
        
        # Create a dummy image
        from PIL import Image
        import numpy as np
        
        dummy_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        
        # Test encoding
        with torch.no_grad():
            inputs = processor(images=[dummy_image], return_tensors="pt")
            if torch.cuda.is_available():
                model = model.cuda()
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            image_features = model.get_image_features(**inputs)
            print(f"✅ Image encoding successful! Shape: {image_features.shape}")
        
        del model, processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return True
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

def main():
    """Main test function"""
    success = test_model_loading()
    
    print("\n" + "=" * 50)
    if success:
        print("🎉 All tests passed! Optimizations are working correctly.")
        print("\nThe following warnings should now be resolved:")
        print("- Flash attention warning (if flash-attn is installed)")
        print("- xFormers warning (if xformers is installed)") 
        print("- Slow image processor warning (use_fast=True enabled)")
    else:
        print("❌ Some tests failed. Please check the installation.")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
