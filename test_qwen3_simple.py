#!/usr/bin/env python3
"""
Simple test for Qwen3 with memory optimization
"""

import torch
import sys
import os

# Add current directory to path
sys.path.append('.')

def test_qwen3_loading():
    """Test Qwen3 model loading with memory optimization"""
    
    print("=== Testing Qwen3 Loading with Memory Optimization ===")
    
    try:
        # Check CUDA availability
        if torch.cuda.is_available():
            print(f"CUDA available: {torch.cuda.device_count()} GPU(s)")
            print(f"Current GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            print("CUDA not available, using CPU")
        
        # Import after path setup
        from run import get_model
        
        print("\n1. Loading Qwen3 model...")
        model = get_model('Qwen/Qwen3-0.6B')
        print(f"✓ Model loaded: {type(model).__name__}")
        print(f"✓ Seqlen: {model.seqlen}")
        print(f"✓ Hidden size: {model.config.hidden_size}")
        print(f"✓ Layers: {len(model.model.layers)}")
        
        # Check memory usage
        if torch.cuda.is_available():
            print(f"GPU Memory after loading: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            print(f"GPU Memory cached: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
        
        print("\n✓ Qwen3 loading test PASSED!")
        return True
        
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_qwen3_loading()
    if success:
        print("\n🎉 Qwen3 is ready for quantization!")
        print("\nRecommended command with memory optimization:")
        print("python3 run.py Qwen/Qwen3-0.6B wikitext2 braq --blocksize 128 --salient_metric hessian --device cuda:0 --nsamples 32 --tee --log_file run_qwen3.log")
    else:
        print("\n❌ Test failed. Please check the errors above.")

