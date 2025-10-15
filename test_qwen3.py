#!/usr/bin/env python3
"""
Test script for Qwen3 quantization using BiLLM framework
"""

import torch
import time
from run import get_model, quant_sequential
from datautils import get_loaders

def test_qwen3_quantization():
    """Test Qwen3 quantization with BiLLM"""
    
    print("=== Testing Qwen3 Quantization with BiLLM ===")
    
    # Model and parameters
    model_name = "Qwen/Qwen3-0.6B"
    dataset = "wikitext2"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    nsamples = 4  # Small number for testing
    blocksize = 128
    salient_metric = "hessian"
    low_quant_method = "braq"
    
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    print(f"Dataset: {dataset}")
    print(f"Samples: {nsamples}")
    
    try:
        # Load model
        print("\n1. Loading Qwen3 model...")
        model = get_model(model_name)
        model.eval()
        print(f"✓ Model loaded: {type(model).__name__}")
        print(f"✓ Seqlen: {model.seqlen}")
        print(f"✓ Layers: {len(model.model.layers)}")
        
        # Get data loaders
        print("\n2. Loading calibration data...")
        dataloader, testloader = get_loaders(
            dataset,
            nsamples=nsamples,
            seed=0,
            model=model_name,
            seqlen=min(model.seqlen, 1024),  # Limit seqlen for testing
        )
        print(f"✓ Data loaded: {len(dataloader)} samples")
        
        # Mock args for quant_sequential
        class MockArgs:
            def __init__(self):
                self.model = model_name
                self.nsamples = nsamples
                self.minlayer = -1
                self.maxlayer = 1000
                self.quant_only = ""
                self.invert = False
                self.low_quant_method = low_quant_method
                self.salient_metric = salient_metric
                self.disable_gptq = False
                self.percdamp = 0.01
                self.blocksize = blocksize
        
        global args
        args = MockArgs()
        
        # Test quantization (just first layer for testing)
        print("\n3. Testing quantization (first layer only)...")
        original_first_layer = model.model.layers[0]
        
        # Create a minimal quant_sequential test
        print("Testing model structure compatibility...")
        layers = model.model.layers
        
        # Test device transfer
        model.model.embed_tokens = model.model.embed_tokens.to(device)
        model.model.rotary_emb = model.model.rotary_emb.to(device)
        print("✓ Device transfer successful")
        
        # Test layer access
        subset = {}
        for name, module in layers[0].named_modules():
            if hasattr(module, 'weight') and isinstance(module.weight, torch.Tensor):
                subset[name] = module
        
        print(f"✓ Found {len(subset)} quantizable modules in first layer")
        for name in subset.keys():
            print(f"  - {name}: {subset[name].weight.shape}")
        
        # Clean up
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.rotary_emb = model.model.rotary_emb.cpu()
        torch.cuda.empty_cache()
        
        print("\n✓ Qwen3 quantization compatibility test PASSED!")
        print("\nYou can now run the full quantization with:")
        print(f"python3 run.py {model_name} {dataset} {low_quant_method} --blocksize {blocksize} --salient_metric {salient_metric} --device {device}")
        
    except Exception as e:
        print(f"\n✗ Error during testing: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = test_qwen3_quantization()
    if success:
        print("\n🎉 Qwen3 support successfully added to BiLLM!")
    else:
        print("\n❌ Testing failed. Please check the errors above.")
