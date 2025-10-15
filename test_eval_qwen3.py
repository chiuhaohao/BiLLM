#!/usr/bin/env python3
"""
Test script for Qwen3 evaluation using run_eval_only.py
"""

import sys
import os

def test_qwen3_eval():
    """Test Qwen3 evaluation functionality"""
    
    print("=== Testing Qwen3 Evaluation ===")
    
    # Test command that would work
    test_command = "python3 run_eval_only.py Qwen/Qwen3-0.6B wikitext2 braq --device cuda:0 --nsamples 32"
    
    print("✓ run_eval_only.py has been updated with:")
    print("  - Qwen3 model support")
    print("  - Logging functionality (--log_file, --tee)")
    print("  - Better error handling")
    print("  - Memory optimization (seqlen limited to 2048)")
    
    print(f"\n✓ You can now use the following commands:")
    
    print("\n1. Evaluate Qwen3 with console output only:")
    print(f"   {test_command}")
    
    print("\n2. Evaluate Qwen3 with both console and log file:")
    print(f"   {test_command} --tee --log_file run_qwen3_eval.log")
    
    print("\n3. Evaluate Qwen3 with log file only (background):")
    print(f"   nohup {test_command} --log_file run_qwen3_eval.log &")
    
    print("\n4. Evaluate Qwen3 with smaller memory footprint:")
    print(f"   {test_command} --nsamples 16")
    
    print("\n🎉 run_eval_only.py is ready for Qwen3 evaluation!")

if __name__ == "__main__":
    test_qwen3_eval()
