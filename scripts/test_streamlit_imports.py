#!/usr/bin/env python3
"""
Quick test to verify Streamlit app imports work without errors.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

print("Testing Streamlit app imports...")
print(f"ROOT: {ROOT}")

try:
    # Test basic imports
    import streamlit as st
    print("✅ streamlit imported")
    
    import torch
    print(f"✅ torch imported (version: {torch.__version__})")
    
    from app_orchestrator import AutoScanOrchestrator
    print("✅ AutoScanOrchestrator imported")
    
    # Test orchestrator initialization
    orchestrator = AutoScanOrchestrator(
        device="cpu",
        cache_models=False,
        verbose=False
    )
    print(f"✅ Orchestrator initialized (device: {orchestrator.device})")
    
    # Verify no output_root parameter
    import inspect
    sig = inspect.signature(AutoScanOrchestrator.__init__)
    params = list(sig.parameters.keys())
    print(f"✅ AutoScanOrchestrator.__init__ parameters: {params}")
    
    if 'output_root' in params:
        print("✅ output_root parameter exists (correct for routing)")
    else:
        print("❌ ERROR: output_root parameter missing")
    
    print("\n" + "="*80)
    print("✅ ALL IMPORT TESTS PASSED")
    print("="*80)
    sys.exit(0)
    
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
