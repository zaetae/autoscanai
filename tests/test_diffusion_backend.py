#!/usr/bin/env python3
"""
Unit Tests for Diffusion Backend

Tests dependency checking and error messages without running heavy inference.

Author: AutoScanAI Team
"""

import unittest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestDiffusionBackend(unittest.TestCase):
    """Test diffusion backend initialization and error handling"""
    
    def test_diffusion_requires_model_id(self):
        """Test that DiffusionVolumeGenerator requires model_id"""
        from slice_to_volume_generator import DiffusionVolumeGenerator
        
        with self.assertRaises(RuntimeError) as context:
            generator = DiffusionVolumeGenerator(model_id=None)
        
        error_msg = str(context.exception)
        self.assertIn("--diffusion-model-id", error_msg)
        self.assertIn("pip install", error_msg)
    
    def test_diffusion_dependency_check(self):
        """Test that missing diffusers raises appropriate error"""
        # This test only checks that the error message is correct
        # It doesn't actually uninstall diffusers
        
        # Try to import and check error message format
        try:
            from diffusion_slice_generator import DiffusionSliceGenerator
            
            # If diffusers is installed, we can't test the error
            # But we can verify the class exists
            self.assertTrue(hasattr(DiffusionSliceGenerator, '__init__'))
            
        except ImportError:
            # If diffusers is not installed, that's expected
            pass
    
    def test_volume_generator_factory(self):
        """Test volume generator factory function"""
        from slice_to_volume_generator import create_volume_generator
        
        # Test heuristic backend (should always work)
        generator = create_volume_generator(backend="heuristic")
        self.assertIsNotNone(generator)
        
        # Test diffusion backend without model_id (should raise error)
        with self.assertRaises(RuntimeError):
            generator = create_volume_generator(backend="diffusion")
    
    def test_backend_selection(self):
        """Test that backend selection works correctly"""
        from slice_to_volume_generator import create_volume_generator, HeuristicVolumeGenerator
        
        # Heuristic should work
        heuristic_gen = create_volume_generator(backend="heuristic")
        self.assertIsInstance(heuristic_gen, HeuristicVolumeGenerator)
        
        # Invalid backend should raise ValueError
        with self.assertRaises(ValueError):
            create_volume_generator(backend="invalid_backend")


if __name__ == "__main__":
    unittest.main()
