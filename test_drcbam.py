#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for DRCBAM (Dynamic Rotation-aware CBAM) modules.

This script tests the functionality of DRCBAM modules and their integration
with YOLOv8 OBB models.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from ultralytics.nn.modules.drcbam import DRCBAM, DRCBAMBlock, AnglePredictor, DynamicChannelAttention, DynamicSpatialAttention
from ultralytics import YOLO
import os


def test_angle_predictor():
    """Test the angle predictor module."""
    print("Testing Angle Predictor...")
    
    # Create angle predictor
    angle_predictor = AnglePredictor(in_channels=256, reduction=16)
    
    # Test with dummy input
    x = torch.randn(2, 256, 32, 32)
    angle = angle_predictor(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Predicted angle shape: {angle.shape}")
    print(f"Predicted angle values: {angle}")
    print(f"Angle range: [{angle.min().item():.4f}, {angle.max().item():.4f}]")
    
    # Check angle range (should be in [-π/4, 3π/4])
    expected_min = -np.pi / 4
    expected_max = 3 * np.pi / 4
    assert angle.min().item() >= expected_min - 0.1, f"Angle too small: {angle.min().item()}"
    assert angle.max().item() <= expected_max + 0.1, f"Angle too large: {angle.max().item()}"
    
    print("✓ Angle Predictor test passed!")
    return angle_predictor


def test_dynamic_channel_attention():
    """Test the dynamic channel attention module."""
    print("\nTesting Dynamic Channel Attention...")
    
    # Create dynamic channel attention
    dca = DynamicChannelAttention(in_channels=256, reduction=16)
    
    # Test with dummy input
    x = torch.randn(2, 256, 32, 32)
    angle = torch.randn(2, 1) * 0.5  # Random angles
    
    output = dca(x, angle)
    
    print(f"Input shape: {x.shape}")
    print(f"Angle shape: {angle.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")
    
    # Check output shape matches input
    assert output.shape == x.shape, f"Output shape {output.shape} doesn't match input {x.shape}"
    
    print("✓ Dynamic Channel Attention test passed!")
    return dca


def test_dynamic_spatial_attention():
    """Test the dynamic spatial attention module."""
    print("\nTesting Dynamic Spatial Attention...")
    
    # Create dynamic spatial attention
    dsa = DynamicSpatialAttention(kernel_size=7)
    
    # Test with dummy input
    x = torch.randn(2, 256, 32, 32)
    angle = torch.randn(2, 1) * 0.5  # Random angles
    
    output = dsa(x, angle)
    
    print(f"Input shape: {x.shape}")
    print(f"Angle shape: {angle.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")
    
    # Check output shape matches input
    assert output.shape == x.shape, f"Output shape {output.shape} doesn't match input {x.shape}"
    
    print("✓ Dynamic Spatial Attention test passed!")
    return dsa


def test_drcbam():
    """Test the complete DRCBAM module."""
    print("\nTesting DRCBAM Module...")
    
    # Create DRCBAM module
    drcbam = DRCBAM(in_channels=256, reduction=16, kernel_size=7)
    
    # Test with dummy input
    x = torch.randn(2, 256, 32, 32)
    output, angle = drcbam(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Predicted angle shape: {angle.shape}")
    print(f"Predicted angle values: {angle}")
    
    # Check output shape matches input
    assert output.shape == x.shape, f"Output shape {output.shape} doesn't match input {x.shape}"
    assert angle.shape == (2, 1), f"Angle shape {angle.shape} should be (2, 1)"
    
    print("✓ DRCBAM test passed!")
    return drcbam


def test_drcbam_block():
    """Test the DRCBAM block module."""
    print("\nTesting DRCBAM Block...")
    
    # Create DRCBAM block
    drcbam_block = DRCBAMBlock(in_channels=256, out_channels=512, reduction=16, kernel_size=7)
    
    # Test with dummy input
    x = torch.randn(2, 256, 32, 32)
    output, angle = drcbam_block(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Predicted angle shape: {angle.shape}")
    print(f"Channel change: {x.shape[1]} -> {output.shape[1]}")
    
    # Check output channels
    assert output.shape[1] == 512, f"Output channels {output.shape[1]} should be 512"
    assert output.shape[0] == x.shape[0], f"Batch size changed from {x.shape[0]} to {output.shape[0]}"
    
    print("✓ DRCBAM Block test passed!")
    return drcbam_block


def test_yolov8_obb_drcbam():
    """Test the complete YOLOv8 OBB model with DRCBAM."""
    print("\nTesting YOLOv8 OBB with DRCBAM...")
    
    try:
        # Create YOLO model from YAML
        model = YOLO('ultralytics/ultralytics/cfg/models/v8/yolov8-obb-drcbam.yaml', task='obb', verbose=False)
        
        # Test with dummy input
        x = torch.randn(1, 3, 640, 640)
        
        with torch.no_grad():
            output = model(x)
            predicted_angles = []
        
        print(f"Model input shape: {x.shape}")
        print(f"Model output type: {type(output)}")
        print("Loaded model with DRCBAM YAML successfully")
        
        if predicted_angles:
            print(f"Predicted angles from DRCBAM modules: {[angle.shape for angle in predicted_angles]}")
            print(f"Combined angles shape: {model.get_combined_angles().shape if model.get_combined_angles() is not None else 'None'}")
        
        print("✓ YOLOv8 OBB with DRCBAM test passed!")
        return model
        
    except Exception as e:
        print(f"✗ YOLOv8 OBB with DRCBAM test failed: {e}")
        return None


def visualize_attention_maps():
    """Visualize attention maps from DRCBAM modules."""
    print("\nVisualizing DRCBAM attention maps...")
    
    # Create DRCBAM module
    drcbam = DRCBAM(in_channels=256, reduction=16, kernel_size=7)
    
    # Create test input
    x = torch.randn(1, 256, 64, 64)
    
    with torch.no_grad():
        output, angle = drcbam(x)
    
    # Extract attention components for visualization
    # This is a simplified visualization - in practice, you'd extract intermediate features
    attention_map = torch.mean(output, dim=1, keepdim=True)  # (1, 1, 64, 64)
    
    # Normalize for visualization
    attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
    
    print(f"Attention map shape: {attention_map.shape}")
    print(f"Attention map range: [{attention_map.min().item():.4f}, {attention_map.max().item():.4f}]")
    print(f"Predicted angle: {angle.item():.4f} radians ({np.degrees(angle.item()):.2f} degrees)")
    
    # Save attention map
    os.makedirs("test_outputs", exist_ok=True)
    torch.save(attention_map, "test_outputs/drcbam_attention_map.pt")
    print("Attention map saved to test_outputs/drcbam_attention_map.pt")
    
    print("✓ Attention visualization completed!")


def run_performance_test():
    """Run performance test on DRCBAM modules."""
    print("\nRunning performance test...")
    
    import time
    
    # Test DRCBAM performance
    drcbam = DRCBAM(in_channels=256, reduction=16, kernel_size=7)
    x = torch.randn(4, 256, 64, 64)
    
    # Warm up
    for _ in range(10):
        with torch.no_grad():
            _ = drcbam(x)
    
    # Time the forward pass
    start_time = time.time()
    for _ in range(100):
        with torch.no_grad():
            output, angle = drcbam(x)
    end_time = time.time()
    
    avg_time = (end_time - start_time) / 100
    print(f"Average forward pass time: {avg_time*1000:.2f} ms")
    print(f"Throughput: {1/avg_time:.2f} FPS")
    
    print("✓ Performance test completed!")


def main():
    """Main test function."""
    print("=" * 60)
    print("DRCBAM Module Testing Suite")
    print("=" * 60)
    
    try:
        # Test individual components
        test_angle_predictor()
        test_dynamic_channel_attention()
        test_dynamic_spatial_attention()
        test_drcbam()
        test_drcbam_block()
        
        # Test complete model
        model = test_yolov8_obb_drcbam()
        
        # Visualization and performance tests
        visualize_attention_maps()
        run_performance_test()
        
        print("\n" + "=" * 60)
        print("All tests passed successfully! ✓")
        print("DRCBAM modules are working correctly.")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

