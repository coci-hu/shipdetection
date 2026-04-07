#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training script for YOLOv8 OBB with DRCBAM (Dynamic Rotation-aware CBAM) attention mechanism.

This script demonstrates how to train a YOLOv8 OBB model enhanced with DRCBAM modules
for improved oriented object detection performance.
"""

import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.models.yolo.obb.yolov8_obb_drcbam import create_yolov8_obb_drcbam
from ultralytics.utils import LOGGER
import os


def train_yolov8_obb_drcbam(data_yaml, epochs=100, imgsz=640, batch_size=16, device='auto'):
    """
    Train YOLOv8 OBB model with DRCBAM attention mechanism.
    
    Args:
        data_yaml (str): Path to dataset configuration file.
        epochs (int): Number of training epochs.
        imgsz (int): Input image size.
        batch_size (int): Batch size for training.
        device (str): Device to use for training.
    """
    
    # Create YOLOv8 OBB model with DRCBAM
    LOGGER.info("Creating YOLOv8 OBB model with DRCBAM attention mechanism...")
    model = create_yolov8_obb_drcbam(
        cfg='ultralytics/ultralytics/cfg/models/v8/yolov8n-obb-drcbam.yaml',
        ch=3,
        nc=None,  # Will be determined from data_yaml
        verbose=True
    )
    
    # Print model information
    LOGGER.info(f"Model created with {len(model.drcbam_modules)} DRCBAM attention modules")
    
    # Test model with dummy input
    LOGGER.info("Testing model with dummy input...")
    dummy_input = torch.randn(1, 3, imgsz, imgsz)
    with torch.no_grad():
        dummy_output = model(dummy_input)
        predicted_angles = model.get_predicted_angles()
        LOGGER.info(f"Model test successful. Output shapes: {[out.shape if hasattr(out, 'shape') else type(out) for out in dummy_output]}")
        if predicted_angles:
            LOGGER.info(f"Predicted angles from DRCBAM modules: {[angle.shape for angle in predicted_angles]}")
    
    # Training configuration
    train_args = {
        'data': data_yaml,
        'epochs': epochs,
        'imgsz': imgsz,
        'batch': batch_size,
        'device': device,
        'project': 'runs_train',
        'name': 'yolov8_obb_drcbam',
        'save': True,
        'save_period': 10,
        'cache': False,
        'workers': 8,
        'patience': 50,
        'lr0': 0.01,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        'pose': 12.0,
        'kobj': 2.0,
        'label_smoothing': 0.0,
        'nbs': 64,
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.0,
        'val': True,
        'plots': True,
        'verbose': True
    }
    
    # Start training
    LOGGER.info("Starting training with DRCBAM attention mechanism...")
    LOGGER.info(f"Training configuration: {train_args}")
    
    try:
        # Train the model
        results = model.train(**train_args)
        
        LOGGER.info("Training completed successfully!")
        LOGGER.info(f"Results saved to: {results.save_dir}")
        
        # Validate the model
        LOGGER.info("Running validation...")
        val_results = model.val()
        LOGGER.info(f"Validation results: {val_results}")
        
        return model, results, val_results
        
    except Exception as e:
        LOGGER.error(f"Training failed with error: {e}")
        raise


def main():
    """Main function to run the training script."""
    
    # Configuration
    data_yaml = "datasets/SSDD+(YOLO)/data.yaml"  # Update this path to your dataset
    epochs = 100
    imgsz = 640
    batch_size = 16
    device = 'auto'
    
    # Check if dataset exists
    if not os.path.exists(data_yaml):
        LOGGER.warning(f"Dataset file {data_yaml} not found. Please update the path.")
        LOGGER.info("Available datasets:")
        for root, dirs, files in os.walk("datasets"):
            for file in files:
                if file.endswith('.yaml'):
                    LOGGER.info(f"  - {os.path.join(root, file)}")
        return
    
    # Create output directory
    os.makedirs("runs_train", exist_ok=True)
    
    # Train the model
    try:
        model, results, val_results = train_yolov8_obb_drcbam(
            data_yaml=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch_size=batch_size,
            device=device
        )
        
        LOGGER.info("Training completed successfully!")
        LOGGER.info(f"Model saved with DRCBAM attention mechanism")
        
        # Save the trained model
        model_path = "yolov8_obb_drcbam_trained.pt"
        torch.save(model.state_dict(), model_path)
        LOGGER.info(f"Model weights saved to: {model_path}")
        
    except Exception as e:
        LOGGER.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()

