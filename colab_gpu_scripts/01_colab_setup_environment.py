#!/usr/bin/env python3
"""
Google Colab T4 GPU Setup for Deepfake Detection Training
Optimized for free tier limitations
"""

import os
import subprocess
import sys
from pathlib import Path

def setup_colab_environment():
    """Setup Google Colab environment for deepfake training"""
    print("🚀 SETTING UP GOOGLE COLAB T4 GPU ENVIRONMENT")
    print("=" * 50)
    
    # Check GPU availability
    print("📊 Checking GPU availability...")
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"✅ GPU Available: {gpu_name}")
            print(f"📊 GPU Memory: {gpu_memory:.1f} GB")
            
            if "T4" in gpu_name:
                print("🎯 T4 GPU detected - optimizing for 15GB memory")
                recommended_batch_size = 32
            else:
                print("⚠️  Non-T4 GPU detected - using conservative settings")
                recommended_batch_size = 16
        else:
            print("❌ No GPU available - this will be very slow!")
            recommended_batch_size = 8
    except ImportError:
        print("❌ PyTorch not available")
        recommended_batch_size = 8
    
    # Install required packages
    print("\n📦 Installing required packages...")
    packages = [
        "timm",           # For modern model architectures
        "albumentations",  # Advanced augmentations
        "opencv-python",   # Image processing
        "scikit-learn",    # Metrics and utilities
        "matplotlib",      # Plotting
        "seaborn",        # Better plots
        "tqdm",           # Progress bars
        "Pillow",         # Image handling
    ]
    
    for package in packages:
        print(f"Installing {package}...")
        subprocess.run([sys.executable, "-m", "pip", "install", package], 
                      capture_output=True, check=True)
    
    print("✅ All packages installed successfully!")
    
    # Setup directories
    print("\n📁 Setting up directory structure...")
    directories = [
        "datasets/140k_subset",
        "datasets/faceforensics_subset", 
        "datasets/unified_dataset",
        "models/checkpoints",
        "models/final",
        "logs",
        "results"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"Created: {directory}")
    
    # Mount Google Drive
    print("\n💾 Mounting Google Drive...")
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        print("✅ Google Drive mounted successfully!")
        
        # Create save directory in Drive
        drive_save_path = Path("/content/drive/MyDrive/Veritas_Models")
        drive_save_path.mkdir(exist_ok=True)
        print(f"📁 Created save directory: {drive_save_path}")
        
    except ImportError:
        print("⚠️  Not running in Colab - skipping Drive mount")
    
    # Create configuration
    config = {
        "gpu_available": torch.cuda.is_available() if 'torch' in locals() else False,
        "recommended_batch_size": recommended_batch_size,
        "max_epochs": 25,  # Increased for better training
        "early_stopping_patience": 3,
        "learning_rate": 1e-4,
        "weight_decay": 1e-5,
        "image_size": 224,
        "subset_size_140k": 10000,  # 10K images from 140K dataset
        "subset_size_faceforensics": 5000,  # 5K images from FaceForensics
        "train_split": 0.8,
        "val_split": 0.2
    }
    
    # Save configuration
    import json
    with open("colab_config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    print("\n✅ COLAB SETUP COMPLETE!")
    print(f"📊 Recommended batch size: {recommended_batch_size}")
    print(f"🎯 Max epochs: {config['max_epochs']}")
    print(f"📁 Configuration saved to: colab_config.json")
    
    return config

def check_colab_resources():
    """Check available resources in Colab"""
    print("\n🔍 RESOURCE CHECK")
    print("=" * 30)
    
    # Check RAM
    import psutil
    memory = psutil.virtual_memory()
    print(f"💾 Available RAM: {memory.available / (1024**3):.1f} GB")
    print(f"💾 Total RAM: {memory.total / (1024**3):.1f} GB")
    
    # Check disk space
    disk = psutil.disk_usage('.')
    print(f"💿 Available disk: {disk.free / (1024**3):.1f} GB")
    
    # Check GPU memory if available
    try:
        import torch
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"🎮 GPU Memory: {gpu_memory:.1f} GB")
            
            # Test GPU with dummy tensor
            dummy = torch.randn(1000, 1000).cuda()
            print("✅ GPU test successful")
            del dummy
            torch.cuda.empty_cache()
    except Exception as e:
        print(f"⚠️  GPU test failed: {e}")
    
    print("✅ Resource check complete")

if __name__ == "__main__":
    # Setup environment
    config = setup_colab_environment()
    
    # Check resources
    check_colab_resources()
    
    print("\n🎉 READY FOR TRAINING!")
    print("Next steps:")
    print("1. Upload your dataset zip files")
    print("2. Run dataset preparation scripts")
    print("3. Start training with optimized settings")
