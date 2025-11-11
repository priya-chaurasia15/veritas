#!/usr/bin/env python3
"""
Google Colab Environment Setup Script
Run this first to install all dependencies and check GPU availability
"""

import os
import sys
import subprocess

def install_packages():
    """Install required packages for training"""
    print("🔧 Installing required packages...")
    
    packages = [
        "torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118",
        "timm",
        "scikit-learn",
        "seaborn",
        "matplotlib",
        "Pillow",
        "tqdm",
        "numpy",
        "pandas"
    ]
    
    for package in packages:
        print(f"Installing {package}...")
        result = subprocess.run([sys.executable, "-m", "pip", "install"] + package.split(), 
                              capture_output=True, text=True)
        if result.returncode != 0:
            print(f"❌ Failed to install {package}: {result.stderr}")
        else:
            print(f"✅ Successfully installed {package}")

def check_environment():
    """Check GPU availability and environment"""
    print("\n🔍 Checking environment...")
    
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        print(f"✅ CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"🚀 GPU: {torch.cuda.get_device_name(0)}")
            print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            print(f"🔢 CUDA Version: {torch.version.cuda}")
        else:
            print("⚠️ GPU not available! Make sure to enable GPU in Runtime settings.")
            print("Go to: Runtime → Change runtime type → Hardware accelerator → GPU")
        
        # Check other imports
        import timm
        import sklearn
        print(f"✅ timm version: {timm.__version__}")
        print(f"✅ scikit-learn version: {sklearn.__version__}")
        
        return torch.cuda.is_available()
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def setup_directories():
    """Create necessary directories"""
    print("\n📁 Setting up directories...")
    
    directories = [
        "datasets",
        "models",
        "logs",
        "results"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")

def main():
    """Main setup function"""
    print("=" * 60)
    print("🚀 VERITAS DEEPFAKE DETECTION - COLAB SETUP")
    print("=" * 60)
    
    # Install packages
    install_packages()
    
    # Check environment
    gpu_available = check_environment()
    
    # Setup directories
    setup_directories()
    
    print("\n" + "=" * 60)
    if gpu_available:
        print("✅ SETUP COMPLETE! GPU is available for training.")
        print("📋 Next steps:")
        print("   1. Upload your dataset zip file")
        print("   2. Run 02_dataset_setup.py")
        print("   3. Run 03_train_model.py")
    else:
        print("⚠️ SETUP COMPLETE but GPU not available!")
        print("📋 Enable GPU: Runtime → Change runtime type → Hardware accelerator → GPU")
        print("   Then re-run this script.")
    print("=" * 60)

if __name__ == "__main__":
    main()
