#!/usr/bin/env python3
"""
STEP 1: Setup Environment for T4 GPU Training
Run this first to install all dependencies and verify T4 GPU
"""

import os
import sys
import subprocess

def install_packages():
    """Install required packages optimized for T4 GPU"""
    print("🔧 Installing packages for T4 GPU training...")
    
    packages = [
        "torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118",
        "timm==0.9.12",
        "scikit-learn",
        "seaborn", 
        "matplotlib",
        "Pillow",
        "tqdm",
        "numpy",
        "pandas"
    ]
    
    for package in packages:
        print(f"Installing {package.split()[0]}...")
        result = subprocess.run([sys.executable, "-m", "pip", "install"] + package.split(), 
                              capture_output=True, text=True)
        if result.returncode != 0:
            print(f"❌ Failed to install {package}: {result.stderr}")
        else:
            print(f"✅ Successfully installed {package.split()[0]}")

def verify_t4_gpu():
    """Verify T4 GPU is available and working"""
    print("\n🔍 Verifying T4 GPU setup...")
    
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            
            print(f"✅ CUDA available: True")
            print(f"🚀 GPU: {gpu_name}")
            print(f"💾 GPU Memory: {gpu_memory:.1f} GB")
            print(f"🔢 CUDA Version: {torch.version.cuda}")
            
            # Test GPU with simple operation
            test_tensor = torch.randn(1000, 1000).cuda()
            result = torch.mm(test_tensor, test_tensor)
            print(f"✅ GPU test successful: {result.shape}")
            
            # Verify it's T4
            if "T4" in gpu_name:
                print("🎯 PERFECT! Tesla T4 GPU detected and working!")
                return True
            else:
                print(f"⚠️ Warning: Expected T4 but got {gpu_name}")
                return True
        else:
            print("❌ CUDA not available!")
            print("🔧 Fix: Runtime → Change runtime type → Hardware accelerator → GPU")
            return False
            
    except Exception as e:
        print(f"❌ GPU verification failed: {e}")
        return False

def verify_imports():
    """Verify all required imports work"""
    print("\n📦 Verifying package imports...")
    
    imports_to_test = [
        ("torch", "PyTorch"),
        ("torchvision", "TorchVision"), 
        ("timm", "TIMM"),
        ("sklearn", "Scikit-learn"),
        ("PIL", "Pillow"),
        ("tqdm", "TQDM"),
        ("matplotlib.pyplot", "Matplotlib")
    ]
    
    all_good = True
    for module, name in imports_to_test:
        try:
            __import__(module)
            print(f"✅ {name}")
        except ImportError:
            print(f"❌ {name} - FAILED")
            all_good = False
    
    return all_good

def setup_directories():
    """Create necessary directories"""
    print("\n📁 Setting up directories...")
    
    directories = [
        "datasets",
        "models", 
        "results",
        "logs"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created: {directory}/")

def main():
    """Main setup function"""
    print("=" * 60)
    print("🚀 T4 GPU ENVIRONMENT SETUP")
    print("=" * 60)
    
    # Install packages
    install_packages()
    
    # Verify T4 GPU
    gpu_ok = verify_t4_gpu()
    
    # Verify imports
    imports_ok = verify_imports()
    
    # Setup directories
    setup_directories()
    
    print("\n" + "=" * 60)
    if gpu_ok and imports_ok:
        print("✅ SETUP COMPLETE! T4 GPU ready for training.")
        print("📋 Next step: Run 02_dataset_setup_ai_generated.py")
    else:
        print("❌ SETUP INCOMPLETE!")
        if not gpu_ok:
            print("🔧 Enable GPU: Runtime → Change runtime type → Hardware accelerator → GPU")
        if not imports_ok:
            print("🔧 Restart runtime and try again")
    print("=" * 60)

if __name__ == "__main__":
    main()
