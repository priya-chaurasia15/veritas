#!/usr/bin/env python3
"""
Debug script to check why deepfake_faces training is failing
Run this before training to identify issues
"""

import os
import torch
from pathlib import Path

def check_environment():
    """Check basic environment setup"""
    print("🔍 ENVIRONMENT CHECK")
    print("=" * 40)
    
    # Check CUDA
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Check imports
    try:
        import timm
        print(f"✅ timm version: {timm.__version__}")
    except ImportError:
        print("❌ timm not available")
    
    try:
        import torchvision
        print(f"✅ torchvision version: {torchvision.__version__}")
    except ImportError:
        print("❌ torchvision not available")

def check_dataset():
    """Check if deepfake_faces dataset exists and is properly structured"""
    print("\n📁 DATASET CHECK")
    print("=" * 40)
    
    dataset_path = Path('datasets/deepfake_faces')
    
    if not dataset_path.exists():
        print(f"❌ Dataset not found at: {dataset_path}")
        
        # Check what's in datasets folder
        datasets_dir = Path('datasets')
        if datasets_dir.exists():
            print("📂 Contents of datasets/ folder:")
            for item in datasets_dir.iterdir():
                print(f"  - {item.name}")
        else:
            print("❌ datasets/ folder doesn't exist")
        return False
    
    print(f"✅ Dataset found at: {dataset_path}")
    
    # Check structure
    required_dirs = ['train/real', 'train/fake', 'val/real', 'val/fake']
    for dir_path in required_dirs:
        full_path = dataset_path / dir_path
        if full_path.exists():
            count = len(list(full_path.glob('*')))
            print(f"✅ {dir_path}: {count} files")
        else:
            print(f"❌ {dir_path}: NOT FOUND")
            return False
    
    return True

def test_model_creation():
    """Test if model can be created"""
    print("\n🤖 MODEL CREATION TEST")
    print("=" * 40)
    
    try:
        import torch.nn as nn
        
        # Try simple ResNet50 first
        try:
            import torchvision.models as models
            model = models.resnet50(pretrained=True)
            model.fc = nn.Linear(model.fc.in_features, 1)
            print("✅ ResNet50 model created successfully")
            del model
            return True
        except Exception as e:
            print(f"❌ ResNet50 creation failed: {e}")
            return False
            
    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        return False

def test_data_loading():
    """Test if data can be loaded"""
    print("\n📊 DATA LOADING TEST")
    print("=" * 40)
    
    dataset_path = Path('datasets/deepfake_faces')
    if not dataset_path.exists():
        print("❌ Cannot test - dataset not found")
        return False
    
    try:
        from PIL import Image
        import torchvision.transforms as transforms
        
        # Find a sample image
        train_real = dataset_path / 'train' / 'real'
        if train_real.exists():
            images = list(train_real.glob('*.jpg'))
            if images:
                sample_image = images[0]
                
                # Try to load and transform
                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor()
                ])
                
                img = Image.open(sample_image).convert('RGB')
                tensor = transform(img)
                print(f"✅ Successfully loaded sample image: {sample_image.name}")
                print(f"✅ Image tensor shape: {tensor.shape}")
                return True
            else:
                print("❌ No .jpg files found in train/real")
                return False
        else:
            print("❌ train/real directory not found")
            return False
            
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        return False

def run_mini_training_test():
    """Run a very small training test to see if everything works"""
    print("\n🧪 MINI TRAINING TEST")
    print("=" * 40)
    
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset
        
        # Create dummy data
        dummy_images = torch.randn(10, 3, 224, 224)
        dummy_labels = torch.randint(0, 2, (10,)).float()
        
        dataset = TensorDataset(dummy_images, dummy_labels)
        dataloader = DataLoader(dataset, batch_size=2)
        
        # Create simple model
        model = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(3, 1)
        )
        
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Run one training step
        for images, labels in dataloader:
            optimizer.zero_grad()
            outputs = model(images).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            break
        
        print("✅ Mini training test passed")
        print(f"✅ Loss: {loss.item():.4f}")
        return True
        
    except Exception as e:
        print(f"❌ Mini training test failed: {e}")
        return False

def main():
    """Run all diagnostic tests"""
    print("🔧 DEEPFAKE FACES TRAINING DIAGNOSTIC")
    print("=" * 50)
    
    results = {
        'environment': check_environment(),
        'dataset': check_dataset(), 
        'model': test_model_creation(),
        'data_loading': test_data_loading(),
        'mini_training': run_mini_training_test()
    }
    
    print("\n📋 DIAGNOSTIC SUMMARY")
    print("=" * 50)
    
    all_passed = True
    for test, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{test.upper()}: {status}")
        if not passed:
            all_passed = False
    
    print("\n💡 RECOMMENDATIONS")
    print("=" * 50)
    
    if not results['dataset']:
        print("1. ❌ DATASET ISSUE:")
        print("   - Run: !python 02_dataset_setup_deepfake_faces.py")
        print("   - Make sure deepfake_faces_dataset.zip is uploaded")
        print("   - Check dataset extraction completed successfully")
    
    if not results['environment']:
        print("2. ❌ ENVIRONMENT ISSUE:")
        print("   - Run: !python 01_setup_environment.py")
        print("   - Restart runtime if needed")
        print("   - Enable GPU in runtime settings")
    
    if not results['model'] or not results['mini_training']:
        print("3. ❌ MODEL/TRAINING ISSUE:")
        print("   - Check GPU memory availability")
        print("   - Try reducing batch size in training script")
        print("   - Restart Colab runtime")
    
    if all_passed:
        print("✅ ALL TESTS PASSED!")
        print("🚀 You can now run: !python 03_train_deepfake_faces.py")
    else:
        print("❌ SOME TESTS FAILED - Fix issues above before training")

if __name__ == "__main__":
    main()
