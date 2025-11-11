#!/usr/bin/env python3
"""
Quick fix for EfficientNetV2 pretrained weights error in Google Colab
Run this if you encounter the "No pretrained weights exist" error
"""

import torch
import torch.nn as nn

def test_available_models():
    """Test which models are available in the current environment"""
    print("🔍 Testing available models...")
    
    # Test timm models
    try:
        import timm
        print("✅ timm library available")
        
        # List of models to test
        models_to_test = [
            'efficientnetv2_s',
            'efficientnet_b3', 
            'efficientnet_b2',
            'efficientnet_b1', 
            'efficientnet_b0',
            'resnet50'
        ]
        
        available_models = []
        
        for model_name in models_to_test:
            try:
                print(f"Testing {model_name}...", end=" ")
                model = timm.create_model(model_name, pretrained=True, num_classes=1000)
                print("✅ Available")
                available_models.append(model_name)
                del model  # Free memory
            except Exception as e:
                print(f"❌ Not available: {str(e)[:50]}...")
        
        print(f"\n📊 Available models: {available_models}")
        return available_models
        
    except ImportError:
        print("❌ timm not available")
        return []

def test_torchvision_models():
    """Test torchvision models as fallback"""
    print("\n🔍 Testing torchvision models...")
    
    try:
        import torchvision.models as models
        
        # Test ResNet50
        try:
            model = models.resnet50(pretrained=True)
            print("✅ ResNet50 available")
            del model
            return True
        except Exception as e:
            print(f"❌ ResNet50 failed: {e}")
            return False
            
    except ImportError:
        print("❌ torchvision not available")
        return False

def create_simple_model():
    """Create a simple CNN model if pretrained models fail"""
    print("\n🔧 Creating simple CNN model...")
    
    class SimpleCNN(nn.Module):
        def __init__(self, num_classes=1, dropout_rate=0.3):
            super().__init__()
            
            self.features = nn.Sequential(
                # Block 1
                nn.Conv2d(3, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                
                # Block 2
                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                
                # Block 3
                nn.Conv2d(128, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                
                # Block 4
                nn.Conv2d(256, 512, 3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
            )
            
            self.classifier = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Dropout(dropout_rate),
                nn.Linear(512, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate * 0.5),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate * 0.3),
                nn.Linear(128, num_classes)
            )
        
        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x
    
    model = SimpleCNN()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ Simple CNN created with {total_params:,} parameters")
    
    return model

def fix_training_script():
    """Create a fixed version of the training script"""
    print("\n🔧 Creating fixed training script...")
    
    # Test what's available
    available_timm_models = test_available_models()
    torchvision_available = test_torchvision_models()
    
    if available_timm_models:
        best_model = available_timm_models[0]
        print(f"✅ Will use {best_model} from timm")
        model_code = f"""
# Use this model definition in your training script:
try:
    import timm
    model = timm.create_model('{best_model}', pretrained=True, num_classes=1)
    print("✅ Using {best_model}")
except:
    # Fallback to ResNet50
    import torchvision.models as models
    model = models.resnet50(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 1)
    print("✅ Using ResNet50 fallback")
"""
    elif torchvision_available:
        print("✅ Will use ResNet50 from torchvision")
        model_code = """
# Use this model definition in your training script:
import torchvision.models as models
model = models.resnet50(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, 1)
print("✅ Using ResNet50")
"""
    else:
        print("✅ Will use simple CNN")
        model_code = """
# Use the SimpleCNN class from fix_model_error.py
model = SimpleCNN(num_classes=1)
print("✅ Using Simple CNN")
"""
    
    print("\n📋 Recommended model code:")
    print(model_code)
    
    return model_code

def main():
    """Main function"""
    print("=" * 60)
    print("🔧 MODEL ERROR FIX UTILITY")
    print("=" * 60)
    
    print("This script will help diagnose and fix the model loading error.")
    print("Run this before your training script to see what models are available.\n")
    
    # Test models
    fix_training_script()
    
    print("\n" + "=" * 60)
    print("✅ DIAGNOSIS COMPLETE")
    print("=" * 60)
    print("📋 Next steps:")
    print("1. Use the recommended model code above")
    print("2. Or run the updated 03_train_model.py (already fixed)")
    print("3. Training should work with the available models")

if __name__ == "__main__":
    main()
