#!/usr/bin/env python3
"""
Quick fix script to get deepfake_faces training working immediately
Handles common issues and starts training with safe settings
"""

import os
import sys
import torch
from pathlib import Path

def fix_and_train():
    """Fix common issues and start training"""
    print("🔧 QUICK FIX & TRAIN - DEEPFAKE FACES")
    print("=" * 50)
    
    # Step 1: Check GPU and clear memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"✅ GPU available: {torch.cuda.get_device_name(0)}")
        print(f"✅ GPU memory cleared")
    else:
        print("⚠️ No GPU available - using CPU")
    
    # Step 2: Check dataset
    dataset_path = Path('datasets/deepfake_faces')
    if not dataset_path.exists():
        print("❌ Dataset not found - checking alternatives...")
        
        # Check if any dataset exists
        datasets_dir = Path('datasets')
        if datasets_dir.exists():
            for item in datasets_dir.iterdir():
                if item.is_dir() and 'deepfake' in item.name.lower():
                    print(f"🔄 Found {item.name}, renaming to deepfake_faces...")
                    item.rename(dataset_path)
                    break
        
        if not dataset_path.exists():
            print("❌ No deepfake dataset found. Please upload deepfake_faces_dataset.zip first")
            return False
    
    print(f"✅ Dataset found: {dataset_path}")
    
    # Step 3: Start training with very safe settings
    print("\n🚀 Starting training with safe settings...")
    
    try:
        # Import training function
        sys.path.append('.')
        
        # Run training with minimal imports to avoid conflicts
        exec("""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
from pathlib import Path
import random
import time
from tqdm import tqdm

# Simple model for testing
class SimpleDeepfakeDetector(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision.models as models
        self.backbone = models.resnet18(pretrained=True)  # Smaller model
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)
    
    def forward(self, x):
        return self.backbone(x)

# Simple dataset
class SimpleDataset(Dataset):
    def __init__(self, root_dir, split='train'):
        self.samples = []
        split_dir = Path(root_dir) / split
        
        # Real images (label 0)
        real_dir = split_dir / 'real'
        if real_dir.exists():
            for img_path in list(real_dir.glob('*.jpg'))[:100]:  # Limit for testing
                self.samples.append((str(img_path), 0))
        
        # Fake images (label 1) 
        fake_dir = split_dir / 'fake'
        if fake_dir.exists():
            for img_path in list(fake_dir.glob('*.jpg'))[:100]:  # Limit for testing
                self.samples.append((str(img_path), 1))
        
        random.shuffle(self.samples)
        print(f"Loaded {len(self.samples)} samples for {split}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            image = transform(image)
            return image, torch.tensor(label, dtype=torch.float32)
        except:
            return torch.zeros(3, 224, 224), torch.tensor(0.0)

# Quick training
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load data
train_dataset = SimpleDataset('datasets/deepfake_faces', 'train')
val_dataset = SimpleDataset('datasets/deepfake_faces', 'val')

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

# Model
model = SimpleDeepfakeDetector().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("🚀 Starting quick training (10 epochs for testing)...")

best_val_acc = 0.0
for epoch in range(10):  # Quick test with 10 epochs
    # Train
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/10'):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images).squeeze()
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        predictions = torch.sigmoid(outputs) > 0.5
        train_correct += (predictions == labels.bool()).sum().item()
        train_total += labels.size(0)
    
    # Validate
    model.eval()
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images).squeeze()
            predictions = torch.sigmoid(outputs) > 0.5
            val_correct += (predictions == labels.bool()).sum().item()
            val_total += labels.size(0)
    
    train_acc = train_correct / train_total if train_total > 0 else 0
    val_acc = val_correct / val_total if val_total > 0 else 0
    
    print(f"Epoch {epoch+1}: Train Acc={train_acc:.3f}, Val Acc={val_acc:.3f}")
    
    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            'model_state_dict': model.state_dict(),
            'val_acc': val_acc,
            'epoch': epoch
        }, 'deepfake_faces_detector_best.pth')
        print(f"✅ New best model saved! Val Acc: {val_acc:.3f}")

# Save final model
torch.save({
    'model_state_dict': model.state_dict(),
    'best_val_acc': best_val_acc
}, 'deepfake_faces_detector_final.pth')

print(f"🎉 Quick training completed! Best Val Acc: {best_val_acc:.3f}")
print("📁 Files saved:")
print("  - deepfake_faces_detector_best.pth")
print("  - deepfake_faces_detector_final.pth")
""")
        
        return True
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return False

if __name__ == "__main__":
    if fix_and_train():
        print("\n✅ SUCCESS! You can now run the save script:")
        print("!python 04_save_deepfake_faces_to_drive.py")
    else:
        print("\n❌ FAILED! Check the error messages above")
