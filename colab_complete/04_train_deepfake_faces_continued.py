#!/usr/bin/env python3
"""
STEP 4: Continue Training on Deepfake Faces Dataset
Load AI Generated model and continue training on deepfake_faces dataset
"""

import os
import sys
import time
import json
import random
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

class EfficientNetDeepfakeDetector(nn.Module):
    """Same model architecture as AI Generated training"""
    
    def __init__(self, pretrained=True, num_classes=1, dropout_rate=0.3):
        super().__init__()
        
        try:
            import timm
            # Try EfficientNet models in order of preference
            models_to_try = ['efficientnet_b2', 'efficientnet_b1', 'efficientnet_b0']
            
            model_loaded = False
            for model_name in models_to_try:
                try:
                    print(f"Trying {model_name}...")
                    self.backbone = timm.create_model(model_name, pretrained=pretrained)
                    feature_dim = self.backbone.classifier.in_features
                    self.backbone.classifier = nn.Identity()
                    print(f"✅ Using {model_name} backbone")
                    model_loaded = True
                    break
                except:
                    continue
            
            if not model_loaded:
                raise ImportError("No EfficientNet available")
                
        except (ImportError, RuntimeError):
            print("⚠️ Using ResNet50 as fallback")
            import torchvision.models as models
            self.backbone = models.resnet50(pretrained=pretrained)
            feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 4),
            nn.ReLU(),
            nn.Linear(feature_dim // 4, feature_dim),
            nn.Sigmoid()
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.3),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        attention_weights = self.attention(features)
        attended_features = features * attention_weights
        output = self.classifier(attended_features)
        return output

class DeepfakeFacesDataset(Dataset):
    """Dataset class for deepfake faces"""
    
    def __init__(self, root_dir, transform=None, split='train'):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.split = split
        self.samples = []
        self._load_samples()
        print(f"Loaded {len(self.samples)} samples for {split}")
    
    def _load_samples(self):
        split_dir = self.root_dir / self.split
        
        # Real images (label 0)
        real_dir = split_dir / 'real'
        if real_dir.exists():
            for img_path in real_dir.glob('*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    self.samples.append((str(img_path), 0))
        
        # Fake images (label 1)
        fake_dir = split_dir / 'fake'
        if fake_dir.exists():
            for img_path in fake_dir.glob('*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    self.samples.append((str(img_path), 1))
        
        random.shuffle(self.samples)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, torch.tensor(label, dtype=torch.float32)
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            dummy_image = torch.zeros(3, 224, 224)
            return dummy_image, torch.tensor(0.0, dtype=torch.float32)

def get_transforms():
    """Get transforms for deepfake faces"""
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def load_ai_generated_model(device):
    """Load the trained AI Generated model"""
    print("📥 Loading AI Generated model...")
    
    model_path = 'ai_generated_model_best.pth'
    if not Path(model_path).exists():
        print(f"❌ AI Generated model not found: {model_path}")
        print("Please run 03_train_ai_generated.py first")
        return None, None
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    # Create model with same architecture
    model = EfficientNetDeepfakeDetector(
        pretrained=False,  # Don't load pretrained weights
        num_classes=1,
        dropout_rate=checkpoint['config']['dropout_rate']
    )
    
    # Load trained weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"✅ Loaded AI Generated model (Val Acc: {checkpoint['val_acc']:.4f})")
    print(f"📊 Model trained for {checkpoint['epoch']} epochs on AI Generated dataset")
    
    return model, checkpoint

def train_deepfake_faces_continued():
    """Continue training on deepfake faces dataset"""
    print("🚀 Starting Deepfake Faces Continued Training...")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        torch.cuda.empty_cache()  # Clear GPU memory
    else:
        print("❌ GPU not available! Please enable GPU in runtime settings.")
        return
    
    # Load AI Generated model
    model, ai_checkpoint = load_ai_generated_model(device)
    if model is None:
        return
    
    # Check deepfake faces dataset
    dataset_path = 'datasets/deepfake_faces'
    if not Path(dataset_path).exists():
        print(f"❌ Dataset not found at {dataset_path}")
        print("Please run 02_dataset_setup_deepfake_faces.py first")
        return
    
    # Configuration for continued training
    config = {
        'dataset_path': dataset_path,
        'epochs': 50,  # 50 epochs on deepfake faces
        'batch_size': 24,  # Slightly smaller for face dataset
        'learning_rate': 0.0005,  # Lower LR for fine-tuning
        'weight_decay': 0.01,
        'dropout_rate': 0.3,
        'patience': 15,
        'previous_dataset': 'ai_generated',
        'previous_val_acc': ai_checkpoint['val_acc']
    }
    
    print(f"Continued training configuration: {config}")
    
    # Data transforms and loaders
    train_transform, val_transform = get_transforms()
    
    train_dataset = DeepfakeFacesDataset(config['dataset_path'], train_transform, 'train')
    val_dataset = DeepfakeFacesDataset(config['dataset_path'], val_transform, 'val')
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['batch_size'], 
        shuffle=True, 
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['batch_size'], 
        shuffle=False, 
        num_workers=2,
        pin_memory=True
    )
    
    # Loss and optimizer (lower learning rate for fine-tuning)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-7
    )
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [], 
        'val_loss': [], 'val_acc': [],
        'learning_rates': []
    }
    
    best_val_acc = 0.0
    patience_counter = 0
    start_time = time.time()
    
    print(f"\n🎯 Continuing training on Deepfake Faces for {config['epochs']} epochs...")
    print(f"📊 Starting from AI Generated model (Val Acc: {config['previous_val_acc']:.4f})")
    print("-" * 60)
    
    # Training loop
    for epoch in range(config['epochs']):
        epoch_start = time.time()
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config["epochs"]} [Train]')
        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            predictions = torch.sigmoid(outputs) > 0.5
            train_correct += (predictions == labels.bool()).sum().item()
            train_total += labels.size(0)
            
            # Update progress bar
            current_acc = train_correct / train_total
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{current_acc:.4f}',
                'LR': f'{optimizer.param_groups[0]["lr"]:.6f}'
            })
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{config["epochs"]} [Val]')
            for images, labels in val_pbar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images).squeeze()
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                predictions = torch.sigmoid(outputs) > 0.5
                val_correct += (predictions == labels.bool()).sum().item()
                val_total += labels.size(0)
                
                current_acc = val_correct / val_total
                val_pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{current_acc:.4f}'
                })
        
        # Calculate metrics
        train_loss_avg = train_loss / len(train_loader)
        val_loss_avg = val_loss / len(val_loader)
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        
        # Update history
        history['train_loss'].append(train_loss_avg)
        history['val_loss'].append(val_loss_avg)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['learning_rates'].append(optimizer.param_groups[0]['lr'])
        
        # Update scheduler
        scheduler.step()
        
        # Print epoch summary
        epoch_time = time.time() - epoch_start
        print(f"\nEpoch {epoch+1}/{config['epochs']} Summary:")
        print(f"  Train: Loss={train_loss_avg:.4f}, Acc={train_acc:.4f}")
        print(f"  Val:   Loss={val_loss_avg:.4f}, Acc={val_acc:.4f}")
        print(f"  Time: {epoch_time:.1f}s, LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'config': config,
                'history': history,
                'dataset': 'deepfake_faces_continued',
                'previous_training': {
                    'dataset': 'ai_generated',
                    'val_acc': config['previous_val_acc']
                }
            }, 'deepfake_faces_continued_best.pth')
            
            print(f"  ✅ New best combined model saved! Val Acc: {val_acc:.4f}")
        else:
            patience_counter += 1
            print(f"  📊 Best Val Acc: {best_val_acc:.4f} (patience: {patience_counter}/{config['patience']})")
        
        # Early stopping
        if patience_counter >= config['patience']:
            print(f"\n⏹️ Early stopping triggered at epoch {epoch+1}")
            break
        
        print("-" * 60)
    
    # Training completed
    total_time = time.time() - start_time
    print(f"\n🎉 Deepfake Faces continued training completed!")
    print(f"Total time: {total_time/3600:.2f} hours")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"📊 Model now trained on both AI Generated + Deepfake Faces datasets")
    
    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'history': history,
        'best_val_acc': best_val_acc,
        'total_time_hours': total_time / 3600,
        'dataset': 'deepfake_faces_continued',
        'training_sequence': ['ai_generated', 'deepfake_faces'],
        'previous_training': {
            'dataset': 'ai_generated',
            'val_acc': config['previous_val_acc']
        }
    }, 'deepfake_faces_continued_final.pth')
    
    # Plot training history
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Deepfake Faces Continued - Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 3, 2)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.title('Deepfake Faces Continued - Training Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 3, 3)
    plt.plot(history['learning_rates'])
    plt.title('Learning Rate Schedule')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('deepfake_faces_continued_training_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\n📊 Deepfake Faces continued training results saved:")
    print(f"  - Best model: deepfake_faces_continued_best.pth")
    print(f"  - Final model: deepfake_faces_continued_final.pth")
    print(f"  - Training plot: deepfake_faces_continued_training_results.png")
    print(f"\n📋 Next step: Run 06_save_final_model.py")

def main():
    """Main function"""
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)
    
    print("=" * 60)
    print("🚀 DEEPFAKE FACES CONTINUED TRAINING - T4 GPU")
    print("=" * 60)
    
    train_deepfake_faces_continued()

if __name__ == "__main__":
    main()
