#!/usr/bin/env python3
"""
Calibrated Training Script for 140K Dataset on Google Colab T4 GPU
Addresses previous calibration issues with proper output scaling
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms
import json
import time
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

class CalibratedDeepfakeDetector(nn.Module):
    """
    ResNeXt-50 based detector with proper calibration
    Addresses the negative value issues from previous training
    """
    
    def __init__(self, pretrained=True, num_classes=1, dropout_rate=0.3):
        super().__init__()
        
        # Use ResNeXt-50 for better performance than EfficientNet on this task
        import torchvision.models as models
        self.backbone = models.resnext50_32x4d(pretrained=pretrained)
        feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        print(f"Using ResNeXt-50 backbone with {feature_dim} features")
        
        # Attention mechanism for better feature focus
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim // 4, feature_dim),
            nn.Sigmoid()
        )
        
        # Properly calibrated classifier to avoid extreme negative values
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.7),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.3),
            nn.Linear(64, num_classes)
        )
        
        # Initialize final layer with smaller weights to prevent extreme outputs
        nn.init.xavier_uniform_(self.classifier[-1].weight, gain=0.1)
        nn.init.constant_(self.classifier[-1].bias, 0.0)
    
    def forward(self, x):
        # Extract features
        features = self.backbone(x)
        
        # Apply attention
        attention_weights = self.attention(features)
        attended_features = features * attention_weights
        
        # Classify with controlled output range
        logits = self.classifier(attended_features)
        
        # Clamp logits to prevent extreme values that cause sigmoid saturation
        logits = torch.clamp(logits, min=-10, max=10)
        
        return logits

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def get_calibrated_transforms():
    """Get transforms optimized for calibrated training"""
    
    # Training transforms with moderate augmentation
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Validation transforms
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def calibrated_accuracy(outputs, targets, threshold=0.5):
    """Calculate accuracy with proper calibration"""
    probs = torch.sigmoid(outputs)
    predictions = (probs > threshold).float()
    correct = (predictions == targets).float()
    return correct.mean().item()

def analyze_output_distribution(outputs, targets, epoch):
    """Analyze output distribution to check calibration"""
    with torch.no_grad():
        logits = outputs.cpu().numpy()
        probs = torch.sigmoid(outputs).cpu().numpy()
        targets_np = targets.cpu().numpy()
        
        real_logits = logits[targets_np == 0]
        fake_logits = logits[targets_np == 1]
        
        print(f"Epoch {epoch} Output Analysis:")
        print(f"  Real images - Logits: [{real_logits.min():.3f}, {real_logits.max():.3f}], Mean: {real_logits.mean():.3f}")
        print(f"  Fake images - Logits: [{fake_logits.min():.3f}, {fake_logits.max():.3f}], Mean: {fake_logits.mean():.3f}")
        print(f"  Probability range: [{probs.min():.3f}, {probs.max():.3f}]")

def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch with calibration monitoring"""
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    total_samples = 0
    
    all_outputs = []
    all_targets = []
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.float().to(device)
        
        optimizer.zero_grad()
        output = model(data).squeeze()
        loss = criterion(output, target)
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        running_acc += calibrated_accuracy(output, target)
        total_samples += 1
        
        # Collect outputs for analysis
        all_outputs.append(output.detach())
        all_targets.append(target.detach())
        
        if batch_idx % 50 == 0:
            print(f'Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}, Acc: {calibrated_accuracy(output, target):.3f}')
    
    # Analyze output distribution every few epochs
    if epoch % 3 == 0:
        all_outputs = torch.cat(all_outputs)
        all_targets = torch.cat(all_targets)
        analyze_output_distribution(all_outputs, all_targets, epoch)
    
    epoch_loss = running_loss / total_samples
    epoch_acc = running_acc / total_samples
    
    return epoch_loss, epoch_acc

def validate_epoch(model, val_loader, criterion, device):
    """Validate with detailed calibration analysis"""
    model.eval()
    val_loss = 0.0
    val_acc = 0.0
    total_samples = 0
    
    all_outputs = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.float().to(device)
            output = model(data).squeeze()
            loss = criterion(output, target)
            
            val_loss += loss.item()
            val_acc += calibrated_accuracy(output, target)
            total_samples += 1
            
            # Store for detailed analysis
            all_outputs.append(output)
            all_targets.append(target)
            all_probs.append(torch.sigmoid(output))
    
    # Detailed validation analysis
    all_outputs = torch.cat(all_outputs)
    all_targets = torch.cat(all_targets)
    all_probs = torch.cat(all_probs)
    
    # Calculate metrics at different thresholds
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    print("\nValidation Threshold Analysis:")
    for thresh in thresholds:
        acc = calibrated_accuracy(all_outputs, all_targets, thresh)
        print(f"  Threshold {thresh}: Accuracy = {acc:.3f}")
    
    val_loss /= total_samples
    val_acc /= total_samples
    
    return val_loss, val_acc, all_probs.cpu().numpy(), all_targets.cpu().numpy()

def setup_training():
    """Setup training environment"""
    print("🚀 SETTING UP CALIBRATED 140K TRAINING")
    print("=" * 40)
    
    # Auto-detect dataset path
    dataset_path = None
    
    # Check config first
    try:
        with open("colab_config.json", "r") as f:
            config = json.load(f)
            if "dataset_path" in config:
                dataset_path = Path(config["dataset_path"])
                print(f"📁 Found dataset path in config: {dataset_path}")
    except FileNotFoundError:
        print("⚠️  No config found, searching for dataset...")
    
    # If not in config, search for dataset directories
    if not dataset_path or not dataset_path.exists():
        possible_paths = [
            Path("datasets/balanced_colab_final"),
            Path("datasets/140k_corrected_balanced"),
            Path("datasets/140k_subset"),
            Path("datasets/140k_optimized_colab"),
            Path("balanced_colab_final"),
            Path("140k_corrected_balanced")
        ]
        
        for path in possible_paths:
            if path.exists() and (path / "train").exists() and (path / "val").exists():
                dataset_path = path
                print(f"✅ Auto-detected dataset: {dataset_path}")
                break
    
    if not dataset_path or not dataset_path.exists():
        print("❌ Dataset not found. Available directories:")
        datasets_dir = Path("datasets")
        if datasets_dir.exists():
            for item in datasets_dir.iterdir():
                if item.is_dir():
                    print(f"  - {item}")
        print("❌ Please run dataset upload/preparation first.")
        return None, None, None, None
    
    # Load configuration
    try:
        with open("colab_config.json", "r") as f:
            config = json.load(f)
    except FileNotFoundError:
        print("⚠️  Config not found, using defaults")
        config = {
            "recommended_batch_size": 32,
            "max_epochs": 15,
            "learning_rate": 1e-4
        }
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
    
    # Get transforms
    train_transform, val_transform = get_calibrated_transforms()
    
    # Load datasets
    train_dataset = ImageFolder(dataset_path / "train", transform=train_transform)
    val_dataset = ImageFolder(dataset_path / "val", transform=val_transform)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Classes: {train_dataset.classes}")
    
    # Create data loaders
    batch_size = config["recommended_batch_size"]
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    return train_loader, val_loader, device, config

def main():
    """Main training function"""
    # Setup
    train_loader, val_loader, device, config = setup_training()
    if train_loader is None:
        return
    
    # Create model
    print("\n🧠 Creating calibrated model...")
    model = CalibratedDeepfakeDetector(pretrained=True, dropout_rate=0.3)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    
    # Setup training components
    criterion = FocalLoss(alpha=1, gamma=2)  # Focal loss for better calibration
    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["max_epochs"])
    
    # Training loop
    print(f"\n🎯 Starting calibrated training for {config['max_epochs']} epochs...")
    print("⚠️  Early stopping DISABLED - will train for full epochs")
    
    best_val_acc = 0.0
    training_history = []
    
    for epoch in range(config["max_epochs"]):
        print(f"\n{'='*50}")
        print(f"EPOCH {epoch+1}/{config['max_epochs']}")
        print(f"{'='*50}")
        
        start_time = time.time()
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        
        # Validate
        val_loss, val_acc, val_probs, val_targets = validate_epoch(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step()
        
        epoch_time = time.time() - start_time
        
        print(f"\nEpoch {epoch+1} Results:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.3f}")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.3f}")
        print(f"  Time: {epoch_time:.1f}s")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save history
        training_history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'lr': optimizer.param_groups[0]['lr']
        })
        
        # Model saving (no early stopping)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
            # Save best model
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': best_val_acc,
                'epoch': epoch + 1,
                'training_history': training_history,
                'model_params': total_params,
                'architecture': 'ResNeXt-50_Calibrated',
                'dataset': '140K_Subset_Calibrated',
                'calibration_info': {
                    'focal_loss_used': True,
                    'gradient_clipping': True,
                    'logit_clamping': True,
                    'output_range_controlled': True
                }
            }
            
            torch.save(checkpoint, "models/checkpoints/best_140k_calibrated.pth")
            print(f"✅ New best model saved! Val Acc: {best_val_acc:.3f}")
        
        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            checkpoint_path = f"models/checkpoints/checkpoint_epoch_{epoch+1}.pth"
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'epoch': epoch + 1,
                'training_history': training_history
            }, checkpoint_path)
            print(f"💾 Checkpoint saved: {checkpoint_path}")
    
    print(f"\n🎉 TRAINING COMPLETED!")
    print(f"Best validation accuracy: {best_val_acc:.3f}")
    print("Model saved to: models/checkpoints/best_140k_calibrated.pth")
    
    # Save to Google Drive if available
    try:
        drive_path = Path("/content/drive/MyDrive/Veritas_Models")
        if drive_path.exists():
            shutil.copy("models/checkpoints/best_140k_calibrated.pth", 
                       drive_path / "best_140k_calibrated.pth")
            print(f"✅ Model also saved to Google Drive: {drive_path}")
    except Exception as e:
        print(f"⚠️  Could not save to Drive: {e}")

if __name__ == "__main__":
    main()
