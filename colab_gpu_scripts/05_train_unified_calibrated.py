#!/usr/bin/env python3
"""
Unified Training Script for Both Datasets on Google Colab T4 GPU
Combines 140K and FaceForensics++ datasets with advanced calibration
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms
import json
import time
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import shutil

class AdvancedCalibratedDetector(nn.Module):
    """
    Advanced ResNeXt-50 based detector with superior calibration
    Designed to handle diverse datasets and prevent output saturation
    """
    
    def __init__(self, pretrained=True, num_classes=1, dropout_rate=0.3):
        super().__init__()
        
        # Use ResNeXt-50 for optimal performance
        import torchvision.models as models
        self.backbone = models.resnext50_32x4d(pretrained=pretrained)
        feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        print(f"Using ResNeXt-50 backbone with {feature_dim} features")
        
        # Multi-head attention for diverse dataset handling
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Feature normalization layer
        self.feature_norm = nn.LayerNorm(feature_dim)
        
        # Advanced classifier with residual connections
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
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.2),
            nn.Linear(64, num_classes)
        )
        
        # Temperature scaling for calibration
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)
        
        # Initialize final layer with very small weights
        nn.init.xavier_uniform_(self.classifier[-1].weight, gain=0.05)
        nn.init.constant_(self.classifier[-1].bias, 0.0)
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # Extract features
        features = self.backbone(x)
        
        # Normalize features
        features = self.feature_norm(features)
        
        # Apply self-attention (reshape for attention)
        features_reshaped = features.unsqueeze(1)  # Add sequence dimension
        attended_features, _ = self.attention(features_reshaped, features_reshaped, features_reshaped)
        attended_features = attended_features.squeeze(1)  # Remove sequence dimension
        
        # Residual connection
        features = features + attended_features
        
        # Classify
        logits = self.classifier(features)
        
        # Apply temperature scaling for better calibration
        calibrated_logits = logits / self.temperature
        
        # Clamp to prevent extreme values
        calibrated_logits = torch.clamp(calibrated_logits, min=-8, max=8)
        
        return calibrated_logits

class AdaptiveFocalLoss(nn.Module):
    """Adaptive Focal Loss that adjusts based on training progress"""
    
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.epoch = 0
    
    def set_epoch(self, epoch):
        """Update epoch for adaptive behavior"""
        self.epoch = epoch
        # Reduce gamma as training progresses for better calibration
        self.gamma = max(1.0, 2.0 - epoch * 0.1)
    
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

def get_unified_transforms():
    """Get transforms optimized for unified dataset training"""
    
    # Advanced training transforms
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.1),
        transforms.RandomGrayscale(p=0.05),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 2.0))], p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.33), ratio=(0.3, 3.3))
    ])
    
    # Validation transforms
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def advanced_calibrated_accuracy(outputs, targets, temperature=1.0):
    """Calculate accuracy with temperature-scaled probabilities"""
    scaled_outputs = outputs / temperature
    probs = torch.sigmoid(scaled_outputs)
    predictions = (probs > 0.5).float()
    correct = (predictions == targets).float()
    return correct.mean().item()

def comprehensive_output_analysis(outputs, targets, epoch, dataset_name=""):
    """Comprehensive analysis of model outputs for calibration"""
    with torch.no_grad():
        logits = outputs.cpu().numpy()
        probs = torch.sigmoid(outputs).cpu().numpy()
        targets_np = targets.cpu().numpy()
        
        real_logits = logits[targets_np == 0]
        fake_logits = logits[targets_np == 1]
        real_probs = probs[targets_np == 0]
        fake_probs = probs[targets_np == 1]
        
        print(f"Epoch {epoch} {dataset_name} Output Analysis:")
        print(f"  Real images:")
        print(f"    Logits: [{real_logits.min():.3f}, {real_logits.max():.3f}], Mean: {real_logits.mean():.3f}, Std: {real_logits.std():.3f}")
        print(f"    Probs:  [{real_probs.min():.3f}, {real_probs.max():.3f}], Mean: {real_probs.mean():.3f}")
        print(f"  Fake images:")
        print(f"    Logits: [{fake_logits.min():.3f}, {fake_logits.max():.3f}], Mean: {fake_logits.mean():.3f}, Std: {fake_logits.std():.3f}")
        print(f"    Probs:  [{fake_probs.min():.3f}, {fake_probs.max():.3f}], Mean: {fake_probs.mean():.3f}")
        
        # Check for saturation
        saturated_low = np.sum(probs < 0.01)
        saturated_high = np.sum(probs > 0.99)
        total_samples = len(probs)
        
        print(f"  Saturation: {saturated_low}/{total_samples} low (<0.01), {saturated_high}/{total_samples} high (>0.99)")
        
        if saturated_low + saturated_high > total_samples * 0.1:
            print("  ⚠️  WARNING: High saturation detected - model may need calibration adjustment")

def train_epoch_unified(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch with unified dataset"""
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    total_samples = 0
    
    all_outputs = []
    all_targets = []
    
    # Update criterion epoch for adaptive behavior
    if hasattr(criterion, 'set_epoch'):
        criterion.set_epoch(epoch)
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.float().to(device)
        
        optimizer.zero_grad()
        output = model(data).squeeze()
        loss = criterion(output, target)
        loss.backward()
        
        # Gradient clipping with adaptive norm
        max_norm = max(0.5, 2.0 - epoch * 0.1)  # Reduce clipping as training progresses
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        running_acc += advanced_calibrated_accuracy(output, target, model.temperature.item())
        total_samples += 1
        
        # Collect outputs for analysis
        all_outputs.append(output.detach())
        all_targets.append(target.detach())
        
        if batch_idx % 100 == 0:
            current_temp = model.temperature.item()
            print(f'Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}, '
                  f'Acc: {advanced_calibrated_accuracy(output, target, current_temp):.3f}, '
                  f'Temp: {current_temp:.3f}')
    
    # Comprehensive analysis every few epochs
    if epoch % 2 == 0:
        all_outputs = torch.cat(all_outputs)
        all_targets = torch.cat(all_targets)
        comprehensive_output_analysis(all_outputs, all_targets, epoch, "Training")
    
    epoch_loss = running_loss / total_samples
    epoch_acc = running_acc / total_samples
    
    return epoch_loss, epoch_acc

def validate_epoch_unified(model, val_loader, criterion, device, epoch):
    """Validate with comprehensive calibration analysis"""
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
            val_acc += advanced_calibrated_accuracy(output, target, model.temperature.item())
            total_samples += 1
            
            # Store for detailed analysis
            all_outputs.append(output)
            all_targets.append(target)
            all_probs.append(torch.sigmoid(output / model.temperature))
    
    # Comprehensive validation analysis
    all_outputs = torch.cat(all_outputs)
    all_targets = torch.cat(all_targets)
    all_probs = torch.cat(all_probs)
    
    comprehensive_output_analysis(all_outputs, all_targets, epoch, "Validation")
    
    # Multi-threshold analysis
    thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    print(f"\nValidation Multi-Threshold Analysis (Epoch {epoch}):")
    best_threshold = 0.5
    best_acc = 0.0
    
    for thresh in thresholds:
        predictions = (all_probs > thresh).float()
        acc = (predictions == all_targets).float().mean().item()
        print(f"  Threshold {thresh}: Accuracy = {acc:.3f}")
        
        if acc > best_acc:
            best_acc = acc
            best_threshold = thresh
    
    print(f"  Best threshold: {best_threshold} (Acc: {best_acc:.3f})")
    
    val_loss /= total_samples
    val_acc /= total_samples
    
    return val_loss, val_acc, all_probs.cpu().numpy(), all_targets.cpu().numpy(), best_threshold

def setup_unified_training():
    """Setup unified training environment"""
    print("🚀 SETTING UP UNIFIED CALIBRATED TRAINING")
    print("=" * 45)
    
    # Check for datasets
    dataset_140k = Path("datasets/140k_subset")
    dataset_ff = Path("datasets/faceforensics_subset")
    
    available_datasets = []
    if dataset_140k.exists():
        available_datasets.append(("140K", dataset_140k))
        print(f"✅ Found 140K dataset: {dataset_140k}")
    
    if dataset_ff.exists():
        available_datasets.append(("FaceForensics++", dataset_ff))
        print(f"✅ Found FaceForensics++ dataset: {dataset_ff}")
    
    if not available_datasets:
        print("❌ No datasets found. Please run dataset preparation first.")
        return None, None, None, None
    
    # Load configuration
    try:
        with open("colab_config.json", "r") as f:
            config = json.load(f)
    except FileNotFoundError:
        print("⚠️  Config not found, using defaults")
        config = {
            "recommended_batch_size": 24,  # Slightly smaller for unified training
            "max_epochs": 20,  # Increased for better unified training
            "learning_rate": 8e-5  # Slightly lower for stability
        }
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
    
    # Get transforms
    train_transform, val_transform = get_unified_transforms()
    
    # Load and combine datasets
    train_datasets = []
    val_datasets = []
    
    for name, dataset_path in available_datasets:
        print(f"\n📊 Loading {name} dataset...")
        
        train_dataset = ImageFolder(dataset_path / "train", transform=train_transform)
        val_dataset = ImageFolder(dataset_path / "val", transform=val_transform)
        
        print(f"  Train samples: {len(train_dataset)}")
        print(f"  Val samples: {len(val_dataset)}")
        
        train_datasets.append(train_dataset)
        val_datasets.append(val_dataset)
    
    # Combine datasets
    combined_train = ConcatDataset(train_datasets)
    combined_val = ConcatDataset(val_datasets)
    
    print(f"\n📊 Combined dataset:")
    print(f"  Total train samples: {len(combined_train)}")
    print(f"  Total val samples: {len(combined_val)}")
    
    # Create data loaders
    batch_size = config["recommended_batch_size"]
    train_loader = DataLoader(combined_train, batch_size=batch_size, shuffle=True, 
                             num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(combined_val, batch_size=batch_size, shuffle=False, 
                           num_workers=2, pin_memory=True)
    
    return train_loader, val_loader, device, config

def main():
    """Main unified training function"""
    # Setup
    train_loader, val_loader, device, config = setup_unified_training()
    if train_loader is None:
        return
    
    # Create advanced model
    print("\n🧠 Creating advanced calibrated model...")
    model = AdvancedCalibratedDetector(pretrained=True, dropout_rate=0.3)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Setup advanced training components
    criterion = AdaptiveFocalLoss(alpha=1, gamma=2)
    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"], 
                           weight_decay=1e-5, betas=(0.9, 0.999))
    
    # Advanced scheduler with warm restarts
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=config["max_epochs"]//3, T_mult=2, eta_min=1e-6
    )
    
    # Training loop
    print(f"\n🎯 Starting unified calibrated training for {config['max_epochs']} epochs...")
    
    best_val_acc = 0.0
    patience = 4
    patience_counter = 0
    training_history = []
    best_threshold = 0.5
    
    for epoch in range(config["max_epochs"]):
        print(f"\n{'='*60}")
        print(f"UNIFIED EPOCH {epoch+1}/{config['max_epochs']}")
        print(f"{'='*60}")
        
        start_time = time.time()
        
        # Train
        train_loss, train_acc = train_epoch_unified(model, train_loader, criterion, optimizer, device, epoch)
        
        # Validate
        val_loss, val_acc, val_probs, val_targets, epoch_best_threshold = validate_epoch_unified(
            model, val_loader, criterion, device, epoch
        )
        
        # Update scheduler
        scheduler.step()
        
        epoch_time = time.time() - start_time
        current_temp = model.temperature.item()
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"\nEpoch {epoch+1} Results:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.3f}")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.3f}")
        print(f"  Temperature: {current_temp:.3f}")
        print(f"  Best Threshold: {epoch_best_threshold:.2f}")
        print(f"  Time: {epoch_time:.1f}s, LR: {current_lr:.6f}")
        
        # Save history
        training_history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'temperature': current_temp,
            'best_threshold': epoch_best_threshold,
            'lr': current_lr
        })
        
        # Model saving and early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_threshold = epoch_best_threshold
            patience_counter = 0
            
            # Save best model with comprehensive metadata
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_acc': best_val_acc,
                'best_threshold': best_threshold,
                'temperature': current_temp,
                'epoch': epoch + 1,
                'training_history': training_history,
                'model_params': total_params,
                'architecture': 'ResNeXt-50_Advanced_Calibrated',
                'dataset': 'Unified_140K_FaceForensics_Calibrated',
                'calibration_info': {
                    'adaptive_focal_loss': True,
                    'temperature_scaling': True,
                    'multi_head_attention': True,
                    'gradient_clipping': True,
                    'logit_clamping': True,
                    'advanced_augmentation': True,
                    'best_threshold': best_threshold
                }
            }
            
            torch.save(checkpoint, "models/checkpoints/best_unified_calibrated.pth")
            print(f"✅ New best model saved! Val Acc: {best_val_acc:.3f}, Threshold: {best_threshold:.2f}")
            
        else:
            patience_counter += 1
            print(f"⏳ Patience: {patience_counter}/{patience}")
        
        if patience_counter >= patience:
            print("🛑 Early stopping triggered")
            break
    
    print(f"\n🎉 UNIFIED TRAINING COMPLETED!")
    print(f"Best validation accuracy: {best_val_acc:.3f}")
    print(f"Optimal threshold: {best_threshold:.2f}")
    print(f"Final temperature: {model.temperature.item():.3f}")
    print("Model saved to: models/checkpoints/best_unified_calibrated.pth")
    
    # Save to Google Drive if available
    try:
        drive_path = Path("/content/drive/MyDrive/Veritas_Models")
        if drive_path.exists():
            shutil.copy("models/checkpoints/best_unified_calibrated.pth", 
                       drive_path / "best_unified_calibrated.pth")
            print(f"✅ Model also saved to Google Drive: {drive_path}")
            
            # Save training history
            with open(drive_path / "unified_training_history.json", "w") as f:
                json.dump(training_history, f, indent=2)
            print("✅ Training history saved to Drive")
            
    except Exception as e:
        print(f"⚠️  Could not save to Drive: {e}")

if __name__ == "__main__":
    main()
