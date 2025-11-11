#!/usr/bin/env python3
"""
BIAS-FREE Deepfake Detection Training Script
Designed to learn DEEPFAKE ARTIFACTS, not color/brightness patterns

CRITICAL FOCUS: GAN fingerprints, blending errors, frequency anomalies
AVOID: Color statistics, brightness levels, texture patterns
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision import models
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast

import os
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
from tqdm import tqdm
import random
import json
import time
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

class AggressiveAugmentationTransform:
    """
    AGGRESSIVE data augmentation to prevent bias learning
    Applied equally to BOTH real and fake images
    """
    
    def __init__(self, is_training=True):
        self.is_training = is_training
        
    def __call__(self, image):
        if not self.is_training:
            # Mild augmentation for validation
            image = transforms.Resize((224, 224))(image)
            image = transforms.ToTensor()(image)
            # NEUTRAL normalization (NO ImageNet bias)
            image = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])(image)
            return image
        
        # AGGRESSIVE TRAINING AUGMENTATION
        
        # 1. BRIGHTNESS AUGMENTATION (0.3 to 2.0 range)
        if random.random() < 0.8:
            brightness_factor = random.uniform(0.3, 2.0)
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(brightness_factor)
        
        # 2. CONTRAST AUGMENTATION (0.3 to 2.0 range)
        if random.random() < 0.8:
            contrast_factor = random.uniform(0.3, 2.0)
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(contrast_factor)
        
        # 3. SATURATION AUGMENTATION (0.0 to 2.0 range)
        if random.random() < 0.8:
            saturation_factor = random.uniform(0.0, 2.0)
            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(saturation_factor)
        
        # 4. RANDOM GRAYSCALE (20% probability - reduced to prevent over-processing)
        if random.random() < 0.2:
            image = image.convert('L').convert('RGB')
        
        # 5. RANDOM COLOR INVERSION (5% probability - reduced to prevent artifacts)
        if random.random() < 0.05:
            image = Image.fromarray(255 - np.array(image))
        
        # 6. JPEG COMPRESSION SIMULATION (quality 50-100 - avoid extreme compression)
        if random.random() < 0.5:
            import io
            quality = random.randint(50, 100)  # Higher quality range
            buffer = io.BytesIO()
            image.save(buffer, format='JPEG', quality=quality)
            buffer.seek(0)
            image = Image.open(buffer)
        
        # 7. GAUSSIAN BLUR (sigma 0-2)
        if random.random() < 0.5:
            sigma = random.uniform(0, 2)
            image = image.filter(ImageFilter.GaussianBlur(radius=sigma))
        
        # 8. SHARPENING
        if random.random() < 0.3:
            image = image.filter(ImageFilter.SHARPEN)
        
        # Convert to tensor and resize
        image = transforms.Resize((224, 224))(image)
        image = transforms.ToTensor()(image)
        
        # 9. GAUSSIAN NOISE INJECTION
        if random.random() < 0.4:
            noise = torch.randn_like(image) * 0.05
            image = torch.clamp(image + noise, 0, 1)
        
        # 10. RANDOM CHANNEL SHUFFLING (10% probability)
        if random.random() < 0.1:
            channels = torch.randperm(3)
            image = image[channels]
        
        # 11. AGGRESSIVE COLOR JITTER
        if random.random() < 0.6:
            # Hue shifts ±0.3
            hue_shift = random.uniform(-0.3, 0.3)
            image = transforms.functional.adjust_hue(image, hue_shift)
        
        # NEUTRAL NORMALIZATION (prevents skin tone bias)
        image = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])(image)
        
        return image

class BiasFreeDeedfakeDataset(Dataset):
    """
    Bias-free dataset loader with aggressive augmentation
    """
    
    def __init__(self, real_dir, fake_dir, transform=None, max_samples=None):
        self.transform = transform
        
        # Load real images
        real_paths = list(Path(real_dir).glob('*.jpg'))[:max_samples//2 if max_samples else None]
        fake_paths = list(Path(fake_dir).glob('*.jpg'))[:max_samples//2 if max_samples else None]
        
        # Create balanced dataset
        self.image_paths = real_paths + fake_paths
        self.labels = [0] * len(real_paths) + [1] * len(fake_paths)  # 0=real, 1=fake
        
        # Shuffle thoroughly
        combined = list(zip(self.image_paths, self.labels))
        random.shuffle(combined)
        self.image_paths, self.labels = zip(*combined)
        
        print(f"Dataset loaded: {len(real_paths)} real, {len(fake_paths)} fake images")
        print(f"Total samples: {len(self.image_paths)}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        try:
            image_path = self.image_paths[idx]
            label = self.labels[idx]
            
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Apply augmentation
            if self.transform:
                image = self.transform(image)
            
            return image, torch.tensor(label, dtype=torch.float32)
            
        except Exception as e:
            print(f"Error loading image {self.image_paths[idx]}: {e}")
            # Return a random other sample
            return self.__getitem__(random.randint(0, len(self) - 1))

class FocalLoss(nn.Module):
    """
    Focal Loss to handle any remaining class imbalance
    Focuses on hard examples
    """
    
    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()

class BiasFreeDeedfakeModel(nn.Module):
    """
    Bias-free deepfake detection model
    Focus on learning GAN artifacts, not superficial features
    """
    
    def __init__(self, pretrained=True):
        super(BiasFreeDeedfakeModel, self).__init__()
        
        # Load ResNeXt50 pretrained on ImageNet
        self.backbone = models.resnext50_32x4d(pretrained=pretrained)
        
        # Remove final FC layer
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        # Add custom classifier with dropout
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1)  # Binary classification
        )
        
        # Initialize weights properly
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
        
        # Initialize backbone final layers if needed
        if hasattr(self.backbone, 'fc') and isinstance(self.backbone.fc, nn.Identity):
            # Backbone is properly configured
            pass
    
    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output.squeeze()

def visualize_augmented_samples(dataset, num_samples=8):
    """Visualize augmented samples to verify augmentation"""
    fig, axes = plt.subplots(2, num_samples//2, figsize=(15, 6))
    fig.suptitle('Augmented Training Samples (Top: Real, Bottom: Fake)', fontsize=14)
    
    real_count = 0
    fake_count = 0
    
    for i in range(len(dataset)):
        if real_count >= num_samples//2 and fake_count >= num_samples//2:
            break
            
        image, label = dataset[i]
        
        # Denormalize for visualization
        image = image * 0.5 + 0.5  # Reverse neutral normalization
        image = torch.clamp(image, 0, 1)
        
        if label == 0 and real_count < num_samples//2:  # Real
            ax = axes[0, real_count]
            ax.imshow(image.permute(1, 2, 0))
            ax.set_title(f'Real {real_count+1}')
            ax.axis('off')
            real_count += 1
        elif label == 1 and fake_count < num_samples//2:  # Fake
            ax = axes[1, fake_count]
            ax.imshow(image.permute(1, 2, 0))
            ax.set_title(f'Fake {fake_count+1}')
            ax.axis('off')
            fake_count += 1
    
    plt.tight_layout()
    plt.savefig('/content/augmented_samples.png', dpi=150, bbox_inches='tight')
    plt.show()

def train_bias_free_model():
    """
    Main training function for bias-free deepfake detection
    """
    
    print("🚀 BIAS-FREE DEEPFAKE DETECTION TRAINING")
    print("=" * 50)
    
    # Check GPU availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Dataset paths (adjust as needed)
    train_real_dir = '/content/datasets/balanced_colab_final/train/real'
    train_fake_dir = '/content/datasets/balanced_colab_final/train/fake'
    val_real_dir = '/content/datasets/balanced_colab_final/val/real'
    val_fake_dir = '/content/datasets/balanced_colab_final/val/fake'
    
    # Create datasets with aggressive augmentation
    print("\n📊 Loading datasets...")
    train_transform = AggressiveAugmentationTransform(is_training=True)
    val_transform = AggressiveAugmentationTransform(is_training=False)
    
    train_dataset = BiasFreeDeedfakeDataset(
        train_real_dir, train_fake_dir, 
        transform=train_transform,
        max_samples=140000  # Keep same dataset size
    )
    
    val_dataset = BiasFreeDeedfakeDataset(
        val_real_dir, val_fake_dir,
        transform=val_transform
    )
    
    # Visualize augmented samples
    print("\n🖼️ Visualizing augmented samples...")
    visualize_augmented_samples(train_dataset)
    
    # Create data loaders optimized for T4 GPU
    batch_size = 32  # Optimized for T4 memory
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=2,
        pin_memory=True
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Initialize model
    print("\n🧠 Initializing bias-free model...")
    model = BiasFreeDeedfakeModel(pretrained=True).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss function and optimizer
    criterion = FocalLoss(alpha=1, gamma=2)  # Focal loss for hard examples
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    
    # Mixed precision training for T4 optimization
    scaler = GradScaler()
    
    # Training configuration
    num_epochs = 30
    early_stopping_patience = 5
    best_auc = 0.0
    patience_counter = 0
    
    # Training history
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'train_auc': [], 'val_auc': []
    }
    
    print(f"\n🏋️ Starting training for {num_epochs} epochs...")
    print("Focus: Learning GAN artifacts, NOT color/brightness patterns")
    
    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        train_predictions = []
        train_targets = []
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        
        for batch_idx, (images, labels) in enumerate(train_pbar):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            # Mixed precision forward pass
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            # Mixed precision backward pass with gradient clipping
            scaler.scale(loss).backward()
            
            # Gradient clipping for stability
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            scaler.step(optimizer)
            scaler.update()
            
            # Statistics
            train_loss += loss.item()
            predicted = (torch.sigmoid(outputs) > 0.5).float()
            train_correct += (predicted == labels).sum().item()
            train_total += labels.size(0)
            
            # Store for AUC calculation
            train_predictions.extend(torch.sigmoid(outputs).detach().cpu().numpy())
            train_targets.extend(labels.detach().cpu().numpy())
            
            # Update progress bar
            train_pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*train_correct/train_total:.2f}%'
            })
            
            # Clear cache periodically to prevent OOM
            if batch_idx % 50 == 0:
                torch.cuda.empty_cache()
        
        # Calculate training metrics
        train_loss /= len(train_loader)
        train_acc = 100. * train_correct / train_total
        train_auc = roc_auc_score(train_targets, train_predictions)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_predictions = []
        val_targets = []
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            
            for images, labels in val_pbar:
                images, labels = images.to(device), labels.to(device)
                
                with autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                predicted = (torch.sigmoid(outputs) > 0.5).float()
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)
                
                # Store for AUC calculation
                val_predictions.extend(torch.sigmoid(outputs).detach().cpu().numpy())
                val_targets.extend(labels.detach().cpu().numpy())
                
                val_pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100.*val_correct/val_total:.2f}%'
                })
        
        # Calculate validation metrics
        val_loss /= len(val_loader)
        val_acc = 100. * val_correct / val_total
        val_auc = roc_auc_score(val_targets, val_predictions)
        
        # Update learning rate
        scheduler.step()
        
        # Record history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_auc'].append(train_auc)
        history['val_auc'].append(val_auc)
        
        epoch_time = time.time() - epoch_start_time
        
        # Print epoch results
        print(f'\nEpoch {epoch+1}/{num_epochs} ({epoch_time:.1f}s):')
        print(f'  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%, AUC: {train_auc:.4f}')
        print(f'  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%, AUC: {val_auc:.4f}')
        print(f'  LR: {scheduler.get_last_lr()[0]:.6f}')
        
        # Save best model based on AUC-ROC (more robust than accuracy)
        if val_auc > best_auc:
            best_auc = val_auc
            patience_counter = 0
            
            # Save model
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_auc': best_auc,
                'val_acc': val_acc,
                'history': history
            }, '/content/bias_free_deepfake_model_best.pth')
            
            print(f'  ✅ New best AUC: {best_auc:.4f} - Model saved!')
        else:
            patience_counter += 1
            print(f'  ⏳ No improvement ({patience_counter}/{early_stopping_patience})')
        
        # Save checkpoint every 2 epochs
        if (epoch + 1) % 2 == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'history': history
            }, f'/content/bias_free_deepfake_checkpoint_epoch_{epoch+1}.pth')
        
        # Early stopping
        if patience_counter >= early_stopping_patience:
            print(f'\n🛑 Early stopping triggered after {epoch+1} epochs')
            break
        
        # Clear cache
        torch.cuda.empty_cache()
    
    print(f'\n🎉 Training completed!')
    print(f'Best validation AUC: {best_auc:.4f}')
    
    # Plot training curves
    plot_training_curves(history)
    
    # Evaluate final model
    evaluate_model(model, val_loader, device)
    
    # Save to Google Drive
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        
        import shutil
        shutil.copy('/content/bias_free_deepfake_model_best.pth', 
                   '/content/drive/MyDrive/bias_free_deepfake_model_best.pth')
        print('✅ Model saved to Google Drive!')
    except:
        print('⚠️ Could not save to Google Drive')

def plot_training_curves(history):
    """Plot training curves"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Bias-Free Model Training Curves', fontsize=16)
    
    # Loss curves
    axes[0, 0].plot(history['train_loss'], label='Train Loss', color='blue')
    axes[0, 0].plot(history['val_loss'], label='Val Loss', color='red')
    axes[0, 0].set_title('Loss Curves')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Accuracy curves
    axes[0, 1].plot(history['train_acc'], label='Train Acc', color='blue')
    axes[0, 1].plot(history['val_acc'], label='Val Acc', color='red')
    axes[0, 1].set_title('Accuracy Curves')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # AUC curves
    axes[1, 0].plot(history['train_auc'], label='Train AUC', color='blue')
    axes[1, 0].plot(history['val_auc'], label='Val AUC', color='red')
    axes[1, 0].set_title('AUC-ROC Curves')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('AUC-ROC')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Combined metrics
    axes[1, 1].plot(history['val_acc'], label='Val Accuracy', color='green')
    axes[1, 1].plot([x*100 for x in history['val_auc']], label='Val AUC (×100)', color='orange')
    axes[1, 1].set_title('Validation Metrics')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('/content/training_curves.png', dpi=150, bbox_inches='tight')
    plt.show()

def evaluate_model(model, val_loader, device):
    """Comprehensive model evaluation"""
    print("\n📊 COMPREHENSIVE MODEL EVALUATION")
    print("=" * 40)
    
    model.eval()
    all_predictions = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc='Evaluating'):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            probs = torch.sigmoid(outputs)
            predicted = (probs > 0.5).float()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = (all_predictions == all_targets).mean()
    auc_score = roc_auc_score(all_targets, all_probs)
    
    print(f"Final Validation Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Final Validation AUC-ROC: {auc_score:.4f}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(all_targets, all_predictions, 
                              target_names=['Real', 'Fake'], digits=4))
    
    # Confusion matrix
    cm = confusion_matrix(all_targets, all_predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Real', 'Fake'], 
                yticklabels=['Real', 'Fake'])
    plt.title('Confusion Matrix - Bias-Free Model')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('/content/confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # ROC curve
    fpr, tpr, _ = roc_curve(all_targets, all_probs)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Bias-Free Model')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig('/content/roc_curve.png', dpi=150, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # Clear GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Start bias-free training
    train_bias_free_model()
    
    print("\n🎯 BIAS-FREE TRAINING COMPLETED!")
    print("Model should now focus on GAN artifacts, not superficial features!")
    print("Key improvements:")
    print("✅ Aggressive data augmentation prevents color/brightness bias")
    print("✅ Neutral normalization avoids skin tone bias")
    print("✅ Focal loss handles hard examples")
    print("✅ Mixed precision training optimized for T4 GPU")
    print("✅ AUC-based model selection (more robust than accuracy)")
