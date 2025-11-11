#!/usr/bin/env python3
"""
Prepare 140K Real and Fake Faces Dataset for Colab Training
Creates a diverse subset optimized for T4 GPU limitations
"""

import os
import zipfile
import shutil
import random
from pathlib import Path
import json
from PIL import Image
import numpy as np
from collections import defaultdict

def extract_and_analyze_140k_dataset(zip_path):
    """Extract and analyze the 140K dataset"""
    print("📦 EXTRACTING 140K REAL AND FAKE FACES DATASET")
    print("=" * 50)
    
    if not Path(zip_path).exists():
        print(f"❌ Dataset zip not found: {zip_path}")
        print("Please upload the 140k-real-and-fake-faces.zip file")
        return None
    
    # Extract dataset
    extract_path = Path("datasets/140k_full")
    extract_path.mkdir(parents=True, exist_ok=True)
    
    print(f"📂 Extracting to: {extract_path}")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    
    # Find all images and analyze them
    print("🔍 Analyzing dataset structure...")
    image_info = []
    
    for root, dirs, files in os.walk(extract_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                file_path = Path(root) / file
                
                try:
                    # Get image info
                    with Image.open(file_path) as img:
                        width, height = img.size
                        file_size = file_path.stat().st_size
                        
                        # Determine label from path
                        path_str = str(file_path).lower()
                        if 'fake' in path_str or 'generated' in path_str or 'synthetic' in path_str:
                            label = 'fake'
                        else:
                            label = 'real'
                        
                        image_info.append({
                            'path': file_path,
                            'width': width,
                            'height': height,
                            'size': file_size,
                            'label': label,
                            'resolution_category': categorize_resolution(width, height)
                        })
                        
                except Exception as e:
                    print(f"⚠️  Error processing {file_path}: {e}")
                    continue
    
    print(f"✅ Found {len(image_info)} valid images")
    return image_info

def categorize_resolution(width, height):
    """Categorize image by resolution"""
    min_dim = min(width, height)
    
    if min_dim >= 512:
        return 'high'  # 512x512+
    elif min_dim >= 256:
        return 'medium'  # 256x256 to 511x511
    elif min_dim >= 128:
        return 'low'  # 128x128 to 255x255
    else:
        return 'very_low'  # Below 128x128

def create_diverse_subset(image_info, target_size=10000):
    """Create a diverse subset of images"""
    print(f"🎯 CREATING DIVERSE SUBSET ({target_size} images)")
    print("=" * 40)
    
    # Group by label and resolution
    grouped = defaultdict(lambda: defaultdict(list))
    
    for img in image_info:
        grouped[img['label']][img['resolution_category']].append(img)
    
    # Print distribution
    print("📊 Original distribution:")
    for label in grouped:
        print(f"  {label.upper()}:")
        for res_cat in grouped[label]:
            print(f"    {res_cat}: {len(grouped[label][res_cat])} images")
    
    # Create balanced subset
    subset = []
    target_per_label = target_size // 2  # 5000 real, 5000 fake
    
    for label in ['real', 'fake']:
        label_images = []
        
        # Get proportional samples from each resolution category
        total_in_label = sum(len(grouped[label][cat]) for cat in grouped[label])
        
        for res_cat in ['high', 'medium', 'low', 'very_low']:
            if res_cat in grouped[label]:
                category_images = grouped[label][res_cat]
                
                # Calculate proportion for this category
                proportion = len(category_images) / total_in_label
                target_from_category = int(target_per_label * proportion)
                
                # Ensure we don't exceed available images
                target_from_category = min(target_from_category, len(category_images))
                
                # Randomly sample from this category
                if target_from_category > 0:
                    sampled = random.sample(category_images, target_from_category)
                    label_images.extend(sampled)
                    print(f"  Selected {target_from_category} {label} images from {res_cat} resolution")
        
        # If we need more images, randomly sample from all categories
        if len(label_images) < target_per_label:
            remaining_needed = target_per_label - len(label_images)
            all_label_images = [img for cat in grouped[label].values() for img in cat]
            available = [img for img in all_label_images if img not in label_images]
            
            if available:
                additional = random.sample(available, min(remaining_needed, len(available)))
                label_images.extend(additional)
                print(f"  Added {len(additional)} additional {label} images")
        
        subset.extend(label_images[:target_per_label])
    
    print(f"✅ Created subset with {len(subset)} images")
    
    # Verify balance
    real_count = sum(1 for img in subset if img['label'] == 'real')
    fake_count = sum(1 for img in subset if img['label'] == 'fake')
    print(f"📊 Final balance: {real_count} real, {fake_count} fake")
    
    return subset

def organize_subset_for_training(subset, output_dir="datasets/140k_subset"):
    """Organize subset into train/val structure"""
    print(f"🗂️  ORGANIZING SUBSET FOR TRAINING")
    print("=" * 35)
    
    output_path = Path(output_dir)
    
    # Create directory structure
    for split in ['train', 'val']:
        for label in ['real', 'fake']:
            (output_path / split / label).mkdir(parents=True, exist_ok=True)
    
    # Shuffle and split
    random.shuffle(subset)
    
    train_split = 0.8
    split_idx = int(len(subset) * train_split)
    
    train_subset = subset[:split_idx]
    val_subset = subset[split_idx:]
    
    # Copy files
    def copy_subset(subset_data, split_name):
        for i, img_info in enumerate(subset_data):
            src_path = img_info['path']
            label = img_info['label']
            
            # Create unique filename to avoid conflicts
            ext = src_path.suffix
            dst_filename = f"{split_name}_{label}_{i:05d}{ext}"
            dst_path = output_path / split_name / label / dst_filename
            
            try:
                shutil.copy2(src_path, dst_path)
            except Exception as e:
                print(f"⚠️  Error copying {src_path}: {e}")
    
    print("📁 Copying training images...")
    copy_subset(train_subset, 'train')
    
    print("📁 Copying validation images...")
    copy_subset(val_subset, 'val')
    
    # Create dataset info
    dataset_info = {
        'name': '140K_Real_Fake_Faces_Subset',
        'total_images': len(subset),
        'train_images': len(train_subset),
        'val_images': len(val_subset),
        'train_real': sum(1 for img in train_subset if img['label'] == 'real'),
        'train_fake': sum(1 for img in train_subset if img['label'] == 'fake'),
        'val_real': sum(1 for img in val_subset if img['label'] == 'real'),
        'val_fake': sum(1 for img in val_subset if img['label'] == 'fake'),
        'resolution_distribution': {
            'high': sum(1 for img in subset if img['resolution_category'] == 'high'),
            'medium': sum(1 for img in subset if img['resolution_category'] == 'medium'),
            'low': sum(1 for img in subset if img['resolution_category'] == 'low'),
            'very_low': sum(1 for img in subset if img['resolution_category'] == 'very_low')
        }
    }
    
    # Save dataset info
    with open(output_path / 'dataset_info.json', 'w') as f:
        json.dump(dataset_info, f, indent=2)
    
    print("✅ Dataset organization complete!")
    print(f"📊 Train: {dataset_info['train_images']} images")
    print(f"📊 Val: {dataset_info['val_images']} images")
    print(f"📁 Output: {output_path}")
    
    return dataset_info

def create_dataset_zip(dataset_dir, zip_name="140k_subset_for_colab.zip"):
    """Create a zip file of the organized dataset"""
    print(f"📦 Creating dataset zip: {zip_name}")
    
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        print(f"❌ Dataset directory not found: {dataset_path}")
        return None
    
    zip_path = Path(zip_name)
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file_path in dataset_path.rglob('*'):
            if file_path.is_file():
                arcname = file_path.relative_to(dataset_path.parent)
                zipf.write(file_path, arcname)
    
    zip_size = zip_path.stat().st_size / (1024 * 1024)  # MB
    print(f"✅ Created zip: {zip_path} ({zip_size:.1f} MB)")
    
    return zip_path

def main():
    print("🚀 140K DATASET PREPARATION FOR COLAB")
    print("=" * 45)
    
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    # Look for dataset zip
    possible_zip_paths = [
        "140k-real-and-fake-faces.zip",
        "datasets/140k-real-and-fake-faces.zip",
        "/content/140k-real-and-fake-faces.zip"
    ]
    
    zip_path = None
    for path in possible_zip_paths:
        if Path(path).exists():
            zip_path = path
            break
    
    if not zip_path:
        print("❌ Dataset zip file not found!")
        print("Please upload one of these files:")
        for path in possible_zip_paths:
            print(f"  - {path}")
        return
    
    # Extract and analyze dataset
    image_info = extract_and_analyze_140k_dataset(zip_path)
    if not image_info:
        return
    
    # Create diverse subset
    subset = create_diverse_subset(image_info, target_size=10000)
    
    # Organize for training
    dataset_info = organize_subset_for_training(subset)
    
    # Create zip for easy upload to Colab
    zip_path = create_dataset_zip("datasets/140k_subset")
    
    print("\n🎉 140K DATASET PREPARATION COMPLETE!")
    print("=" * 40)
    print(f"✅ Organized dataset: datasets/140k_subset/")
    print(f"✅ Dataset zip: {zip_path}")
    print(f"📊 Total images: {dataset_info['total_images']}")
    print(f"📊 Training images: {dataset_info['train_images']}")
    print(f"📊 Validation images: {dataset_info['val_images']}")
    print("\nReady for Colab training!")

if __name__ == "__main__":
    main()
