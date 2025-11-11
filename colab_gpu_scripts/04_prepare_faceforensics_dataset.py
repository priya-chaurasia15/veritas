#!/usr/bin/env python3
"""
Prepare FaceForensics++ Dataset for Colab Training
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

def extract_and_analyze_faceforensics(zip_path):
    """Extract and analyze the FaceForensics++ dataset"""
    print("📦 EXTRACTING FACEFORENSICS++ DATASET")
    print("=" * 40)
    
    if not Path(zip_path).exists():
        print(f"❌ Dataset zip not found: {zip_path}")
        print("Please upload the faceforensics.zip file")
        return None
    
    # Extract dataset
    extract_path = Path("datasets/faceforensics_full")
    extract_path.mkdir(parents=True, exist_ok=True)
    
    print(f"📂 Extracting to: {extract_path}")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    
    # Find all images and analyze them
    print("🔍 Analyzing FaceForensics++ structure...")
    image_info = []
    
    # FaceForensics++ typically has different manipulation methods
    manipulation_methods = ['Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']
    
    for root, dirs, files in os.walk(extract_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                file_path = Path(root) / file
                
                try:
                    # Get image info
                    with Image.open(file_path) as img:
                        width, height = img.size
                        file_size = file_path.stat().st_size
                        
                        # Determine label and manipulation method from path
                        path_str = str(file_path).lower()
                        
                        # Determine if real or fake
                        if any(method.lower() in path_str for method in manipulation_methods):
                            label = 'fake'
                            # Determine manipulation method
                            manipulation_type = 'unknown'
                            for method in manipulation_methods:
                                if method.lower() in path_str:
                                    manipulation_type = method
                                    break
                        elif 'real' in path_str or 'original' in path_str or 'youtube' in path_str:
                            label = 'real'
                            manipulation_type = 'none'
                        else:
                            # Default classification based on folder structure
                            if 'fake' in path_str or 'manipulated' in path_str:
                                label = 'fake'
                                manipulation_type = 'unknown'
                            else:
                                label = 'real'
                                manipulation_type = 'none'
                        
                        image_info.append({
                            'path': file_path,
                            'width': width,
                            'height': height,
                            'size': file_size,
                            'label': label,
                            'manipulation_type': manipulation_type,
                            'resolution_category': categorize_resolution(width, height),
                            'quality_score': calculate_quality_score(width, height, file_size)
                        })
                        
                except Exception as e:
                    print(f"⚠️  Error processing {file_path}: {e}")
                    continue
    
    print(f"✅ Found {len(image_info)} valid images")
    
    # Print distribution by manipulation type
    manipulation_dist = defaultdict(int)
    for img in image_info:
        manipulation_dist[img['manipulation_type']] += 1
    
    print("📊 Manipulation type distribution:")
    for method, count in manipulation_dist.items():
        print(f"  {method}: {count} images")
    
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

def calculate_quality_score(width, height, file_size):
    """Calculate a quality score based on resolution and file size"""
    resolution_score = min(width, height) / 512.0  # Normalize to 512
    size_score = min(file_size / (100 * 1024), 1.0)  # Normalize to 100KB
    return (resolution_score + size_score) / 2.0

def create_diverse_faceforensics_subset(image_info, target_size=5000):
    """Create a diverse subset from FaceForensics++ dataset"""
    print(f"🎯 CREATING DIVERSE FACEFORENSICS++ SUBSET ({target_size} images)")
    print("=" * 55)
    
    # Group by label, manipulation type, and resolution
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    
    for img in image_info:
        grouped[img['label']][img['manipulation_type']][img['resolution_category']].append(img)
    
    # Print detailed distribution
    print("📊 Original distribution:")
    for label in grouped:
        print(f"  {label.upper()}:")
        for manip_type in grouped[label]:
            total_in_type = sum(len(grouped[label][manip_type][res]) for res in grouped[label][manip_type])
            print(f"    {manip_type}: {total_in_type} images")
            for res_cat in grouped[label][manip_type]:
                print(f"      {res_cat}: {len(grouped[label][manip_type][res_cat])}")
    
    # Create balanced subset
    subset = []
    target_per_label = target_size // 2  # 2500 real, 2500 fake
    
    for label in ['real', 'fake']:
        label_images = []
        
        if label == 'real':
            # For real images, sample from all available
            all_real = []
            for manip_type in grouped[label]:
                for res_cat in grouped[label][manip_type]:
                    all_real.extend(grouped[label][manip_type][res_cat])
            
            # Sort by quality and take diverse sample
            all_real.sort(key=lambda x: x['quality_score'], reverse=True)
            
            # Take samples from different quality tiers
            high_quality = all_real[:len(all_real)//3]
            medium_quality = all_real[len(all_real)//3:2*len(all_real)//3]
            low_quality = all_real[2*len(all_real)//3:]
            
            # Sample proportionally from each tier
            samples_high = min(target_per_label//2, len(high_quality))
            samples_medium = min(target_per_label//3, len(medium_quality))
            samples_low = min(target_per_label - samples_high - samples_medium, len(low_quality))
            
            if samples_high > 0:
                label_images.extend(random.sample(high_quality, samples_high))
            if samples_medium > 0:
                label_images.extend(random.sample(medium_quality, samples_medium))
            if samples_low > 0:
                label_images.extend(random.sample(low_quality, samples_low))
            
            print(f"  Selected {len(label_images)} real images (H:{samples_high}, M:{samples_medium}, L:{samples_low})")
        
        else:  # fake images
            # For fake images, ensure diversity across manipulation methods
            manipulation_methods = list(grouped[label].keys())
            samples_per_method = target_per_label // len(manipulation_methods)
            
            for manip_type in manipulation_methods:
                method_images = []
                for res_cat in grouped[label][manip_type]:
                    method_images.extend(grouped[label][manip_type][res_cat])
                
                if method_images:
                    # Sort by quality and sample
                    method_images.sort(key=lambda x: x['quality_score'], reverse=True)
                    samples_to_take = min(samples_per_method, len(method_images))
                    
                    # Take from different quality levels
                    if samples_to_take > 0:
                        sampled = []
                        step = len(method_images) // samples_to_take if samples_to_take > 0 else 1
                        for i in range(0, len(method_images), step):
                            if len(sampled) < samples_to_take:
                                sampled.append(method_images[i])
                        
                        label_images.extend(sampled)
                        print(f"  Selected {len(sampled)} {manip_type} images")
            
            # Fill remaining slots if needed
            if len(label_images) < target_per_label:
                remaining_needed = target_per_label - len(label_images)
                all_fake = []
                for manip_type in grouped[label]:
                    for res_cat in grouped[label][manip_type]:
                        all_fake.extend(grouped[label][manip_type][res_cat])
                
                available = [img for img in all_fake if img not in label_images]
                if available:
                    additional = random.sample(available, min(remaining_needed, len(available)))
                    label_images.extend(additional)
                    print(f"  Added {len(additional)} additional fake images")
        
        subset.extend(label_images[:target_per_label])
    
    print(f"✅ Created subset with {len(subset)} images")
    
    # Verify balance
    real_count = sum(1 for img in subset if img['label'] == 'real')
    fake_count = sum(1 for img in subset if img['label'] == 'fake')
    print(f"📊 Final balance: {real_count} real, {fake_count} fake")
    
    # Print manipulation method distribution in subset
    manip_dist = defaultdict(int)
    for img in subset:
        manip_dist[img['manipulation_type']] += 1
    
    print("📊 Subset manipulation distribution:")
    for method, count in manip_dist.items():
        print(f"  {method}: {count} images")
    
    return subset

def organize_faceforensics_for_training(subset, output_dir="datasets/faceforensics_subset"):
    """Organize FaceForensics++ subset into train/val structure"""
    print(f"🗂️  ORGANIZING FACEFORENSICS++ SUBSET FOR TRAINING")
    print("=" * 45)
    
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
    
    # Copy files with metadata preservation
    def copy_subset_with_metadata(subset_data, split_name):
        for i, img_info in enumerate(subset_data):
            src_path = img_info['path']
            label = img_info['label']
            manip_type = img_info['manipulation_type']
            
            # Create descriptive filename
            ext = src_path.suffix
            dst_filename = f"{split_name}_{label}_{manip_type}_{i:05d}{ext}"
            dst_path = output_path / split_name / label / dst_filename
            
            try:
                shutil.copy2(src_path, dst_path)
            except Exception as e:
                print(f"⚠️  Error copying {src_path}: {e}")
    
    print("📁 Copying training images...")
    copy_subset_with_metadata(train_subset, 'train')
    
    print("📁 Copying validation images...")
    copy_subset_with_metadata(val_subset, 'val')
    
    # Create detailed dataset info
    dataset_info = {
        'name': 'FaceForensics++_Subset',
        'total_images': len(subset),
        'train_images': len(train_subset),
        'val_images': len(val_subset),
        'train_real': sum(1 for img in train_subset if img['label'] == 'real'),
        'train_fake': sum(1 for img in train_subset if img['label'] == 'fake'),
        'val_real': sum(1 for img in val_subset if img['label'] == 'real'),
        'val_fake': sum(1 for img in val_subset if img['label'] == 'fake'),
        'manipulation_methods': list(set(img['manipulation_type'] for img in subset)),
        'resolution_distribution': {
            'high': sum(1 for img in subset if img['resolution_category'] == 'high'),
            'medium': sum(1 for img in subset if img['resolution_category'] == 'medium'),
            'low': sum(1 for img in subset if img['resolution_category'] == 'low'),
            'very_low': sum(1 for img in subset if img['resolution_category'] == 'very_low')
        },
        'manipulation_distribution': {
            method: sum(1 for img in subset if img['manipulation_type'] == method)
            for method in set(img['manipulation_type'] for img in subset)
        }
    }
    
    # Save dataset info
    with open(output_path / 'dataset_info.json', 'w') as f:
        json.dump(dataset_info, f, indent=2)
    
    print("✅ FaceForensics++ dataset organization complete!")
    print(f"📊 Train: {dataset_info['train_images']} images")
    print(f"📊 Val: {dataset_info['val_images']} images")
    print(f"📊 Manipulation methods: {len(dataset_info['manipulation_methods'])}")
    print(f"📁 Output: {output_path}")
    
    return dataset_info

def create_faceforensics_zip(dataset_dir, zip_name="faceforensics_subset_for_colab.zip"):
    """Create a zip file of the organized FaceForensics++ dataset"""
    print(f"📦 Creating FaceForensics++ dataset zip: {zip_name}")
    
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
    print("🚀 FACEFORENSICS++ DATASET PREPARATION FOR COLAB")
    print("=" * 50)
    
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    # Look for dataset zip
    possible_zip_paths = [
        "faceforensics.zip",
        "datasets/faceforensics.zip",
        "/content/faceforensics.zip",
        "sorokin-faceforensics.zip"
    ]
    
    zip_path = None
    for path in possible_zip_paths:
        if Path(path).exists():
            zip_path = path
            break
    
    if not zip_path:
        print("❌ FaceForensics++ dataset zip file not found!")
        print("Please upload one of these files:")
        for path in possible_zip_paths:
            print(f"  - {path}")
        return
    
    # Extract and analyze dataset
    image_info = extract_and_analyze_faceforensics(zip_path)
    if not image_info:
        return
    
    # Create diverse subset
    subset = create_diverse_faceforensics_subset(image_info, target_size=5000)
    
    # Organize for training
    dataset_info = organize_faceforensics_for_training(subset)
    
    # Create zip for easy upload to Colab
    zip_path = create_faceforensics_zip("datasets/faceforensics_subset")
    
    print("\n🎉 FACEFORENSICS++ DATASET PREPARATION COMPLETE!")
    print("=" * 50)
    print(f"✅ Organized dataset: datasets/faceforensics_subset/")
    print(f"✅ Dataset zip: {zip_path}")
    print(f"📊 Total images: {dataset_info['total_images']}")
    print(f"📊 Training images: {dataset_info['train_images']}")
    print(f"📊 Validation images: {dataset_info['val_images']}")
    print(f"📊 Manipulation methods: {dataset_info['manipulation_methods']}")
    print("\nReady for Colab training!")

if __name__ == "__main__":
    main()
