#!/usr/bin/env python3
"""
Upload and Extract Dataset for Google Colab Training
Handles dataset zip upload, extraction, and verification
Run this AFTER 01_colab_setup_environment.py
"""

import os
import zipfile
import json
from pathlib import Path
import shutil
from google.colab import files
import time

def upload_dataset_zip():
    """Upload dataset zip file to Colab"""
    print("📁 UPLOADING DATASET ZIP FILE")
    print("=" * 35)
    
    print("Please select your dataset zip file to upload...")
    print("Recommended: balanced_140k_final_colab.zip (287 MB)")
    print("Alternative: 140k_corrected_balanced_colab.zip (343 MB)")
    
    # Upload files
    uploaded = files.upload()
    
    if not uploaded:
        print("❌ No files uploaded!")
        return None
    
    # Find the uploaded zip file
    zip_file = None
    for filename in uploaded.keys():
        if filename.endswith('.zip'):
            zip_file = filename
            break
    
    if not zip_file:
        print("❌ No zip file found in uploaded files!")
        return None
    
    print(f"✅ Uploaded: {zip_file}")
    file_size = os.path.getsize(zip_file) / (1024 * 1024)  # MB
    print(f"📊 File size: {file_size:.1f} MB")
    
    return zip_file

def extract_dataset(zip_file):
    """Extract and organize the dataset"""
    print(f"\n📦 EXTRACTING DATASET: {zip_file}")
    print("=" * 40)
    
    # Create extraction directory
    extract_dir = Path("datasets")
    extract_dir.mkdir(exist_ok=True)
    
    print(f"📂 Extracting to: {extract_dir}")
    
    try:
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        
        print("✅ Extraction completed successfully!")
        
        # Find the extracted dataset directory
        extracted_dirs = [d for d in extract_dir.iterdir() if d.is_dir()]
        
        if not extracted_dirs:
            print("❌ No directories found after extraction!")
            return None
        
        # Find the main dataset directory
        dataset_dir = None
        for dir_path in extracted_dirs:
            if (dir_path / "train").exists() and (dir_path / "val").exists():
                dataset_dir = dir_path
                break
        
        if not dataset_dir:
            print("❌ Could not find dataset with train/val structure!")
            print("Available directories:")
            for dir_path in extracted_dirs:
                print(f"  - {dir_path}")
            return None
        
        print(f"✅ Found dataset directory: {dataset_dir}")
        return dataset_dir
        
    except Exception as e:
        print(f"❌ Extraction failed: {e}")
        return None

def verify_dataset_structure(dataset_dir):
    """Verify the dataset has correct structure and content"""
    print(f"\n🔍 VERIFYING DATASET STRUCTURE")
    print("=" * 35)
    
    # Check required directories
    required_dirs = [
        dataset_dir / "train" / "real",
        dataset_dir / "train" / "fake", 
        dataset_dir / "val" / "real",
        dataset_dir / "val" / "fake"
    ]
    
    for req_dir in required_dirs:
        if not req_dir.exists():
            print(f"❌ Missing directory: {req_dir}")
            return False
        
        # Count files in directory
        files = list(req_dir.glob("*"))
        image_files = [f for f in files if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
        print(f"✅ {req_dir.name}: {len(image_files)} images")
    
    # Load and display dataset info if available
    info_file = dataset_dir / "dataset_info.json"
    if info_file.exists():
        print(f"\n📊 DATASET INFORMATION")
        print("-" * 25)
        
        try:
            with open(info_file, 'r') as f:
                info = json.load(f)
            
            for key, value in info.items():
                print(f"  {key}: {value}")
                
        except Exception as e:
            print(f"⚠️  Could not read dataset info: {e}")
    
    # Count actual files
    train_real = len(list((dataset_dir / "train" / "real").glob("*")))
    train_fake = len(list((dataset_dir / "train" / "fake").glob("*")))
    val_real = len(list((dataset_dir / "val" / "real").glob("*")))
    val_fake = len(list((dataset_dir / "val" / "fake").glob("*")))
    
    total_images = train_real + train_fake + val_real + val_fake
    
    print(f"\n📈 ACTUAL FILE COUNTS")
    print("-" * 20)
    print(f"  Training: {train_real} real + {train_fake} fake = {train_real + train_fake}")
    print(f"  Validation: {val_real} real + {val_fake} fake = {val_real + val_fake}")
    print(f"  Total: {total_images} images")
    
    # Check balance
    if train_real > 0 and train_fake > 0:
        balance_ratio = min(train_real, train_fake) / max(train_real, train_fake)
        print(f"  Balance ratio: {balance_ratio:.2f} (1.0 = perfect balance)")
        
        if balance_ratio > 0.8:
            print("✅ Dataset is well balanced!")
        else:
            print("⚠️  Dataset is imbalanced")
    else:
        print("❌ Missing real or fake images in training set!")
        return False
    
    return True

def create_colab_config(dataset_dir):
    """Update Colab config with dataset information"""
    print(f"\n⚙️  UPDATING COLAB CONFIGURATION")
    print("=" * 35)
    
    # Load existing config
    config_file = Path("colab_config.json")
    if config_file.exists():
        with open(config_file, 'r') as f:
            config = json.load(f)
    else:
        config = {}
    
    # Add dataset information
    config.update({
        "dataset_ready": True,
        "dataset_path": str(dataset_dir),
        "dataset_extracted": True,
        "upload_timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    })
    
    # Save updated config
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"✅ Config updated: {config_file}")
    print(f"📁 Dataset path: {dataset_dir}")

def cleanup_zip_file(zip_file):
    """Clean up the uploaded zip file to save space"""
    print(f"\n🧹 CLEANING UP")
    print("=" * 15)
    
    try:
        file_size = os.path.getsize(zip_file) / (1024 * 1024)
        os.remove(zip_file)
        print(f"✅ Removed zip file: {zip_file} ({file_size:.1f} MB freed)")
    except Exception as e:
        print(f"⚠️  Could not remove zip file: {e}")

def main():
    """Main function to handle dataset upload and extraction"""
    print("📁 GOOGLE COLAB DATASET UPLOAD & EXTRACTION")
    print("=" * 50)
    print("Run this AFTER 01_colab_setup_environment.py")
    print("=" * 50)
    
    # Step 1: Upload dataset zip
    zip_file = upload_dataset_zip()
    if not zip_file:
        print("❌ Dataset upload failed!")
        return
    
    # Step 2: Extract dataset
    dataset_dir = extract_dataset(zip_file)
    if not dataset_dir:
        print("❌ Dataset extraction failed!")
        return
    
    # Step 3: Verify dataset structure
    if not verify_dataset_structure(dataset_dir):
        print("❌ Dataset verification failed!")
        return
    
    # Step 4: Update configuration
    create_colab_config(dataset_dir)
    
    # Step 5: Cleanup
    cleanup_zip_file(zip_file)
    
    print(f"\n🎉 DATASET UPLOAD & EXTRACTION COMPLETE!")
    print("=" * 45)
    print(f"✅ Dataset ready at: {dataset_dir}")
    print(f"✅ Configuration updated")
    print(f"✅ Ready for training!")
    
    print(f"\n🚀 NEXT STEP:")
    print("Run the training script:")
    print("!python 03_train_140k_calibrated.py")

if __name__ == "__main__":
    main()
