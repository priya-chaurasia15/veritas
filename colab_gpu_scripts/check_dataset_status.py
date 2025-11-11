#!/usr/bin/env python3
"""
Check Dataset Status in Google Colab
Diagnose dataset availability and structure
"""

import os
import json
from pathlib import Path

def check_dataset_status():
    """Check current dataset status in Colab"""
    print("🔍 CHECKING DATASET STATUS")
    print("=" * 30)
    
    # Check current directory
    print(f"📂 Current directory: {os.getcwd()}")
    
    # Check if datasets directory exists
    datasets_dir = Path("datasets")
    if datasets_dir.exists():
        print(f"✅ Found datasets directory: {datasets_dir}")
        
        # List all subdirectories
        subdirs = [item for item in datasets_dir.iterdir() if item.is_dir()]
        print(f"📁 Available dataset directories ({len(subdirs)}):")
        
        for subdir in subdirs:
            # Check if it has train/val structure
            has_train = (subdir / "train").exists()
            has_val = (subdir / "val").exists()
            
            if has_train and has_val:
                # Count images
                train_real = len(list((subdir / "train" / "real").glob("*"))) if (subdir / "train" / "real").exists() else 0
                train_fake = len(list((subdir / "train" / "fake").glob("*"))) if (subdir / "train" / "fake").exists() else 0
                val_real = len(list((subdir / "val" / "real").glob("*"))) if (subdir / "val" / "real").exists() else 0
                val_fake = len(list((subdir / "val" / "fake").glob("*"))) if (subdir / "val" / "fake").exists() else 0
                
                total = train_real + train_fake + val_real + val_fake
                print(f"  ✅ {subdir.name}: {total} images (Train: {train_real}R+{train_fake}F, Val: {val_real}R+{val_fake}F)")
                
                # Check for dataset info
                info_file = subdir / "dataset_info.json"
                if info_file.exists():
                    try:
                        with open(info_file, 'r') as f:
                            info = json.load(f)
                        print(f"     📊 Info: {info.get('name', 'Unknown')} - {info.get('total_images', 'Unknown')} total")
                    except:
                        print(f"     ⚠️  Could not read dataset info")
            else:
                print(f"  ❌ {subdir.name}: Missing train/val structure")
    else:
        print("❌ No datasets directory found")
    
    # Check for config file
    config_file = Path("colab_config.json")
    if config_file.exists():
        print(f"\n⚙️  CONFIGURATION STATUS")
        print("-" * 25)
        try:
            with open(config_file, 'r') as f:
                config = json.load(f)
            
            for key, value in config.items():
                print(f"  {key}: {value}")
                
        except Exception as e:
            print(f"❌ Could not read config: {e}")
    else:
        print(f"\n❌ No colab_config.json found")
    
    # Check for any zip files
    zip_files = list(Path(".").glob("*.zip"))
    if zip_files:
        print(f"\n📦 ZIP FILES FOUND ({len(zip_files)}):")
        print("-" * 20)
        for zip_file in zip_files:
            size_mb = zip_file.stat().st_size / (1024 * 1024)
            print(f"  📁 {zip_file.name}: {size_mb:.1f} MB")
    else:
        print(f"\n📦 No zip files found in current directory")

def provide_recommendations():
    """Provide recommendations based on current status"""
    print(f"\n💡 RECOMMENDATIONS")
    print("=" * 20)
    
    datasets_dir = Path("datasets")
    
    # Check if we have a working dataset
    working_datasets = []
    if datasets_dir.exists():
        for subdir in datasets_dir.iterdir():
            if (subdir.is_dir() and 
                (subdir / "train").exists() and 
                (subdir / "val").exists() and
                (subdir / "train" / "real").exists() and
                (subdir / "train" / "fake").exists()):
                
                train_real = len(list((subdir / "train" / "real").glob("*")))
                train_fake = len(list((subdir / "train" / "fake").glob("*")))
                
                if train_real > 0 and train_fake > 0:
                    working_datasets.append(subdir)
    
    if working_datasets:
        best_dataset = max(working_datasets, key=lambda d: len(list(d.rglob("*"))))
        print(f"✅ READY FOR TRAINING!")
        print(f"   Best dataset: {best_dataset}")
        print(f"   Next step: !python 03_train_140k_calibrated.py")
    else:
        print(f"❌ NO WORKING DATASET FOUND")
        print(f"   You need to:")
        print(f"   1. Upload your dataset zip file")
        print(f"   2. Run: !python 02_upload_and_extract_dataset.py")
        print(f"   3. Then: !python 03_train_140k_calibrated.py")

def main():
    """Main diagnostic function"""
    print("🔍 GOOGLE COLAB DATASET DIAGNOSTIC")
    print("=" * 40)
    
    check_dataset_status()
    provide_recommendations()

if __name__ == "__main__":
    main()
