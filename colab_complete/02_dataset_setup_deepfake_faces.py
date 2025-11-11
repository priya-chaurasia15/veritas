#!/usr/bin/env python3
"""
STEP 2B: Setup Deepfake Faces Dataset  
Upload and verify deepfake_faces_dataset.zip
"""

import os
import zipfile
import shutil
from pathlib import Path
import json

def upload_deepfake_faces_dataset():
    """Upload deepfake_faces_dataset.zip"""
    print("📤 Deepfake Faces Dataset Upload")
    print("=" * 40)
    
    try:
        from google.colab import files
        
        print("Please upload your deepfake_faces_dataset.zip file:")
        print("(This should be the 331.2 MB zip file you created)")
        
        uploaded = files.upload()
        
        if not uploaded:
            print("❌ No file uploaded")
            return False
        
        # Find the zip file
        zip_file = None
        for filename in uploaded.keys():
            if filename.endswith('.zip') and 'deepfake' in filename.lower():
                zip_file = filename
                break
        
        if not zip_file:
            print("❌ No deepfake_faces zip file found")
            print("Expected: deepfake_faces_dataset.zip")
            return False
        
        print(f"✅ Found: {zip_file}")
        
        # Extract dataset
        print(f"📦 Extracting {zip_file}...")
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall('datasets/')
        
        # Clean up zip file
        os.remove(zip_file)
        print(f"✅ Extracted and cleaned up {zip_file}")
        
        return True
        
    except ImportError:
        print("❌ This requires Google Colab environment")
        return False
    except Exception as e:
        print(f"❌ Upload failed: {e}")
        return False

def verify_deepfake_faces_structure():
    """Verify deepfake_faces dataset structure"""
    print("\n🔍 Verifying Deepfake Faces dataset...")
    
    dataset_path = Path('datasets/deepfake_faces')
    
    if not dataset_path.exists():
        print(f"❌ Dataset not found at: {dataset_path}")
        return False
    
    # Check required structure
    required_dirs = ['train/real', 'train/fake', 'val/real', 'val/fake']
    stats = {}
    
    for dir_path in required_dirs:
        full_path = dataset_path / dir_path
        if not full_path.exists():
            print(f"❌ Missing: {dir_path}")
            return False
        
        # Count images
        image_files = [f for f in full_path.iterdir() 
                      if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
        count = len(image_files)
        stats[dir_path] = count
        print(f"✅ {dir_path}: {count} images")
    
    # Verify expected counts (imbalanced dataset)
    expected = {
        'train/real': 2000,
        'train/fake': 1000,
        'val/real': 500, 
        'val/fake': 250
    }
    
    total_images = sum(stats.values())
    expected_total = sum(expected.values())
    
    print(f"\n📊 Dataset Summary:")
    print(f"  Total images: {total_images}")
    print(f"  Expected: {expected_total}")
    print(f"  Note: This dataset is imbalanced (more real than fake)")
    
    if total_images >= 3000:
        print("✅ Good! Dataset has sufficient images.")
    else:
        print("⚠️ Warning: Fewer images than expected")
    
    # Save stats
    stats_data = {
        "dataset_name": "deepfake_faces",
        "total_images": total_images,
        "train_real": stats.get('train/real', 0),
        "train_fake": stats.get('train/fake', 0),
        "val_real": stats.get('val/real', 0),
        "val_fake": stats.get('val/fake', 0),
        "verified_at": "colab_setup",
        "ready_for_training": True,
        "imbalanced": True
    }
    
    with open(dataset_path / 'dataset_stats.json', 'w') as f:
        json.dump(stats_data, f, indent=2)
    
    return True

def main():
    """Main dataset setup function"""
    print("=" * 60)
    print("📦 DEEPFAKE FACES DATASET SETUP")
    print("=" * 60)
    
    # Create datasets directory
    os.makedirs('datasets', exist_ok=True)
    
    # Upload dataset
    if upload_deepfake_faces_dataset():
        # Verify structure
        if verify_deepfake_faces_structure():
            print("\n✅ Deepfake Faces dataset setup complete!")
            print("📋 Next step: Run 04_train_deepfake_faces_continued.py")
        else:
            print("\n❌ Dataset verification failed")
            print("Please check your dataset structure")
    else:
        print("\n❌ Dataset upload failed")
        print("Please try uploading deepfake_faces_dataset.zip again")

if __name__ == "__main__":
    main()
