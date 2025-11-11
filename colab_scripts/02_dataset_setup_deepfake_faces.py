#!/usr/bin/env python3
"""
Dataset Setup Script for Deepfake Faces Dataset - Google Colab
Handles deepfake_faces dataset upload, extraction, and verification
"""

import os
import zipfile
import shutil
from pathlib import Path
import json

def upload_deepfake_faces_dataset():
    """Upload and extract deepfake_faces dataset"""
    print("📤 Deepfake Faces Dataset Upload Options:")
    print("1. Upload zip file manually")
    print("2. Mount Google Drive")
    print("3. Use pre-uploaded dataset")
    
    choice = input("Choose option (1/2/3): ").strip()
    
    if choice == "1":
        return upload_zip_file()
    elif choice == "2":
        return mount_google_drive()
    elif choice == "3":
        return use_existing_dataset()
    else:
        print("❌ Invalid choice")
        return False

def upload_zip_file():
    """Handle manual zip file upload"""
    print("\n📦 Manual zip file upload for deepfake_faces...")
    
    try:
        from google.colab import files
        
        print("Please upload your deepfake_faces_dataset.zip file:")
        uploaded = files.upload()
        
        if not uploaded:
            print("❌ No file uploaded")
            return False
        
        # Extract the uploaded file
        for filename in uploaded.keys():
            print(f"📦 Extracting {filename}...")
            
            if filename.endswith('.zip'):
                with zipfile.ZipFile(filename, 'r') as zip_ref:
                    zip_ref.extractall('datasets/')
                
                # Clean up zip file
                os.remove(filename)
                print(f"✅ Extracted and cleaned up {filename}")
                return True
            else:
                print(f"❌ {filename} is not a zip file")
                return False
                
    except ImportError:
        print("❌ This function requires Google Colab environment")
        return False
    except Exception as e:
        print(f"❌ Error uploading file: {e}")
        return False

def mount_google_drive():
    """Mount Google Drive and copy deepfake_faces dataset"""
    print("\n💾 Mounting Google Drive...")
    
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        
        print("📁 Google Drive mounted successfully!")
        print("Please specify the path to your deepfake_faces dataset in Google Drive:")
        print("Example: /content/drive/MyDrive/deepfake_faces_dataset.zip")
        
        drive_path = input("Enter path: ").strip()
        
        if not os.path.exists(drive_path):
            print(f"❌ File not found: {drive_path}")
            return False
        
        if drive_path.endswith('.zip'):
            print(f"📦 Extracting {drive_path}...")
            with zipfile.ZipFile(drive_path, 'r') as zip_ref:
                zip_ref.extractall('datasets/')
            print("✅ Dataset extracted from Google Drive")
            return True
        else:
            # Copy directory
            dataset_name = os.path.basename(drive_path)
            shutil.copytree(drive_path, f'datasets/{dataset_name}')
            print(f"✅ Dataset copied from Google Drive to datasets/{dataset_name}")
            return True
            
    except ImportError:
        print("❌ This function requires Google Colab environment")
        return False
    except Exception as e:
        print(f"❌ Error mounting Google Drive: {e}")
        return False

def use_existing_dataset():
    """Use pre-uploaded deepfake_faces dataset"""
    print("\n📂 Looking for existing deepfake_faces datasets...")
    
    if os.path.exists('datasets') and os.listdir('datasets'):
        print("Found existing datasets:")
        for item in os.listdir('datasets'):
            print(f"  - {item}")
        
        # Check if deepfake_faces exists
        if os.path.exists('datasets/deepfake_faces'):
            print("✅ deepfake_faces dataset found!")
            return True
        else:
            print("❌ deepfake_faces dataset not found")
            return False
    else:
        print("❌ No existing datasets found")
        return False

def verify_deepfake_faces_structure():
    """Verify deepfake_faces dataset has correct structure"""
    print("\n🔍 Verifying deepfake_faces dataset structure...")
    
    # Look for deepfake_faces dataset
    dataset_path = Path('datasets/deepfake_faces')
    
    if not dataset_path.exists():
        # Check if there's any dataset folder that might be deepfake_faces
        dataset_folders = [d for d in Path('datasets').iterdir() if d.is_dir()]
        if dataset_folders:
            print("Found dataset folders:")
            for folder in dataset_folders:
                print(f"  - {folder.name}")
            
            # Check if any folder contains deepfake_faces structure
            for folder in dataset_folders:
                if (folder / 'train' / 'real').exists() and (folder / 'train' / 'fake').exists():
                    if folder.name != 'deepfake_faces':
                        print(f"Renaming {folder.name} to deepfake_faces...")
                        folder.rename(Path('datasets/deepfake_faces'))
                        dataset_path = Path('datasets/deepfake_faces')
                        break
            
            if not dataset_path.exists():
                print("❌ No valid deepfake_faces dataset structure found")
                return False
        else:
            print("❌ No dataset folders found")
            return False
    
    # Check required structure
    required_dirs = ['train/real', 'train/fake', 'val/real', 'val/fake']
    missing_dirs = []
    
    for dir_path in required_dirs:
        full_path = dataset_path / dir_path
        if not full_path.exists():
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print(f"❌ Missing directories: {missing_dirs}")
        print("Expected structure:")
        print("datasets/deepfake_faces/")
        print("  ├── train/")
        print("  │   ├── real/")
        print("  │   └── fake/")
        print("  └── val/")
        print("      ├── real/")
        print("      └── fake/")
        return False
    
    # Count images
    stats = {}
    total_images = 0
    
    for dir_path in required_dirs:
        full_path = dataset_path / dir_path
        image_files = [f for f in full_path.iterdir() 
                      if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
        count = len(image_files)
        stats[dir_path] = count
        total_images += count
        print(f"✅ {dir_path}: {count} images")
    
    print(f"\n📊 Total images: {total_images}")
    
    # Save stats
    stats_data = {
        "dataset_name": "deepfake_faces",
        "total_images": total_images,
        "train_real": stats.get('train/real', 0),
        "train_fake": stats.get('train/fake', 0),
        "val_real": stats.get('val/real', 0),
        "val_fake": stats.get('val/fake', 0),
        "verified_at": "colab_setup"
    }
    
    with open(dataset_path / 'dataset_stats.json', 'w') as f:
        json.dump(stats_data, f, indent=2)
    
    if total_images > 0:
        print("✅ Deepfake faces dataset structure verified and ready for training!")
        print(f"📋 Dataset info:")
        print(f"  - Train: {stats.get('train/real', 0)} real + {stats.get('train/fake', 0)} fake")
        print(f"  - Val: {stats.get('val/real', 0)} real + {stats.get('val/fake', 0)} fake")
        return True
    else:
        print("❌ No images found in dataset")
        return False

def main():
    """Main dataset setup function for deepfake_faces"""
    print("=" * 60)
    print("📦 DEEPFAKE FACES DATASET SETUP FOR COLAB")
    print("=" * 60)
    
    # Create datasets directory
    os.makedirs('datasets', exist_ok=True)
    
    # Upload dataset
    if upload_deepfake_faces_dataset():
        # Verify structure
        if verify_deepfake_faces_structure():
            print("\n✅ Deepfake faces dataset setup complete!")
            print("📋 Next step: Run 03_train_deepfake_faces.py to start training")
            print("🎯 Training will run for EXACTLY 50 epochs with no early stopping")
        else:
            print("\n❌ Dataset verification failed")
            print("Please check your dataset structure and try again")
    else:
        print("\n❌ Dataset upload failed")
        print("Please try again or check your files")

if __name__ == "__main__":
    main()
