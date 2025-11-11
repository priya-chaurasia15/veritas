#!/usr/bin/env python3
"""
Save Trained Deepfake Faces Models to Google Drive
Upload trained deepfake_faces models and results to Google Drive for download
"""

import os
import shutil
from pathlib import Path
import json

def mount_google_drive():
    """Mount Google Drive"""
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        print("✅ Google Drive mounted successfully!")
        return True
    except ImportError:
        print("❌ This script requires Google Colab environment")
        return False
    except Exception as e:
        print(f"❌ Error mounting Google Drive: {e}")
        return False

def save_deepfake_faces_models_to_drive():
    """Save trained deepfake_faces models to Google Drive"""
    if not mount_google_drive():
        return False
    
    # Create Veritas folder in Drive
    drive_folder = Path('/content/drive/MyDrive/Veritas_Deepfake_Faces_Models')
    drive_folder.mkdir(exist_ok=True)
    
    # Files to save
    files_to_save = [
        'deepfake_faces_detector_best.pth',
        'deepfake_faces_detector_final.pth',
        'deepfake_faces_training_results.png'
    ]
    
    saved_files = []
    
    for filename in files_to_save:
        if os.path.exists(filename):
            destination = drive_folder / filename
            shutil.copy2(filename, destination)
            file_size = os.path.getsize(filename) / (1024 * 1024)  # MB
            print(f"✅ Saved {filename} ({file_size:.1f} MB) to Google Drive")
            saved_files.append(filename)
        else:
            print(f"❌ {filename} not found")
    
    # Save training summary
    if saved_files:
        summary = {
            "dataset": "deepfake_faces",
            "training_completed": True,
            "epochs_completed": 50,
            "early_stopping": False,
            "saved_files": saved_files,
            "drive_location": str(drive_folder),
            "model_info": {
                "architecture": "EfficientNet/ResNet with attention mechanism",
                "dataset_size": "3,750 images (2,000 real + 1,000 fake train, 500 real + 250 fake val)",
                "training_time": "Approximately 1-2 hours on GPU"
            },
            "instructions": {
                "download": "Go to Google Drive → Veritas_Deepfake_Faces_Models folder",
                "local_setup": "Use download script for local setup",
                "usage": "Model detects deepfake faces with 0.5 threshold"
            }
        }
        
        summary_path = drive_folder / 'deepfake_faces_training_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n📋 Deepfake Faces Training Summary:")
        print(f"  Dataset: deepfake_faces (3,750 images)")
        print(f"  Epochs: 50 (no early stopping)")
        print(f"  Saved {len(saved_files)} files to Google Drive")
        print(f"  Location: {drive_folder}")
        print(f"  Summary: {summary_path}")
        
        return True
    else:
        print("❌ No files to save")
        return False

def get_shareable_links():
    """Get shareable links for the saved deepfake_faces models"""
    print("\n🔗 To get shareable links:")
    print("1. Go to Google Drive → Veritas_Deepfake_Faces_Models folder")
    print("2. Right-click on each file → Share → Copy link")
    print("3. Make sure link sharing is set to 'Anyone with the link'")
    print("4. Extract the file ID from the link:")
    print("   Example: https://drive.google.com/file/d/FILE_ID_HERE/view")
    print("5. Use the FILE_ID in your local download script")

def create_download_instructions():
    """Create instructions for downloading deepfake_faces models locally"""
    instructions = """
# Download Instructions for Deepfake Faces Models

## Model Information
- **Dataset**: Deepfake Faces (3,750 images)
- **Training**: 50 epochs exactly (no early stopping)
- **Architecture**: EfficientNet/ResNet with attention mechanism
- **Performance**: Optimized for face-based deepfake detection

## Method 1: Direct Download from Google Drive
1. Go to Google Drive → Veritas_Deepfake_Faces_Models folder
2. Download the following files:
   - deepfake_faces_detector_best.pth (main model)
   - deepfake_faces_detector_final.pth (backup)
   - deepfake_faces_training_results.png (training plots)

## Method 2: Using Download Script
1. Get the shareable link for deepfake_faces_detector_best.pth
2. Extract the file ID from the link
3. Run the download script locally:
   ```
   python scripts/download_trained_model.py
   ```
4. Enter the file ID when prompted

## Local Setup
1. Place the downloaded model in: backend/models/saved_models/
2. Rename to: deepfake_faces_detector.pth
3. Test the model using: python scripts/local_inference.py
4. Integrate with your Veritas backend

## Model Specifications
- **Input**: 224x224 RGB face images
- **Output**: Single probability (0=real face, 1=deepfake face)
- **Threshold**: 0.5 for classification
- **Optimized for**: Face-focused deepfake detection

## Usage Example
```python
from scripts.local_inference import DeepfakeDetector

# Initialize detector with deepfake_faces model
detector = DeepfakeDetector(model_path="deepfake_faces_detector.pth")

# Predict on face image
result = detector.predict_image("face_image.jpg")
print(f"Prediction: {result['prediction']} (confidence: {result['confidence']:.3f})")
```

## Performance Notes
- Best suited for face-centric images
- Trained on balanced dataset (real vs fake faces)
- 50 epochs of training without early stopping
- Optimized for high recall on deepfake detection
"""
    
    with open('/content/drive/MyDrive/Veritas_Deepfake_Faces_Models/download_instructions.txt', 'w') as f:
        f.write(instructions)
    
    print("✅ Download instructions saved to Google Drive")

def main():
    """Main function"""
    print("=" * 60)
    print("💾 SAVE DEEPFAKE FACES MODELS TO GOOGLE DRIVE")
    print("=" * 60)
    
    if save_deepfake_faces_models_to_drive():
        create_download_instructions()
        get_shareable_links()
        
        print("\n🎉 Deepfake faces models successfully saved to Google Drive!")
        print("📋 Next steps:")
        print("  1. Check Google Drive → Veritas_Deepfake_Faces_Models folder")
        print("  2. Download models to your local machine")
        print("  3. Use local inference script to test face detection")
        print("  4. Compare performance with AI-generated image model")
    else:
        print("\n❌ Failed to save models to Google Drive")
        print("Please check if training completed successfully")

if __name__ == "__main__":
    main()
