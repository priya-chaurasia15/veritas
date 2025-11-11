#!/usr/bin/env python3
"""
STEP 5: Save AI Generated Model to Google Drive
Save the trained AI Generated model and results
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

def save_ai_generated_model():
    """Save AI Generated model to Google Drive"""
    print("💾 Saving AI Generated Model to Google Drive...")
    
    if not mount_google_drive():
        return False
    
    # Create folder for AI Generated model
    drive_folder = Path('/content/drive/MyDrive/Veritas_AI_Generated_Model')
    drive_folder.mkdir(exist_ok=True)
    
    # Files to save
    files_to_save = [
        'ai_generated_model_best.pth',
        'ai_generated_model_final.pth',
        'ai_generated_training_results.png'
    ]
    
    saved_files = []
    
    for filename in files_to_save:
        if os.path.exists(filename):
            destination = drive_folder / filename
            shutil.copy2(filename, destination)
            file_size = os.path.getsize(filename) / (1024 * 1024)  # MB
            print(f"✅ Saved {filename} ({file_size:.1f} MB)")
            saved_files.append(filename)
        else:
            print(f"❌ {filename} not found")
    
    # Create training summary
    if saved_files:
        summary = {
            "model_name": "AI Generated Deepfake Detector",
            "dataset": "ai_generated",
            "training_completed": True,
            "saved_files": saved_files,
            "drive_location": str(drive_folder),
            "model_info": {
                "architecture": "EfficientNet/ResNet with attention mechanism",
                "dataset_size": "5,000 images (2,000 real + 2,000 fake train, 500 real + 500 fake val)",
                "specialization": "AI-generated vs Real images",
                "training_device": "Tesla T4 GPU",
                "epochs": "Up to 50 with early stopping"
            },
            "performance": {
                "optimized_for": "Detecting AI-generated images vs real photos",
                "threshold": 0.5,
                "input_size": "224x224 RGB images"
            },
            "usage": {
                "download": "Download ai_generated_model_best.pth for best performance",
                "integration": "Load with PyTorch and use for inference",
                "next_step": "Can be used as base for deepfake faces training"
            }
        }
        
        summary_path = drive_folder / 'ai_generated_model_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n📋 AI Generated Model Summary:")
        print(f"  Dataset: AI Generated (5,000 images)")
        print(f"  Specialization: AI vs Real image detection")
        print(f"  Saved {len(saved_files)} files to Google Drive")
        print(f"  Location: {drive_folder}")
        
        return True
    else:
        print("❌ No files to save - training may have failed")
        return False

def create_download_instructions():
    """Create download instructions for AI Generated model"""
    instructions = """
# AI Generated Model - Download Instructions

## Model Information
- **Specialization**: AI-generated vs Real images
- **Dataset**: 5,000 balanced images (AI generated + Real photos)
- **Architecture**: EfficientNet/ResNet with attention mechanism
- **Training**: Tesla T4 GPU optimized

## Files Available
1. **ai_generated_model_best.pth** - Best performing model (recommended)
2. **ai_generated_model_final.pth** - Final epoch model (backup)
3. **ai_generated_training_results.png** - Training plots and metrics

## Download Steps
1. Go to Google Drive → Veritas_AI_Generated_Model folder
2. Download ai_generated_model_best.pth (main model)
3. Optional: Download other files for analysis

## Local Usage
```python
import torch
from your_model_class import EfficientNetDeepfakeDetector

# Load model
model = EfficientNetDeepfakeDetector()
checkpoint = torch.load('ai_generated_model_best.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Use for inference
prediction = model(image_tensor)
is_ai_generated = torch.sigmoid(prediction) > 0.5
```

## Performance
- **Optimized for**: Detecting AI-generated images (DALL-E, Midjourney, etc.)
- **Input**: 224x224 RGB images
- **Output**: Probability (0=real, 1=AI-generated)
- **Threshold**: 0.5 for classification

## Next Steps
- This model can be used as a base for deepfake faces training
- Provides good general AI detection capabilities
- Can be fine-tuned on specific AI generation tools
"""
    
    with open('/content/drive/MyDrive/Veritas_AI_Generated_Model/download_instructions.txt', 'w') as f:
        f.write(instructions)
    
    print("✅ Download instructions saved")

def main():
    """Main function"""
    print("=" * 60)
    print("💾 SAVE AI GENERATED MODEL TO GOOGLE DRIVE")
    print("=" * 60)
    
    if save_ai_generated_model():
        create_download_instructions()
        
        print("\n🎉 AI Generated model successfully saved to Google Drive!")
        print("📋 What you have now:")
        print("  ✅ Trained AI Generated detection model")
        print("  ✅ Model saved to Google Drive")
        print("  ✅ Ready for deepfake faces continued training")
        
        print("\n📋 Next steps:")
        print("  1. Run 02_dataset_setup_deepfake_faces.py")
        print("  2. Run 04_train_deepfake_faces_continued.py")
        print("  3. This will create a combined model trained on both datasets")
    else:
        print("\n❌ Failed to save AI Generated model")
        print("Please check if training completed successfully")

if __name__ == "__main__":
    main()
