#!/usr/bin/env python3
"""
Check what training files are available in the current directory
Helps troubleshoot missing model files after training
"""

import os
from pathlib import Path

def check_training_files():
    """Check what files are available after training"""
    print("🔍 CHECKING TRAINING FILES")
    print("=" * 50)
    
    # Get current directory contents
    current_dir = Path('.')
    all_files = list(current_dir.glob('*'))
    
    print(f"📁 Current directory: {current_dir.absolute()}")
    print(f"📊 Total files: {len(all_files)}")
    
    # Categorize files
    model_files = []
    image_files = []
    other_files = []
    
    for file in all_files:
        if file.is_file():
            if file.suffix == '.pth':
                model_files.append(file)
            elif file.suffix in ['.png', '.jpg', '.jpeg']:
                image_files.append(file)
            else:
                other_files.append(file)
    
    # Show model files
    print("\n🤖 MODEL FILES (.pth):")
    if model_files:
        for model in model_files:
            size_mb = model.stat().st_size / (1024 * 1024)
            print(f"  ✅ {model.name} ({size_mb:.1f} MB)")
    else:
        print("  ❌ No .pth model files found")
    
    # Show image files
    print("\n📊 IMAGE FILES (.png, .jpg):")
    if image_files:
        for img in image_files:
            size_kb = img.stat().st_size / 1024
            print(f"  ✅ {img.name} ({size_kb:.1f} KB)")
    else:
        print("  ❌ No image files found")
    
    # Show other relevant files
    print("\n📄 OTHER FILES:")
    relevant_extensions = ['.json', '.txt', '.log', '.py']
    relevant_files = [f for f in other_files if f.suffix in relevant_extensions]
    
    if relevant_files:
        for file in relevant_files[:10]:  # Show first 10
            size_kb = file.stat().st_size / 1024
            print(f"  📄 {file.name} ({size_kb:.1f} KB)")
        if len(relevant_files) > 10:
            print(f"  ... and {len(relevant_files) - 10} more files")
    else:
        print("  📄 No relevant files found")
    
    # Check for expected deepfake_faces files
    print("\n🎯 EXPECTED DEEPFAKE FACES FILES:")
    expected_files = [
        'deepfake_faces_detector_best.pth',
        'deepfake_faces_detector_final.pth', 
        'deepfake_faces_training_results.png'
    ]
    
    found_expected = []
    missing_expected = []
    
    for expected in expected_files:
        if Path(expected).exists():
            found_expected.append(expected)
            size_mb = Path(expected).stat().st_size / (1024 * 1024)
            print(f"  ✅ {expected} ({size_mb:.1f} MB)")
        else:
            missing_expected.append(expected)
            print(f"  ❌ {expected} - NOT FOUND")
    
    # Check for any similar files
    print("\n🔍 SIMILAR FILES (might be renamed):")
    all_filenames = [f.name.lower() for f in all_files if f.is_file()]
    
    keywords = ['deepfake', 'detector', 'best', 'final', 'training', 'results']
    similar_files = []
    
    for file in all_files:
        if file.is_file():
            filename_lower = file.name.lower()
            if any(keyword in filename_lower for keyword in keywords):
                similar_files.append(file)
    
    if similar_files:
        for file in similar_files:
            size_mb = file.stat().st_size / (1024 * 1024)
            print(f"  🔍 {file.name} ({size_mb:.1f} MB)")
    else:
        print("  ❌ No similar files found")
    
    # Provide recommendations
    print("\n💡 RECOMMENDATIONS:")
    
    if not model_files:
        print("  ❌ No model files found - training may have failed")
        print("  📋 Check training script output for errors")
        print("  🔄 Try re-running the training script")
    elif found_expected:
        print(f"  ✅ Found {len(found_expected)} expected files")
        print("  📋 You can proceed with saving to Google Drive")
    elif model_files and not found_expected:
        print("  ⚠️ Model files exist but with different names")
        print("  📋 Check if training used different file names")
        print("  🔄 You may need to rename files or update save script")
    
    return {
        'model_files': model_files,
        'expected_found': found_expected,
        'expected_missing': missing_expected,
        'similar_files': similar_files
    }

def suggest_fixes(results):
    """Suggest fixes based on what was found"""
    print("\n🔧 SUGGESTED FIXES:")
    
    if results['model_files'] and not results['expected_found']:
        print("1. RENAME FILES:")
        print("   If you have model files with different names, rename them:")
        for model in results['model_files']:
            if 'best' in model.name.lower():
                print(f"   mv '{model.name}' 'deepfake_faces_detector_best.pth'")
            elif 'final' in model.name.lower():
                print(f"   mv '{model.name}' 'deepfake_faces_detector_final.pth'")
    
    if not results['model_files']:
        print("1. RE-RUN TRAINING:")
        print("   !python 03_train_deepfake_faces.py")
        print("   Make sure training completes all 50 epochs")
    
    print("\n2. CHECK TRAINING OUTPUT:")
    print("   Look for error messages in training script output")
    print("   Ensure GPU memory didn't run out")
    
    print("\n3. MANUAL SAVE:")
    print("   If files exist with different names, update the save script")

def main():
    """Main function"""
    results = check_training_files()
    suggest_fixes(results)
    
    print("\n" + "=" * 50)
    print("🎯 Run this script in Colab to diagnose the issue!")

if __name__ == "__main__":
    main()
