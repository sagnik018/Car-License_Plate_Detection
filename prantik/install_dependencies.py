#!/usr/bin/env python3
"""
Installation script for license plate detection dependencies.
Handles dependency order issues by installing packages in stages.
"""

import subprocess
import sys
import os

def run_pip_command(packages, description):
    """Run pip install command with error handling"""
    print(f"\n{'='*50}")
    print(f"Installing {description}...")
    print(f"{'='*50}")
    
    cmd = [sys.executable, "-m", "pip", "install"] + packages
    print(f"Running: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("✅ Success!")
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing {description}")
        print(f"Exit code: {e.returncode}")
        if e.stdout:
            print(f"STDOUT:\n{e.stdout}")
        if e.stderr:
            print(f"STDERR:\n{e.stderr}")
        return False

def main():
    print("License Plate Detection System - Dependency Installer")
    print("=" * 60)
    
    # Stage 1: Core numerical libraries
    stage1_packages = [
        "numpy>=1.21.0",
        "scipy>=1.7.0", 
        "Pillow>=9.0.0"
    ]
    
    if not run_pip_command(stage1_packages, "Core numerical libraries"):
        print("Failed to install core libraries. Exiting.")
        return False
    
    # Stage 2: Computer vision
    stage2_packages = [
        "opencv-python>=4.5.0"
    ]
    
    if not run_pip_command(stage2_packages, "Computer vision libraries"):
        print("Failed to install OpenCV. Exiting.")
        return False
    
    # Stage 3: Deep learning framework
    stage3_packages = [
        "ultralytics>=8.0.0"
    ]
    
    if not run_pip_command(stage3_packages, "YOLO framework"):
        print("Failed to install Ultralytics. Exiting.")
        return False
    
    # Stage 4: Tracking dependencies (now that numpy is available)
    stage4_packages = [
        "filterpy>=1.4.0",
        "scikit-image>=0.19.0"
    ]
    
    if not run_pip_command(stage4_packages, "Tracking dependencies"):
        print("Failed to install tracking libraries. Exiting.")
        return False
    
    # Stage 5: Try LAP package (may need compilation)
    print(f"\n{'='*50}")
    print("Installing LAP package (may take time to compile)...")
    print(f"{'='*50}")
    
    lap_result = run_pip_command(["lap"], "LAP assignment package")
    if not lap_result:
        print("⚠️  LAP installation failed. Installing alternative...")
        # Use scipy's linear_sum_assignment as fallback
        print("Using scipy.optimize.linear_sum_assignment as fallback")
    
    # Stage 6: PaddlePaddle and OCR (optional, can be heavy)
    print(f"\n{'='*50}")
    print("Installing PaddlePaddle and OCR (this may take several minutes)...")
    print(f"{'='*50}")
    
    paddle_packages = [
        "paddlepaddle",
        "paddleocr"
    ]
    
    paddle_result = run_pip_command(paddle_packages, "PaddlePaddle OCR")
    if not paddle_result:
        print("⚠️  PaddlePaddle installation failed.")
        print("You can try installing manually with:")
        print("pip install paddlepaddle paddleocr")
        print("Or use alternative OCR like EasyOCR:")
        print("pip install easyocr")
    
    print(f"\n{'='*60}")
    print("Installation Summary")
    print(f"{'='*60}")
    print("✅ Core libraries: numpy, scipy, Pillow")
    print("✅ Computer vision: opencv-python")
    print("✅ Deep learning: ultralytics (YOLOv8)")
    print("✅ Tracking: filterpy, scikit-image")
    print(f"{'✅' if lap_result else '⚠️ '} LAP assignment: {'Installed' if lap_result else 'Failed (using scipy fallback)'}")
    print(f"{'✅' if paddle_result else '⚠️ '} PaddleOCR: {'Installed' if paddle_result else 'Failed (manual install needed)'}")
    
    print(f"\n{'='*60}")
    print("Next Steps:")
    print("1. Run: python license_plate_detector.py")
    print("2. Make sure your best.pt model is in the current directory")
    print("3. Press 'q' to quit, 's' to save detections")
    print(f"{'='*60}")
    
    return True

if __name__ == "__main__":
    main()
