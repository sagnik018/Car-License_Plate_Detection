# License Plate Detection System

A comprehensive license plate detection and OCR system with multiple processing approaches for optimal text extraction from moving vehicles.

## 🚀 System Overview

This project contains **three different license plate detection systems**, each optimized for different use cases:

### 1. **Simple Plate Processor** (`simple_plate_processor.py`) - **RECOMMENDED**
- **Purpose**: Clean, focused license plate detection with visual preprocessing steps
- **Best for**: Understanding the OCR process and getting reliable results
- **Features**: Real-time preprocessing visualization, multi-method OCR testing

### 2. **Advanced Detector** (`license_plate_detector.py`)
- **Purpose**: Production-ready system with vehicle tracking and approach detection
- **Best for**: Continuous monitoring and data collection
- **Features**: Vehicle trajectory analysis, optimal capture timing, duplicate prevention

## 🎯 Quick Start - Simple Plate Processor

**This is the easiest system to understand and use:**

```bash
python simple_plate_processor.py
```

### What You'll See:
- **Main Window**: Live video with detection boxes and OCR results
- **Cropped Window**: Original license plate region
- **Grayscale Window**: Converted to grayscale
- **Binary Window**: Black/white thresholded image
- **Inverse Window**: Inverted binary image
- **Console Output**: `Detected Text: MH200V2366 (grayscale) Confidence: 0.94`

### How It Works:
1. **YOLOv8 Detection** → Finds license plates in video
2. **Crop** → Extracts plate region
3. **Preprocess** → Creates grayscale, binary, and inverse versions
4. **Multi-OCR** → Tests all versions with PaddleOCR
5. **Best Result** → Selects highest confidence reading
6. **Display** → Shows all processing steps simultaneously

### Controls:
- **'q'**: Quit
- **'space'**: Pause/Resume
- **'s'**: Save all processed images

## 📋 Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Key Requirements
```
ultralytics==8.0.196      # YOLOv8
paddlepaddle==2.5.2       # OCR engine
paddleocr==2.7.0.3        # OCR interface
opencv-python==4.6.0.66   # Computer vision
numpy==1.26.4             # Array processing
```

### 3. Model File
Ensure `best.pt` (your trained YOLOv8 model) is in the project directory.

## 🔧 Configuration

### IP Camera Setup
All systems use the same IP camera configuration:

```python
IP_CAMERA_URL = "http://admin:Ron%40ldo7@192.168.1.10:4747/video"
```

**Note**: `%40` is the URL-encoded version of `@` in the password.

### Camera Sources
- **IP Camera**: `"http://user:pass@ip:port/video"`
- **Webcam**: `0` (default camera)
- **Video File**: `"path/to/video.mp4"`

## 📊 System Comparison

| Feature | Simple Processor | Advanced Detector | Enterprise System |
|---------|------------------|-------------------|-------------------|
| **Ease of Use** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ |
| **Visual Debugging** | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐ |
| **Vehicle Tracking** | ❌ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Performance** | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Data Storage** | ❌ | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Analytics** | ❌ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

## 🔍 Understanding the OCR Process

### Preprocessing Pipeline (Simple Processor)
```
Original Image → Grayscale → Binary → Inverse Binary
     ↓              ↓          ↓         ↓
   OCR Test     OCR Test   OCR Test  OCR Test
     ↓              ↓          ↓         ↓
        Select Best Result (Highest Confidence)
```

### Why Multiple Preprocessing Methods?
- **Grayscale**: Good for clear, well-lit plates
- **Binary**: Excellent for high contrast scenarios
- **Inverse**: Works when text is darker than background
- **Multi-test**: Ensures best possible OCR accuracy

### Example Output
```
Detected Text: MH200V2366 (grayscale)
Confidence: 0.94
--------------------------------------------------
```

## 🚗 Advanced Features (license_plate_detector.py)

### Vehicle Approach Detection
- **Trajectory Analysis**: Tracks vehicle movement patterns
- **Size Monitoring**: Detects approaching vehicles (getting larger)
- **Speed Estimation**: Calculates vehicle speed for optimal timing
- **Zone-based Capture**: Only attempts OCR in optimal zones

### Smart OCR Timing
```python
capture_conditions = {
    'approaching': vehicle_getting_larger,
    'in_zone': in_optimal_capture_area,
    'adequate_size': plate_large_enough,
    'reasonable_speed': not_moving_too_fast,
    'size_stable': not_changing_rapidly
}
```

### Visual Indicators
- **Green Border**: Successful plate capture
- **Yellow Border**: OCR processing in progress
- **Blue Border**: Vehicle tracking
- **Status Labels**: "APPROACHING", "IN_ZONE", "CAPTURED"

## 📈 Performance Optimization

### For Better OCR Results:
1. **Good Lighting**: Ensure adequate illumination
2. **Camera Position**: Mount at optimal angle (slight downward tilt)
3. **Resolution**: Use at least 1280x720 for clear plates
4. **Distance**: Position camera 3-8 meters from vehicles
5. **Preprocessing**: Let the system try multiple methods automatically

### Troubleshooting OCR Issues:
- **Low Confidence**: Check lighting and camera focus
- **No Text Detected**: Verify plate is clearly visible in crop window
- **Wrong Text**: May need to retrain YOLOv8 model for better detection
- **Slow Performance**: Reduce frame resolution or confidence threshold

## 📁 File Structure
```
prantik/
├── simple_plate_processor.py    # Simple visual processor (RECOMMENDED)
├── license_plate_detector.py    # Advanced tracking system
├── main.py                      # Enterprise system
├── bot_sort.py                  # Advanced tracker
├── simple_tracker.py            # Fallback tracker
├── best.pt                      # YOLOv8 model
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## 🎯 Success Example

### Common Issues

1. **Camera not opening**: Check camera permissions and URL format
2. **Low detection accuracy**: Adjust `CONF_THRESHOLD` or retrain model
3. **Poor OCR results**: Ensure good lighting and plate visibility
4. **Performance issues**: Reduce input resolution or frame rate

### Performance Tips

- Use GPU acceleration if available (CUDA)
- Adjust camera resolution based on processing power
- Monitor FPS counter for performance optimization

## Technical Details

- **Detection Model**: YOLOv8 (your custom `best.pt`)
- **OCR Engine**: PaddleOCR with English language support
- **Tracking Algorithm**: BoT-SORT with Kalman filtering
- **Video Processing**: OpenCV for camera handling and display

## License

This project is for educational and research purposes.
