import cv2
import numpy as np
from ultralytics import YOLO
import time
import logging

# Try to import PaddleOCR
try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False
    print("PaddleOCR not available. Install with: pip install paddlepaddle paddleocr")

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleLicensePlateProcessor:
    def __init__(self, model_path="best.pt"):
        """Initialize simple license plate processor"""
        # Load YOLO model
        self.model = YOLO(model_path)
        
        # Initialize OCR
        if PADDLEOCR_AVAILABLE:
            self.ocr = PaddleOCR(use_textline_orientation=True, lang='en', show_log=False)
            logger.info("PaddleOCR initialized successfully")
        else:
            self.ocr = None
            logger.warning("OCR not available")
        
        # Processing windows
        self.window_names = {
            'main': 'License Plate Detection',
            'cropped': 'Cropped License Plate',
            'grayscale': 'Grayscale',
            'binary': 'Binary',
            'inverse': 'Inverse Binary'
        }
        
        # Create windows
        for window in self.window_names.values():
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 400, 300)
    
    def preprocess_plate(self, plate_img):
        """
        Complete preprocessing pipeline:
        1. Crop (already done)
        2. Grayscale
        3. Binary
        4. Inverse
        """
        if plate_img is None or plate_img.size == 0:
            return None, None, None, None
        
        # Resize for better processing
        h, w = plate_img.shape[:2]
        if h < 100:
            scale = 100 / h
            new_w = int(w * scale)
            plate_img = cv2.resize(plate_img, (new_w, 100), interpolation=cv2.INTER_CUBIC)
        
        # Step 1: Convert to grayscale
        if len(plate_img.shape) == 3:
            grayscale = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        else:
            grayscale = plate_img.copy()
        
        # Step 2: Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(grayscale, (5, 5), 0)
        
        # Step 3: Create binary image using adaptive thresholding
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Step 4: Create inverse binary
        inverse = cv2.bitwise_not(binary)
        
        # Clean up with morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary_clean = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        inverse_clean = cv2.morphologyEx(inverse, cv2.MORPH_CLOSE, kernel)
        
        return grayscale, binary_clean, inverse_clean, blurred
    
    def extract_text_from_processed_images(self, grayscale, binary, inverse):
        """Extract text from all processed versions and return best result"""
        if not self.ocr:
            return "OCR_NOT_AVAILABLE", 0.0
        
        results = []
        images_to_test = [
            ("grayscale", grayscale),
            ("binary", binary), 
            ("inverse", inverse)
        ]
        
        for method_name, img in images_to_test:
            try:
                result = self.ocr.ocr(img, cls=True)
                if result and result[0]:
                    for line in result[0]:
                        confidence = line[1][1]
                        text = line[1][0]
                        results.append((text, confidence, method_name))
                        logger.info(f"{method_name}: '{text}' confidence: {confidence:.2f}")
            except Exception as e:
                logger.debug(f"OCR failed on {method_name}: {e}")
        
        if results:
            # Get best result by confidence
            best_text, best_confidence, best_method = max(results, key=lambda x: x[1])
            
            # Clean the text
            cleaned_text = best_text.upper().replace(' ', '').replace('-', '')
            cleaned_text = ''.join(c for c in cleaned_text if c.isalnum())
            
            if len(cleaned_text) >= 3:
                return f"{cleaned_text} ({best_method})", best_confidence
        
        return "NO_TEXT_DETECTED", 0.0
    
    def detect_and_process(self, frame):
        """Main detection and processing function"""
        # Detect license plates
        results = self.model(frame, conf=0.5)
        
        processed_data = []
        
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            scores = results[0].boxes.conf.cpu().numpy()
            
            for i, (box, score) in enumerate(zip(boxes, scores)):
                x1, y1, x2, y2 = map(int, box)
                
                # Crop the license plate
                cropped_plate = frame[y1:y2, x1:x2]
                
                if cropped_plate.size > 0:
                    # Preprocess the cropped plate
                    grayscale, binary, inverse, blurred = self.preprocess_plate(cropped_plate)
                    
                    if grayscale is not None:
                        # Extract text
                        plate_text, confidence = self.extract_text_from_processed_images(
                            grayscale, binary, inverse
                        )
                        
                        processed_data.append({
                            'bbox': (x1, y1, x2, y2),
                            'score': score,
                            'cropped': cropped_plate,
                            'grayscale': grayscale,
                            'binary': binary,
                            'inverse': inverse,
                            'text': plate_text,
                            'confidence': confidence
                        })
        
        return processed_data
    
    def draw_results(self, frame, processed_data):
        """Draw detection results on frame"""
        annotated_frame = frame.copy()
        
        for i, data in enumerate(processed_data):
            x1, y1, x2, y2 = data['bbox']
            
            # Draw bounding box
            color = (0, 255, 0) if data['confidence'] > 0.8 else (0, 255, 255)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw text
            label = f"{data['text']} ({data['confidence']:.2f})"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        return annotated_frame
    
    def display_processing_steps(self, processed_data):
        """Display all processing steps in separate windows"""
        if not processed_data:
            return
        
        # Show the first detected plate's processing steps
        data = processed_data[0]
        
        # Display cropped original
        cv2.imshow(self.window_names['cropped'], data['cropped'])
        
        # Display grayscale
        cv2.imshow(self.window_names['grayscale'], data['grayscale'])
        
        # Display binary
        cv2.imshow(self.window_names['binary'], data['binary'])
        
        # Display inverse binary
        cv2.imshow(self.window_names['inverse'], data['inverse'])
        
        # Print results to console
        print(f"Detected Text: {data['text']}")
        print(f"Confidence: {data['confidence']:.2f}")
        print("-" * 50)
    
    def run_detection(self, source=0):
        """Run the detection system"""
        # Setup camera
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise Exception(f"Failed to open camera source: {source}")
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        logger.info("Starting license plate detection and processing...")
        logger.info("Press 'q' to quit, 'space' to pause/resume")
        
        paused = False
        
        try:
            while True:
                if not paused:
                    ret, frame = cap.read()
                    if not ret:
                        logger.error("Failed to read frame")
                        break
                    
                    # Process frame
                    processed_data = self.detect_and_process(frame)
                    
                    # Draw results
                    annotated_frame = self.draw_results(frame, processed_data)
                    
                    # Display processing steps
                    if processed_data:
                        self.display_processing_steps(processed_data)
                    
                    # Show main frame
                    cv2.imshow(self.window_names['main'], annotated_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):  # Space bar to pause/resume
                    paused = not paused
                    logger.info(f"{'Paused' if paused else 'Resumed'}")
                elif key == ord('s'):  # Save current processed images
                    if processed_data:
                        self.save_processed_images(processed_data[0])
        
        except Exception as e:
            logger.error(f"Error during detection: {e}")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
    
    def save_processed_images(self, data):
        """Save all processed images"""
        timestamp = int(time.time() * 1000)
        
        cv2.imwrite(f"cropped_{timestamp}.jpg", data['cropped'])
        cv2.imwrite(f"grayscale_{timestamp}.jpg", data['grayscale'])
        cv2.imwrite(f"binary_{timestamp}.jpg", data['binary'])
        cv2.imwrite(f"inverse_{timestamp}.jpg", data['inverse'])
        
        logger.info(f"Saved processed images with timestamp {timestamp}")


def main():
    """Main function"""
    processor = SimpleLicensePlateProcessor("best.pt")
    
    # IP Camera URL (same as in your license_plate_detector.py)
    IP_CAMERA_URL = "http://admin:Ron%40ldo7@192.168.1.10:4747/video"
    
    # Use IP camera if available, fallback to webcam
    processor.run_detection(source=IP_CAMERA_URL)


if __name__ == "__main__":
    main()
