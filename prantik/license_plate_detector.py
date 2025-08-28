import cv2
import numpy as np
from ultralytics import YOLO
import time
from collections import defaultdict
import logging

# Try to import PaddleOCR, fallback to alternative if not available
try:
    from paddleocr import PaddleOCR
    import paddle  # Check if paddle is available
    PADDLEOCR_AVAILABLE = True
except ImportError as e:
    print(f"PaddleOCR not fully available: {e}")
    print("Running without OCR. Install with: pip install paddlepaddle paddleocr")
    PADDLEOCR_AVAILABLE = False

# Try to import BoTSORT, fallback to simple tracker
try:
    from bot_sort import BoTSORT
except ImportError:
    print("Using simplified tracker (BoTSORT dependencies not available)")
    from simple_tracker import BoTSORT

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LicensePlateDetector:
    def __init__(self, model_path="best.pt", ip_camera_url=None, conf_threshold=0.5):
        """
        Initialize the License Plate Detection System with vehicle approach detection
        """
        # Initialize YOLO model
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        
        # Initialize PaddleOCR if available
        if PADDLEOCR_AVAILABLE:
            self.ocr = PaddleOCR(use_textline_orientation=True, lang='en')
        else:
            self.ocr = None
            logger.warning("PaddleOCR not available. OCR functionality disabled.")
        
        # Initialize BoT-SORT tracker
        self.tracker = BoTSORT(max_disappeared=30, iou_threshold=0.3)
        
        # Store detected license plates
        self.detected_plates = defaultdict(list)  
        self.plate_history = {}  
        
        # Vehicle approach detection
        self.vehicle_trajectories = {}  # track_id: [(x, y, timestamp), ...]
        self.approach_zones = {}  # Define zones for optimal capture
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
        self.min_vehicle_size = 5000  # Minimum area for vehicle detection
        self.optimal_capture_zone = None  # Will be set based on frame size
        
        # Camera setup
        self.ip_camera_url = ip_camera_url
        self.cap = None
        
        # Colors for visualization
        self.colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), 
                      (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 165, 0)]
    
    def setup_camera(self, source=0):
        """Setup camera source (webcam or IP camera)"""
        if self.ip_camera_url:
            self.cap = cv2.VideoCapture(self.ip_camera_url)
        else:
            self.cap = cv2.VideoCapture(source)
        
        if not self.cap.isOpened():
            raise Exception(f"Failed to open camera source: {source}")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Set up detection zones based on frame size
        frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.setup_detection_zones(frame_width, frame_height)
        
        logger.info("Camera setup completed")
    
    def setup_detection_zones(self, width, height):
        """Setup detection zones for optimal license plate capture"""
        # Optimal capture zone (center area where plates are most readable)
        self.optimal_capture_zone = {
            'x1': int(width * 0.2),
            'y1': int(height * 0.3),
            'x2': int(width * 0.8),
            'y2': int(height * 0.7)
        }
        
        # Approach detection zone (larger area to detect incoming vehicles)
        self.approach_zone = {
            'x1': int(width * 0.1),
            'y1': int(height * 0.1),
            'x2': int(width * 0.9),
            'y2': int(height * 0.9)
        }
        
        logger.info(f"Detection zones setup: Optimal={self.optimal_capture_zone}, Approach={self.approach_zone}")
    
    def preprocess_plate_image(self, plate_img):
        """Advanced preprocessing for better OCR results"""
        # Resize image for better OCR (minimum 200px height)
        h, w = plate_img.shape[:2]
        if h < 200:
            scale = 200 / h
            new_w = int(w * scale)
            plate_img = cv2.resize(plate_img, (new_w, 200), interpolation=cv2.INTER_CUBIC)
        
        # Convert to grayscale
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE for better contrast
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(enhanced)
        
        # Sharpen the image
        kernel_sharpen = np.array([[-1,-1,-1],
                                  [-1, 9,-1],
                                  [-1,-1,-1]])
        sharpened = cv2.filter2D(denoised, -1, kernel_sharpen)
        
        # Apply bilateral filter to reduce noise while preserving edges
        bilateral = cv2.bilateralFilter(sharpened, 9, 75, 75)
        
        return bilateral
    
    def preprocess_plate_image_alt(self, plate_img):
        """Alternative preprocessing approach"""
        # Resize for better OCR
        h, w = plate_img.shape[:2]
        if h < 200:
            scale = 200 / h
            new_w = int(w * scale)
            plate_img = cv2.resize(plate_img, (new_w, 200), interpolation=cv2.INTER_CUBIC)
        
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        
        # Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 15, 10
        )
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        return cleaned
    
    def validate_image_quality(self, img):
        """Check if image quality is sufficient for OCR"""
        if img is None or img.size == 0:
            return False
        
        h, w = img.shape[:2]
        # Minimum size requirements
        if h < 20 or w < 60:
            return False
        
        # Check if image is too blurry using Laplacian variance
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # More lenient blur detection for debugging
        blur_threshold = 30  # Lowered from 50
        is_sharp = laplacian_var > blur_threshold
        logger.debug(f"Image blur check: variance={laplacian_var:.2f}, threshold={blur_threshold}, sharp={is_sharp}")
        return is_sharp
    
    def is_vehicle_approaching(self, track_id, current_center, current_size):
        """Determine if vehicle is approaching the camera"""
        current_time = time.time()
        
        if track_id not in self.vehicle_trajectories:
            self.vehicle_trajectories[track_id] = []
        
        # Add current position to trajectory
        self.vehicle_trajectories[track_id].append((current_center[0], current_center[1], current_size, current_time))
        
        # Keep only recent trajectory points (last 2 seconds)
        self.vehicle_trajectories[track_id] = [
            point for point in self.vehicle_trajectories[track_id] 
            if current_time - point[3] <= 2.0
        ]
        
        trajectory = self.vehicle_trajectories[track_id]
        if len(trajectory) < 3:
            return False, 0
        
        # Analyze size change (approaching vehicles get larger)
        size_changes = []
        for i in range(1, len(trajectory)):
            size_change = trajectory[i][2] - trajectory[i-1][2]
            time_diff = trajectory[i][3] - trajectory[i-1][3]
            if time_diff > 0:
                size_changes.append(size_change / time_diff)
        
        if size_changes:
            avg_size_change = sum(size_changes) / len(size_changes)
            # Positive size change indicates approaching vehicle
            is_approaching = avg_size_change > 50  # Adjust threshold as needed
            return is_approaching, avg_size_change
        
        return False, 0
    
    def is_in_optimal_zone(self, bbox):
        """Check if vehicle is in optimal capture zone"""
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        return (self.optimal_capture_zone['x1'] <= center_x <= self.optimal_capture_zone['x2'] and
                self.optimal_capture_zone['y1'] <= center_y <= self.optimal_capture_zone['y2'])
    
    def estimate_vehicle_speed(self, track_id):
        """Estimate vehicle speed based on trajectory"""
        if track_id not in self.vehicle_trajectories or len(self.vehicle_trajectories[track_id]) < 2:
            return 0
        
        trajectory = self.vehicle_trajectories[track_id]
        if len(trajectory) < 2:
            return 0
        
        # Calculate speed based on last two points
        p1 = trajectory[-2]
        p2 = trajectory[-1]
        
        distance = np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
        time_diff = p2[3] - p1[3]
        
        if time_diff > 0:
            speed = distance / time_diff  # pixels per second
            return speed
        return 0
    
    def should_capture_plate(self, track_id, bbox, current_size):
        """Determine optimal timing for license plate capture"""
        center_x = (bbox[0] + bbox[2]) // 2
        center_y = (bbox[1] + bbox[3]) // 2
        
        # Check if vehicle is approaching
        is_approaching, size_change_rate = self.is_vehicle_approaching(track_id, (center_x, center_y), current_size)
        
        # Check if in optimal zone
        in_optimal_zone = self.is_in_optimal_zone(bbox)
        
        # Estimate speed
        speed = self.estimate_vehicle_speed(track_id)
        
        # Relaxed capture conditions for better OCR testing
        capture_conditions = {
            'approaching': is_approaching or len(self.vehicle_trajectories.get(track_id, [])) < 5,  # Allow early attempts
            'in_zone': in_optimal_zone or current_size > 3000,  # More flexible zone requirement
            'adequate_size': current_size > 1000,  # Lower size threshold
            'reasonable_speed': speed < 300,  # More lenient speed
            'size_stable': abs(size_change_rate) < 1000  # More lenient stability
        }
        
        # For debugging: try OCR more frequently
        should_capture = any([capture_conditions['in_zone'], capture_conditions['adequate_size']])
        
        if should_capture:
            logger.info(f"Attempting OCR for track {track_id}: speed={speed:.1f}, size={current_size}, conditions={capture_conditions}")
        
        return should_capture, capture_conditions
    
    def extract_text_from_plate(self, plate_img):
        """Extract text from license plate using multiple preprocessing approaches"""
        if not self.ocr:
            return f"PLATE_{int(time.time() * 1000) % 10000}"  # Generate placeholder ID
        
        # Validate image quality first
        if not self.validate_image_quality(plate_img):
            logger.debug("Image quality too low for OCR")
            return None
            
        try:
            best_result = None
            best_confidence = 0
            
            # Try multiple preprocessing approaches
            preprocessing_methods = [
                (self.preprocess_plate_image, "enhanced"),
                (self.preprocess_plate_image_alt, "threshold"),
                (lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), "simple_gray")
            ]
            
            for preprocess_func, method_name in preprocessing_methods:
                try:
                    processed_img = preprocess_func(plate_img)
                    result = self.ocr.ocr(processed_img, cls=True)
                    
                    if result and result[0]:
                        for line in result[0]:
                            confidence = line[1][1]
                            text = line[1][0]
                            
                            logger.debug(f"Method '{method_name}': '{text}' confidence: {confidence:.2f}")
                            
                            if confidence > best_confidence and confidence > 0.85:  # Slightly lower threshold for multiple attempts
                                best_confidence = confidence
                                best_result = text
                                
                except Exception as e:
                    logger.info(f"Preprocessing method '{method_name}' failed: {e}")
                    continue
            
            # Accept results with lower confidence for debugging
            if best_result and best_confidence > 0.7:  # Lowered from 0.9 to 0.7
                logger.info(f"OCR result: '{best_result}' with confidence: {best_confidence:.2f}")
                
                # Clean and validate the text
                plate_text = best_result.upper().replace(' ', '').replace('-', '')
                filtered_text = ''.join(c for c in plate_text if c.isalnum())
                
                # More lenient validation
                if len(filtered_text) >= 3 and len(filtered_text) <= 12:  # More flexible length
                    return filtered_text
                else:
                    logger.info(f"Text length outside range: '{filtered_text}' ({len(filtered_text)} characters)")
            else:
                logger.info(f"OCR confidence {best_confidence:.2f} below 0.7 threshold")
                
        except Exception as e:
            logger.error(f"OCR error: {e}")
        return None
    
    def is_duplicate_plate(self, track_id, plate_text):
        """Check if plate already exists for this track ID"""
        if track_id in self.plate_history:
            return self.plate_history[track_id] == plate_text
        return False
    
    def update_plate_history(self, track_id, plate_text):
        """Update plate history"""
        self.plate_history[track_id] = plate_text
        self.detected_plates[track_id].append({
            'text': plate_text,
            'timestamp': time.time()
        })
        logger.info(f"New plate detected - Track ID: {track_id}, Plate: {plate_text}")
    
    def detect_and_track(self, frame):
        """Detect license plates and track vehicles with approach detection"""
        # Draw detection zones
        self.draw_detection_zones(frame)
        
        results = self.model(frame, conf=self.conf_threshold)
        detections = []
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            scores = results[0].boxes.conf.cpu().numpy()
            for box, score in zip(boxes, scores):
                detections.append([box[0], box[1], box[2], box[3], score])
        
        tracked_objects = self.tracker.update(np.array(detections))
        
        for obj in tracked_objects:
            x1, y1, x2, y2, track_id = obj.astype(int)
            bbox = (x1, y1, x2, y2)
            current_size = (x2 - x1) * (y2 - y1)
            
            # Check if this is optimal time to capture plate
            should_capture, conditions = self.should_capture_plate(track_id, bbox, current_size)
            
            plate_img = frame[y1:y2, x1:x2]
            color = self.colors[track_id % len(self.colors)]
            
            if plate_img.size > 0:
                if should_capture:
                    # Attempt OCR when conditions are met
                    logger.info(f"Attempting OCR for track {track_id}, plate image size: {plate_img.shape}")
                    plate_text = self.extract_text_from_plate(plate_img)
                    
                    if plate_text and len(plate_text) >= 3:  # Lowered from 4 to 3
                        if not self.is_duplicate_plate(track_id, plate_text):
                            self.update_plate_history(track_id, plate_text)
                        
                        # Highlight successful capture with thicker border
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
                        label = f"ID:{track_id} | {plate_text} | CAPTURED"
                        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                        cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                                      (x1 + label_size[0], y1), (0, 255, 0), -1)
                        cv2.putText(frame, label, (x1, y1 - 5), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    else:
                        # Show OCR attempt status
                        approach_status = "PROCESSING" if conditions['approaching'] else "TRACKING"
                        zone_status = "IN_ZONE" if conditions['in_zone'] else "OUT_ZONE"
                        
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)  # Yellow for processing
                        label = f"ID:{track_id} | {approach_status} | OCR_ATTEMPT"
                        cv2.putText(frame, label, (x1, y1 - 5), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                else:
                    # Show tracking with approach status
                    approach_status = "APPROACHING" if conditions['approaching'] else "TRACKING"
                    zone_status = "IN_ZONE" if conditions['in_zone'] else "OUT_ZONE"
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"ID:{track_id} | {approach_status} | {zone_status}"
                    cv2.putText(frame, label, (x1, y1 - 5), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            else:
                # Show basic tracking
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
                speed = self.estimate_vehicle_speed(track_id)
                cv2.putText(frame, f"ID:{track_id} | Speed:{speed:.1f}", (x1, y1 - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return frame
    
    def draw_detection_zones(self, frame):
        """Draw detection zones on frame for visualization"""
        # Draw optimal capture zone (green)
        cv2.rectangle(frame, 
                     (self.optimal_capture_zone['x1'], self.optimal_capture_zone['y1']),
                     (self.optimal_capture_zone['x2'], self.optimal_capture_zone['y2']),
                     (0, 255, 0), 2)
        cv2.putText(frame, "OPTIMAL ZONE", 
                   (self.optimal_capture_zone['x1'], self.optimal_capture_zone['y1'] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Draw approach detection zone (blue)
        cv2.rectangle(frame, 
                     (self.approach_zone['x1'], self.approach_zone['y1']),
                     (self.approach_zone['x2'], self.approach_zone['y2']),
                     (255, 0, 0), 1)
        cv2.putText(frame, "APPROACH ZONE", 
                   (self.approach_zone['x1'], self.approach_zone['y1'] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    def run_detection(self, source=0, save_video=False, output_path="output.mp4"):
        """Run the detection system"""
        try:
            self.setup_camera(source)
            
            if save_video:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                fps = int(self.cap.get(cv2.CAP_PROP_FPS))
                width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            logger.info("Starting license plate detection...")
            logger.info("Press 'q' to quit, 's' to save current detections")
            
            frame_count = 0
            start_time = time.time()
            fps = 0
            
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    logger.error("Failed to read frame from camera")
                    break
                
                annotated_frame = self.detect_and_track(frame)
                
                frame_count += 1
                if frame_count % 30 == 0:
                    fps = 30 / (time.time() - start_time)
                    start_time = time.time()
                
                # Display system status
                cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"Tracked Vehicles: {len(self.vehicle_trajectories)}", (10, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(annotated_frame, f"Plates Captured: {len(self.plate_history)}", (10, 90), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow('License Plate Detection', annotated_frame)
                
                if save_video:
                    out.write(annotated_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self.save_detections()
        
        except Exception as e:
            logger.error(f"Error during detection: {e}")
        
        finally:
            if self.cap:
                self.cap.release()
            if save_video and 'out' in locals():
                out.release()
            cv2.destroyAllWindows()
            self.print_statistics()
    
    def save_detections(self):
        """Save detected license plates to a file"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"detected_plates_{timestamp}.txt"
        with open(filename, 'w') as f:
            f.write("License Plate Detection Results\n")
            f.write("=" * 40 + "\n\n")
            for track_id, plates in self.detected_plates.items():
                f.write(f"Track ID: {track_id}\n")
                for plate_info in plates:
                    timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S", 
                                                time.localtime(plate_info['timestamp']))
                    f.write(f"  Plate: {plate_info['text']} | Time: {timestamp_str}\n")
                f.write("\n")
        logger.info(f"Detections saved to {filename}")
    
    def print_statistics(self):
        """Print detection statistics"""
        total_tracks = len(self.detected_plates)
        total_detections = sum(len(plates) for plates in self.detected_plates.values())
        logger.info(f"\n{'='*50}")
        logger.info("DETECTION STATISTICS")
        logger.info(f"{'='*50}")
        logger.info(f"Total tracked vehicles: {total_tracks}")
        logger.info(f"Total plate detections: {total_detections}")
        logger.info(f"Unique plates detected: {len(set(self.plate_history.values()))}")
        if self.detected_plates:
            logger.info("\nDetected License Plates:")
            for track_id, latest_plate in self.plate_history.items():
                logger.info(f"  Track {track_id}: {latest_plate}")


def main():
    """Main function"""
    MODEL_PATH = "best.pt"
    
    # IMPORTANT: encode '@' in password → '%40'
    IP_CAMERA_URL = "http://admin:Ron%40ldo7@192.168.1.10:4747/video"
    CONF_THRESHOLD = 0.5
    
    detector = LicensePlateDetector(
        model_path=MODEL_PATH,
        ip_camera_url=IP_CAMERA_URL,
        conf_threshold=CONF_THRESHOLD
    )
    
    # Choose IP camera if URL provided, else webcam
    camera_source = IP_CAMERA_URL if IP_CAMERA_URL else 0
    
    detector.run_detection(
        source=camera_source,
        save_video=False,
        output_path="license_plate_detection_output.mp4"
    )


if __name__ == "__main__":
    main()
