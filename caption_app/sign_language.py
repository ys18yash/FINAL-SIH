"""
Sign Language Recognition Module for Caption App
Integrates the Handwave sign language recognition into the caption overlay
"""

import warnings
# Suppress sklearn and protobuf deprecation warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
warnings.filterwarnings('ignore', category=UserWarning, module='google.protobuf')

import cv2
import mediapipe as mp
import numpy as np
import joblib
import os
import logging
from typing import Optional, Callable
from PyQt5.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)

# Check if required dependencies are available
SIGN_LANGUAGE_AVAILABLE = False
_model = None
_mp_hands = None

def _check_dependencies():
    """Check if all required dependencies are available"""
    global SIGN_LANGUAGE_AVAILABLE
    try:
        import cv2
        import mediapipe
        import numpy
        import joblib
        SIGN_LANGUAGE_AVAILABLE = True
    except ImportError as e:
        logger.warning(f"Sign language dependencies not available: {e}")
        SIGN_LANGUAGE_AVAILABLE = False
    return SIGN_LANGUAGE_AVAILABLE

_check_dependencies()


class SignLanguageRecognizer:
    """Hand sign language recognizer using MediaPipe and trained ML model"""
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the sign language recognizer
        
        Args:
            model_path: Path to the trained model file (.h5)
                       If None, will look in default locations
        """
        self.model = None
        self.hands = None
        self.mp_hands = mp.solutions.hands
        
        # Find model path - try different models for compatibility
        if model_path is None:
            # Look in default locations - try svm first (more compatible), then knn, then rf
            model_names = ['svm.h5', 'knn.h5', 'rf.h5']
            base_paths = [
                os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Handwave-main', 'Training', 'Models'),
                os.path.join(os.path.dirname(__file__), '..', 'Handwave-main', 'Training', 'Models'),
                os.path.join(os.getcwd(), 'Handwave-main', 'Training', 'Models'),
            ]
            possible_paths = []
            for base in base_paths:
                for model_name in model_names:
                    possible_paths.append(os.path.join(base, model_name))
            
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
        
        if model_path and os.path.exists(model_path):
            try:
                self.model = joblib.load(model_path)
                logger.info(f"Loaded sign language model from: {model_path}")
            except Exception as e:
                logger.error(f"Failed to load sign language model: {e}")
                raise
        else:
            raise FileNotFoundError(f"Sign language model not found. Searched paths: {possible_paths if model_path is None else [model_path]}")
        
        # Initialize MediaPipe Hands
        self.hands = self.mp_hands.Hands(
            model_complexity=0,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            max_num_hands=1
        )
    
    def extract_features(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract normalized landmark features from a frame
        
        Args:
            frame: BGR image frame from camera
            
        Returns:
            Numpy array of features, or None if no hand detected
        """
        if frame is None:
            return None
            
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        
        if not results.multi_hand_landmarks:
            return None
        
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # Get landmark positions
        x_vals = [lm.x for lm in hand_landmarks.landmark]
        y_vals = [lm.y for lm in hand_landmarks.landmark]
        
        # Normalize relative to bounding box
        min_x = min(x_vals)
        min_y = min(y_vals)
        
        features = []
        for lm in hand_landmarks.landmark:
            features.append(lm.x - min_x)
            features.append(lm.y - min_y)
        
        return np.asarray(features)
    
    def predict(self, frame: np.ndarray) -> Optional[str]:
        """
        Predict sign language gesture from a frame
        
        Args:
            frame: BGR image frame from camera
            
        Returns:
            Predicted gesture string, or None if no hand detected
        """
        features = self.extract_features(frame)
        if features is None:
            return None
        
        try:
            prediction = self.model.predict([features])[0]
            return str(prediction)
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return None
    
    def get_hand_landmarks_for_drawing(self, frame: np.ndarray):
        """Get hand landmarks and connections for visualization"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        return results.multi_hand_landmarks, self.mp_hands.HAND_CONNECTIONS
    
    def release(self):
        """Release resources"""
        if self.hands:
            self.hands.close()


class SignLanguageWorker(QThread):
    """Worker thread for continuous sign language recognition"""
    
    # Signals
    prediction_ready = pyqtSignal(str)  # Emitted when a new prediction is made
    frame_ready = pyqtSignal(np.ndarray)  # Emitted with each processed frame
    error_occurred = pyqtSignal(str)  # Emitted on errors
    status_changed = pyqtSignal(str)  # Emitted for status updates
    
    def __init__(self, camera_index: int = 0, model_path: Optional[str] = None):
        super().__init__()
        self.camera_index = camera_index
        self.model_path = model_path
        self.running = False
        self.recognizer = None
        self.cap = None
        
        # MediaPipe drawing utilities
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.mp_hands = mp.solutions.hands
        
        # For stabilizing predictions
        self.prediction_buffer = []
        self.buffer_size = 5  # Number of frames to average
        self.last_stable_prediction = None
        self.prediction_threshold = 3  # Min occurrences in buffer to be considered stable
        self.current_prediction = None  # Current frame's prediction for display
        
        # Cache for smooth drawing (prevents flickering)
        self.cached_landmarks = None
        self.cached_prediction = None
        self.cached_bbox = None
    
    def run(self):
        """Main worker loop"""
        self.running = True
        
        # Initialize recognizer
        try:
            self.recognizer = SignLanguageRecognizer(self.model_path)
            self.status_changed.emit("✋ Sign Language Ready")
        except Exception as e:
            self.error_occurred.emit(f"Failed to initialize recognizer: {e}")
            return
        
        # Initialize camera
        try:
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)  # Use DirectShow for faster init on Windows
            if not self.cap.isOpened():
                # Fallback without DirectShow
                self.cap = cv2.VideoCapture(self.camera_index)
                if not self.cap.isOpened():
                    self.error_occurred.emit("Failed to open camera")
                    return
            
            # Set camera properties for better performance
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer for lower latency
            
        except Exception as e:
            self.error_occurred.emit(f"Camera error: {e}")
            return
        
        # Main loop
        while self.running:
            try:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    self.msleep(5)
                    continue
                
                # Mirror the frame for more natural interaction
                frame = cv2.flip(frame, 1)
                
                H, W, _ = frame.shape
                
                # Process frame for hand landmarks (every frame for smooth display)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.recognizer.hands.process(frame_rgb)
                
                prediction = None
                
                if results.multi_hand_landmarks:
                    # Update cache with new landmarks
                    hand_landmarks = results.multi_hand_landmarks[0]
                    self.cached_landmarks = hand_landmarks
                    
                    # Draw hand landmarks and connections on frame
                    self.mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style()
                    )
                    
                    # Get bounding box coordinates
                    x_vals = [lm.x for lm in hand_landmarks.landmark]
                    y_vals = [lm.y for lm in hand_landmarks.landmark]
                    
                    x1 = int(min(x_vals) * W) - 20
                    y1 = int(min(y_vals) * H) - 20
                    x2 = int(max(x_vals) * W) + 20
                    y2 = int(max(y_vals) * H) + 20
                    
                    # Clamp to frame boundaries
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(W, x2)
                    y2 = min(H, y2)
                    
                    self.cached_bbox = (x1, y1, x2, y2)
                    
                    # Extract features and predict
                    features = []
                    min_x = min(x_vals)
                    min_y = min(y_vals)
                    for lm in hand_landmarks.landmark:
                        features.append(lm.x - min_x)
                        features.append(lm.y - min_y)
                    
                    try:
                        prediction = str(self.recognizer.model.predict([np.asarray(features)])[0])
                        self.cached_prediction = prediction
                        self.current_prediction = prediction
                    except Exception as e:
                        logger.error(f"Prediction error: {e}")
                    
                    # Draw rectangle around hand
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    
                    # Draw prediction text above hand
                    if self.cached_prediction:
                        cv2.putText(frame, self.cached_prediction, (x1, y1 - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3, cv2.LINE_AA)
                else:
                    # No hand detected - clear cache
                    self.cached_landmarks = None
                    self.cached_prediction = None
                    self.cached_bbox = None
                
                if prediction:
                    # Add to buffer for stabilization
                    self.prediction_buffer.append(prediction)
                    if len(self.prediction_buffer) > self.buffer_size:
                        self.prediction_buffer.pop(0)
                    
                    # Check for stable prediction
                    stable_pred = self._get_stable_prediction()
                    if stable_pred and stable_pred != self.last_stable_prediction:
                        self.last_stable_prediction = stable_pred
                        self.prediction_ready.emit(stable_pred)
                
                # Emit frame for display
                try:
                    self.frame_ready.emit(frame.copy())
                except Exception:
                    pass
                
                # Small sleep to yield CPU and maintain ~30fps
                self.msleep(16)
                
            except Exception as e:
                logger.error(f"Error in sign language worker: {e}")
                self.msleep(50)
        
        # Cleanup
        if self.cap:
            self.cap.release()
        if self.recognizer:
            self.recognizer.release()
    
    def _get_stable_prediction(self) -> Optional[str]:
        """Get a stable prediction from the buffer"""
        if len(self.prediction_buffer) < self.buffer_size:
            return None
        
        # Count occurrences of each prediction
        from collections import Counter
        counts = Counter(self.prediction_buffer)
        most_common = counts.most_common(1)[0]
        
        if most_common[1] >= self.prediction_threshold:
            return most_common[0]
        return None
    
    def stop(self):
        """Stop the worker"""
        self.running = False
        self.wait()  # Wait for thread to finish
    
    def clear_buffer(self):
        """Clear the prediction buffer"""
        self.prediction_buffer.clear()
        self.last_stable_prediction = None
