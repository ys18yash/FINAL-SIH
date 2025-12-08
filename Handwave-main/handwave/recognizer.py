import cv2
import mediapipe as mp
import numpy as np
import joblib


class HandWaveRecognizer:
    def __init__(self, model_path):
        # Load your trained model
        self.model = joblib.load(model_path)

        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            model_complexity=0,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

    def extract_features(self, frame):
        """Extract normalized landmark features from a frame."""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)

        if not results.multi_hand_landmarks:
            return None

        hand_landmarks = results.multi_hand_landmarks[0]

        x_vals = [lm.x for lm in hand_landmarks.landmark]
        y_vals = [lm.y for lm in hand_landmarks.landmark]

        min_x = min(x_vals)
        min_y = min(y_vals)

        features = []
        for lm in hand_landmarks.landmark:
            features.append(lm.x - min_x)
            features.append(lm.y - min_y)

        return np.asarray(features)

    def predict(self, frame):
        """
        Takes a BGR frame, extracts features, and returns a prediction string.
        """
        features = self.extract_features(frame)
        if features is None:
            return None
        
        prediction = self.model.predict([features])[0]
        return str(prediction)
