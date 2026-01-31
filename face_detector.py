"""
Face Detection and ROI Extraction Module

Uses MediaPipe for robust face detection and extracts the forehead region
which provides the best signal for remote photoplethysmography.
"""

import cv2
import numpy as np
import mediapipe as mp


class FaceDetector:
    """Detects faces and extracts ROI (Region of Interest) for pulse detection."""
    
    def __init__(self, min_detection_confidence=0.7):
        """
        Initialize face detector.
        
        Args:
            min_detection_confidence: Minimum confidence for face detection (0-1)
        """
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5
        )
        
        # Forehead landmark indices (MediaPipe face mesh)
        # These define the forehead region which has good blood flow visibility
        self.forehead_indices = [10, 338, 297, 332, 284, 251, 389, 356, 454, 
                                  323, 361, 288, 397, 365, 379, 378, 400, 377,
                                  152, 148, 176, 149, 150, 136, 172, 58, 132,
                                  93, 234, 127, 162, 21, 54, 103, 67, 109]
        
        # Alternative: Cheek regions (also good for rPPG)
        self.left_cheek_indices = [50, 101, 118, 119, 120, 121, 128, 245]
        self.right_cheek_indices = [280, 330, 347, 348, 349, 350, 357, 465]
    
    def detect(self, frame):
        """
        Detect face and extract ROI.
        
        Args:
            frame: BGR image from OpenCV
            
        Returns:
            tuple: (roi_frame, bbox, landmarks) or (None, None, None) if no face
                   roi_frame: Cropped forehead region
                   bbox: (x, y, w, h) bounding box of ROI
                   landmarks: All face landmarks
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None, None, None
        
        face_landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]
        
        # Extract forehead ROI
        roi, bbox = self._extract_forehead_roi(frame, face_landmarks, w, h)
        
        return roi, bbox, face_landmarks
    
    def _extract_forehead_roi(self, frame, landmarks, w, h):
        """Extract the forehead region as ROI."""
        # Get forehead landmark coordinates
        points = []
        for idx in self.forehead_indices:
            if idx < len(landmarks.landmark):
                lm = landmarks.landmark[idx]
                x, y = int(lm.x * w), int(lm.y * h)
                points.append([x, y])
        
        if len(points) < 4:
            # Fallback: use top portion of face
            return self._extract_top_face_roi(frame, landmarks, w, h)
        
        points = np.array(points)
        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        
        # Add padding
        padding = 5
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)
        
        roi = frame[y_min:y_max, x_min:x_max]
        bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
        
        return roi, bbox
    
    def _extract_top_face_roi(self, frame, landmarks, w, h):
        """Fallback: extract top third of face as forehead approximation."""
        # Get face bounding box from all landmarks
        xs = [lm.x * w for lm in landmarks.landmark]
        ys = [lm.y * h for lm in landmarks.landmark]
        
        x_min, x_max = int(min(xs)), int(max(xs))
        y_min, y_max = int(min(ys)), int(max(ys))
        
        # Take top third as forehead
        face_height = y_max - y_min
        forehead_y_max = y_min + int(face_height * 0.35)
        
        # Narrow the width slightly
        face_width = x_max - x_min
        x_min = x_min + int(face_width * 0.15)
        x_max = x_max - int(face_width * 0.15)
        
        roi = frame[y_min:forehead_y_max, x_min:x_max]
        bbox = (x_min, y_min, x_max - x_min, forehead_y_max - y_min)
        
        return roi, bbox
    
    def draw_roi(self, frame, bbox, color=(0, 255, 0), thickness=2):
        """Draw ROI bounding box on frame."""
        if bbox is None:
            return frame
        
        x, y, w, h = bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        return frame
    
    def close(self):
        """Release resources."""
        self.face_mesh.close()
