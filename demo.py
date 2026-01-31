"""
Live Webcam Demo for rPPG Blood Flow Recovery

Captures video from webcam, detects face, extracts pulse signal,
and displays real-time heart rate estimation.

Usage:
    python demo.py                    # Use webcam
    python demo.py --video video.mp4  # Use video file
"""

import cv2
import numpy as np
import argparse
import time
from collections import deque

from face_detector import FaceDetector
from signal_processor import SignalProcessor
from pulse_estimator import PulseEstimator


class HeartbeatDemo:
    """Live demonstration of rPPG heart rate detection."""
    
    def __init__(self, video_source=0, buffer_seconds=5):
        """
        Initialize the demo.
        
        Args:
            video_source: Camera index (0) or video file path
            buffer_seconds: Seconds of signal to buffer
        """
        self.video_source = video_source
        self.cap = None
        self.fps = 30  # Will be updated from video
        
        # Initialize components
        self.face_detector = FaceDetector()
        self.signal_processor = SignalProcessor(
            buffer_size=buffer_seconds * 30,
            fps=self.fps
        )
        self.pulse_estimator = PulseEstimator(fps=self.fps)
        
        # Display settings
        self.window_name = "Heartbeat - rPPG Demo"
        self.signal_plot_height = 150
        self.info_panel_width = 300
        
        # FPS calculation
        self.frame_times = deque(maxlen=30)
        self.last_frame_time = time.time()
        
        # State
        self.heart_rate = None
        self.confidence = 0.0
        self.status_message = "Looking for face..."
        
    def start(self):
        """Start the demo."""
        # Open video source
        self.cap = cv2.VideoCapture(self.video_source)
        
        if not self.cap.isOpened():
            print(f"Error: Could not open video source: {self.video_source}")
            return
        
        # Get actual FPS from video
        video_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if video_fps > 0:
            self.fps = video_fps
            self.signal_processor.update_fps(self.fps)
            self.pulse_estimator.update_fps(self.fps)
        
        print(f"Started capture at {self.fps:.1f} FPS")
        print("Press 'q' to quit, 'r' to reset signal buffer")
        
        self._run_loop()
        
    def _run_loop(self):
        """Main processing loop."""
        while True:
            ret, frame = self.cap.read()
            
            if not ret:
                if isinstance(self.video_source, str):
                    # Video file ended, restart
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    print("Error: Could not read frame")
                    break
            
            # Update FPS
            self._update_fps()
            
            # Process frame
            display_frame = self._process_frame(frame)
            
            # Show result
            cv2.imshow(self.window_name, display_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self._reset()
        
        self._cleanup()
    
    def _process_frame(self, frame):
        """Process a single frame."""
        # Detect face and get ROI
        roi, bbox, landmarks = self.face_detector.detect(frame)
        
        if roi is not None and roi.size > 0:
            # Extract green channel signal
            green_value = self.signal_processor.extract_green_channel(roi)
            self.signal_processor.add_sample(green_value)
            
            # Get filtered signal
            filtered, raw = self.signal_processor.get_filtered_signal()
            
            if filtered is not None:
                # Estimate heart rate
                self.heart_rate = self.pulse_estimator.estimate_heart_rate(filtered)
                self.confidence = self.pulse_estimator.get_confidence(filtered)
                
                if self.heart_rate:
                    self.status_message = f"Detecting pulse..."
                else:
                    self.status_message = "Building signal buffer..."
            else:
                self.status_message = "Collecting data..."
            
            # Draw ROI on frame
            self.face_detector.draw_roi(frame, bbox, color=(0, 255, 0))
        else:
            self.status_message = "Looking for face..."
            self.heart_rate = None
            self.confidence = 0.0
        
        # Create display with overlays
        display = self._create_display(frame)
        
        return display
    
    def _create_display(self, frame):
        """Create the display frame with all overlays."""
        h, w = frame.shape[:2]
        
        # Create larger canvas for info panel
        canvas_width = w + self.info_panel_width
        canvas_height = h + self.signal_plot_height
        canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
        
        # Place video frame
        canvas[:h, :w] = frame
        
        # Draw signal plot
        self._draw_signal_plot(canvas, w, h)
        
        # Draw info panel
        self._draw_info_panel(canvas, w, h)
        
        return canvas
    
    def _draw_signal_plot(self, canvas, video_width, video_height):
        """Draw the signal waveform plot."""
        plot_x = 0
        plot_y = video_height
        plot_w = video_width
        plot_h = self.signal_plot_height
        
        # Background
        canvas[plot_y:plot_y+plot_h, plot_x:plot_x+plot_w] = (30, 30, 30)
        
        # Get signal
        filtered, raw = self.signal_processor.get_filtered_signal()
        
        if filtered is not None and len(filtered) > 1:
            # Normalize signal for display
            sig = filtered.copy()
            sig = (sig - sig.min()) / (sig.max() - sig.min() + 1e-6)
            
            # Scale to plot area
            points = []
            for i, val in enumerate(sig):
                x = int(plot_x + (i / len(sig)) * plot_w)
                y = int(plot_y + plot_h - val * (plot_h - 20) - 10)
                points.append([x, y])
            
            points = np.array(points, dtype=np.int32)
            
            # Draw waveform
            cv2.polylines(canvas, [points], False, (0, 255, 100), 2)
        
        # Label
        cv2.putText(canvas, "Pulse Signal", (plot_x + 10, plot_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    
    def _draw_info_panel(self, canvas, video_width, video_height):
        """Draw the information panel."""
        panel_x = video_width
        panel_y = 0
        panel_w = self.info_panel_width
        panel_h = video_height + self.signal_plot_height
        
        # Background
        canvas[panel_y:panel_y+panel_h, panel_x:panel_x+panel_w] = (40, 40, 40)
        
        # Title
        cv2.putText(canvas, "HEARTBEAT", (panel_x + 20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(canvas, "rPPG Monitor", (panel_x + 20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        # Divider
        cv2.line(canvas, (panel_x + 20, 90), (panel_x + panel_w - 20, 90),
                 (80, 80, 80), 1)
        
        # Heart rate display
        y_offset = 140
        cv2.putText(canvas, "Heart Rate", (panel_x + 20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
        
        if self.heart_rate:
            hr_text = f"{self.heart_rate:.0f}"
            # Color based on confidence
            if self.confidence > 0.5:
                hr_color = (100, 255, 100)  # Green
            elif self.confidence > 0.3:
                hr_color = (100, 200, 255)  # Yellow-ish
            else:
                hr_color = (100, 100, 255)  # Red-ish
            
            cv2.putText(canvas, hr_text, (panel_x + 20, y_offset + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, hr_color, 3)
            cv2.putText(canvas, "BPM", (panel_x + 140, y_offset + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 1)
        else:
            cv2.putText(canvas, "---", (panel_x + 20, y_offset + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (100, 100, 100), 3)
            cv2.putText(canvas, "BPM", (panel_x + 140, y_offset + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 1)
        
        # Confidence bar
        y_offset = 260
        cv2.putText(canvas, "Signal Quality", (panel_x + 20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        bar_width = panel_w - 40
        bar_height = 15
        bar_x = panel_x + 20
        bar_y = y_offset + 10
        
        # Background bar
        cv2.rectangle(canvas, (bar_x, bar_y), 
                      (bar_x + bar_width, bar_y + bar_height),
                      (60, 60, 60), -1)
        
        # Confidence fill
        fill_width = int(bar_width * self.confidence)
        if self.confidence > 0.5:
            bar_color = (100, 255, 100)
        elif self.confidence > 0.3:
            bar_color = (100, 200, 255)
        else:
            bar_color = (100, 100, 255)
        
        cv2.rectangle(canvas, (bar_x, bar_y),
                      (bar_x + fill_width, bar_y + bar_height),
                      bar_color, -1)
        
        # Status
        y_offset = 320
        cv2.putText(canvas, "Status", (panel_x + 20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        cv2.putText(canvas, self.status_message, (panel_x + 20, y_offset + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # FPS
        y_offset = 380
        actual_fps = self._get_actual_fps()
        cv2.putText(canvas, f"FPS: {actual_fps:.1f}", (panel_x + 20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
        
        # Instructions
        y_offset = panel_h - 60
        cv2.putText(canvas, "Press 'q' to quit", (panel_x + 20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
        cv2.putText(canvas, "Press 'r' to reset", (panel_x + 20, y_offset + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
    
    def _update_fps(self):
        """Update FPS calculation."""
        current_time = time.time()
        self.frame_times.append(current_time - self.last_frame_time)
        self.last_frame_time = current_time
    
    def _get_actual_fps(self):
        """Get actual FPS from recent frames."""
        if not self.frame_times:
            return 0
        avg_frame_time = sum(self.frame_times) / len(self.frame_times)
        return 1.0 / avg_frame_time if avg_frame_time > 0 else 0
    
    def _reset(self):
        """Reset the signal buffer and heart rate history."""
        self.signal_processor.clear()
        self.pulse_estimator.reset()
        self.heart_rate = None
        self.confidence = 0.0
        self.status_message = "Reset - Looking for face..."
        print("Signal buffer reset")
    
    def _cleanup(self):
        """Clean up resources."""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        self.face_detector.close()
        print("Demo stopped")


def main():
    parser = argparse.ArgumentParser(
        description="rPPG Heart Rate Detection Demo"
    )
    parser.add_argument(
        "--video", "-v",
        type=str,
        default=None,
        help="Path to video file (default: use webcam)"
    )
    parser.add_argument(
        "--camera", "-c",
        type=int,
        default=0,
        help="Camera index (default: 0)"
    )
    parser.add_argument(
        "--buffer", "-b",
        type=int,
        default=5,
        help="Signal buffer in seconds (default: 5)"
    )
    
    args = parser.parse_args()
    
    # Determine video source
    video_source = args.video if args.video else args.camera
    
    # Create and run demo
    demo = HeartbeatDemo(
        video_source=video_source,
        buffer_seconds=args.buffer
    )
    demo.start()


if __name__ == "__main__":
    main()
