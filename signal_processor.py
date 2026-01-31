"""
Signal Processing Module

Extracts green channel signal from ROI and applies bandpass filtering
to isolate the blood volume pulse (BVP) signal.
"""

import numpy as np
from scipy import signal


class SignalProcessor:
    """Processes video frames to extract and filter the pulse signal."""
    
    def __init__(self, buffer_size=150, fps=30):
        """
        Initialize signal processor.
        
        Args:
            buffer_size: Number of frames to keep in buffer (5 seconds at 30fps)
            fps: Expected frames per second of video
        """
        self.buffer_size = buffer_size
        self.fps = fps
        self.signal_buffer = []
        self.time_buffer = []
        
        # Heart rate range: 42-240 BPM = 0.7-4 Hz
        self.lowcut = 0.7
        self.highcut = 4.0
        
    def extract_green_channel(self, roi):
        """
        Extract average green channel value from ROI.
        
        The green channel is most sensitive to blood volume changes
        due to hemoglobin absorption characteristics.
        
        Args:
            roi: BGR image of the region of interest
            
        Returns:
            float: Average green channel intensity
        """
        if roi is None or roi.size == 0:
            return None
        
        # Extract green channel (index 1 in BGR)
        green_channel = roi[:, :, 1]
        
        # Return spatial average
        return np.mean(green_channel)
    
    def add_sample(self, value, timestamp=None):
        """
        Add a new sample to the signal buffer.
        
        Args:
            value: Green channel average value
            timestamp: Optional timestamp for the sample
        """
        if value is None:
            return
        
        self.signal_buffer.append(value)
        self.time_buffer.append(timestamp if timestamp else len(self.signal_buffer) / self.fps)
        
        # Keep buffer at fixed size
        if len(self.signal_buffer) > self.buffer_size:
            self.signal_buffer.pop(0)
            self.time_buffer.pop(0)
    
    def get_filtered_signal(self):
        """
        Apply bandpass filter to extract pulse signal.
        
        Returns:
            tuple: (filtered_signal, raw_signal) as numpy arrays
        """
        if len(self.signal_buffer) < 30:  # Need at least 1 second of data
            return None, None
        
        raw_signal = np.array(self.signal_buffer)
        
        # Detrend to remove slow baseline drift
        detrended = signal.detrend(raw_signal)
        
        # Normalize
        normalized = (detrended - np.mean(detrended)) / (np.std(detrended) + 1e-6)
        
        # Apply bandpass filter
        filtered = self._bandpass_filter(normalized)
        
        return filtered, raw_signal
    
    def _bandpass_filter(self, data):
        """
        Apply Butterworth bandpass filter.
        
        Args:
            data: Input signal array
            
        Returns:
            Filtered signal
        """
        # Nyquist frequency
        nyq = 0.5 * self.fps
        
        # Normalized cutoff frequencies
        low = self.lowcut / nyq
        high = self.highcut / nyq
        
        # Ensure frequencies are valid
        low = max(0.01, min(low, 0.99))
        high = max(low + 0.01, min(high, 0.99))
        
        # Design filter
        try:
            b, a = signal.butter(2, [low, high], btype='band')
            filtered = signal.filtfilt(b, a, data)
            return filtered
        except Exception:
            # Fallback: return detrended signal
            return data
    
    def get_signal_quality(self):
        """
        Estimate signal quality based on signal characteristics.
        
        Returns:
            float: Quality score from 0 (poor) to 1 (excellent)
        """
        filtered, raw = self.get_filtered_signal()
        
        if filtered is None:
            return 0.0
        
        # Calculate signal-to-noise ratio approximation
        signal_power = np.var(filtered)
        
        # Quality based on whether we have clear oscillations
        if signal_power < 0.01:
            return 0.2
        
        # Check for periodic content using autocorrelation
        autocorr = np.correlate(filtered, filtered, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        autocorr = autocorr / autocorr[0]
        
        # Look for peaks in autocorrelation (indicates periodicity)
        min_period = int(self.fps / self.highcut)  # Minimum samples per beat
        max_period = int(self.fps / self.lowcut)   # Maximum samples per beat
        
        if max_period >= len(autocorr):
            return 0.3
        
        search_region = autocorr[min_period:max_period]
        if len(search_region) == 0:
            return 0.3
        
        peak_value = np.max(search_region)
        
        # Map peak autocorrelation to quality score
        quality = np.clip(peak_value, 0, 1)
        
        return quality
    
    def clear(self):
        """Clear the signal buffer."""
        self.signal_buffer = []
        self.time_buffer = []
    
    def update_fps(self, fps):
        """Update the FPS estimate."""
        self.fps = max(1, fps)
