"""
Pulse Estimation Module

Estimates heart rate from the filtered pulse signal using
FFT-based frequency analysis and peak detection.
"""

import numpy as np
from scipy import signal as scipy_signal
from scipy.fft import fft, fftfreq


class PulseEstimator:
    """Estimates heart rate from the blood volume pulse signal."""
    
    def __init__(self, fps=30):
        """
        Initialize pulse estimator.
        
        Args:
            fps: Frames per second of the video
        """
        self.fps = fps
        self.hr_history = []
        self.history_size = 10  # Smooth over last 10 estimates
        
        # Valid heart rate range (BPM)
        self.min_hr = 42
        self.max_hr = 180
    
    def estimate_heart_rate(self, filtered_signal):
        """
        Estimate heart rate from filtered signal using FFT.
        
        Args:
            filtered_signal: Bandpass filtered pulse signal
            
        Returns:
            float: Estimated heart rate in BPM, or None if cannot estimate
        """
        if filtered_signal is None or len(filtered_signal) < 60:
            return None
        
        # Apply window to reduce spectral leakage
        windowed = filtered_signal * np.hanning(len(filtered_signal))
        
        # Compute FFT
        n = len(windowed)
        yf = fft(windowed)
        xf = fftfreq(n, 1/self.fps)
        
        # Get positive frequencies only
        positive_mask = xf > 0
        xf = xf[positive_mask]
        yf = np.abs(yf[positive_mask])
        
        # Limit to heart rate frequency range
        freq_min = self.min_hr / 60  # Convert BPM to Hz
        freq_max = self.max_hr / 60
        
        valid_mask = (xf >= freq_min) & (xf <= freq_max)
        
        if not np.any(valid_mask):
            return None
        
        valid_freqs = xf[valid_mask]
        valid_power = yf[valid_mask]
        
        # Find dominant frequency
        peak_idx = np.argmax(valid_power)
        peak_freq = valid_freqs[peak_idx]
        
        # Convert to BPM
        hr_bpm = peak_freq * 60
        
        # Add to history for smoothing
        self.hr_history.append(hr_bpm)
        if len(self.hr_history) > self.history_size:
            self.hr_history.pop(0)
        
        # Return smoothed estimate
        return self._get_smoothed_hr()
    
    def estimate_heart_rate_peaks(self, filtered_signal):
        """
        Alternative: Estimate heart rate using peak detection.
        
        Args:
            filtered_signal: Bandpass filtered pulse signal
            
        Returns:
            float: Estimated heart rate in BPM
        """
        if filtered_signal is None or len(filtered_signal) < 60:
            return None
        
        # Find peaks in the signal
        min_distance = int(self.fps * 60 / self.max_hr)  # Min samples between peaks
        
        peaks, properties = scipy_signal.find_peaks(
            filtered_signal,
            distance=min_distance,
            prominence=0.1
        )
        
        if len(peaks) < 2:
            return None
        
        # Calculate intervals between peaks
        intervals = np.diff(peaks)
        
        # Convert to BPM
        avg_interval = np.mean(intervals)
        hr_bpm = (self.fps / avg_interval) * 60
        
        # Validate range
        if hr_bpm < self.min_hr or hr_bpm > self.max_hr:
            return None
        
        return hr_bpm
    
    def _get_smoothed_hr(self):
        """Get smoothed heart rate from history."""
        if not self.hr_history:
            return None
        
        # Use median for robustness against outliers
        return np.median(self.hr_history)
    
    def get_confidence(self, filtered_signal):
        """
        Estimate confidence in the heart rate measurement.
        
        Args:
            filtered_signal: Bandpass filtered pulse signal
            
        Returns:
            float: Confidence score from 0 to 1
        """
        if filtered_signal is None or len(filtered_signal) < 60:
            return 0.0
        
        # Compute power spectrum
        windowed = filtered_signal * np.hanning(len(filtered_signal))
        n = len(windowed)
        yf = np.abs(fft(windowed))
        xf = fftfreq(n, 1/self.fps)
        
        # Get positive frequencies in HR range
        freq_min = self.min_hr / 60
        freq_max = self.max_hr / 60
        
        valid_mask = (xf >= freq_min) & (xf <= freq_max)
        
        if not np.any(valid_mask):
            return 0.0
        
        valid_power = yf[valid_mask]
        
        # Confidence based on how dominant the peak is
        if len(valid_power) == 0:
            return 0.0
        
        peak_power = np.max(valid_power)
        total_power = np.sum(valid_power)
        
        if total_power == 0:
            return 0.0
        
        # Ratio of peak to total (higher = more confident)
        peak_ratio = peak_power / total_power
        
        # Also check history stability
        if len(self.hr_history) >= 3:
            hr_std = np.std(self.hr_history[-5:])
            stability = max(0, 1 - hr_std / 20)  # Penalize high variance
        else:
            stability = 0.5
        
        confidence = (peak_ratio * 0.6 + stability * 0.4)
        return np.clip(confidence, 0, 1)
    
    def reset(self):
        """Reset heart rate history."""
        self.hr_history = []
    
    def update_fps(self, fps):
        """Update the FPS estimate."""
        self.fps = max(1, fps)
