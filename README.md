# rPPG Blood Flow Recovery

Recover heart rate and blood flow signals from facial video using remote photoplethysmography.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run live webcam demo
python demo.py

# Or analyze a video file
python demo.py --video path/to/video.mp4
```

## How It Works

1. **Face Detection** - MediaPipe detects faces in each frame
2. **ROI Extraction** - Extracts forehead region (best for pulse detection)
3. **Green Channel** - Averages green channel values (hemoglobin absorption)
4. **Bandpass Filter** - Filters signal to heart rate range (0.7-4 Hz = 42-240 BPM)
5. **Peak Detection** - Finds pulse peaks and estimates heart rate

## Project Structure

```
├── face_detector.py    # Face detection & ROI extraction
├── signal_processor.py # Green channel extraction & filtering
├── pulse_estimator.py  # Heart rate estimation
├── demo.py             # Live webcam demo
└── requirements.txt    # Dependencies
```
