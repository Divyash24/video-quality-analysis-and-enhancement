# AI-Assisted Video Quality Analysis and Adaptive Enhancement System
### Surveillance Applications | CPU-Only | v1.0.0

---

## Overview

A **production-quality** Computer Vision system that analyses surveillance video for quality issues—blur, noise, brightness, contrast, and motion—and applies **adaptive enhancement** in real time. Designed to run entirely on CPU without any GPU or deep-learning dependencies.

Built as a portfolio project suitable for:
- DRDO / defence-tech internship demonstrations
- Computer Vision engineering portfolio on GitHub
- Academic research on image quality assessment

---

## Features

| Feature | Details |
|---|---|
| **Input Sources** | Video file (MP4/AVI/MKV/MOV) or Live Webcam |
| **Motion Detection** | Frame Differencing + Lucas-Kanade Sparse Optical Flow |
| **Blur Detection** | Variance of Laplacian + Tenengrad + Brenner gradient |
| **Quality Metrics** | Brightness, Contrast, Noise Estimation, Composite Score (0–100) |
| **Adaptive Enhancement** | CLAHE, Gamma Correction, Unsharp Masking, FastNlMeans Denoising |
| **Comparison Player** | Side-by-side OpenCV window with live HUD overlay |
| **Reports** | CSV log, Motion / Blur / Quality vs Time graphs (PNG) |
| **Frame Saving** | Best Frames, Blurred Frames, Enhanced Frames |

---

## Project Structure

```
Video-blur-enhancer/
│
├── main.py               # Entry point – interactive CLI
├── config.py             # All tuneable constants & thresholds
├── video_processor.py    # Per-frame pipeline orchestrator
│
├── utils/
│   ├── __init__.py
│   ├── motion_detector.py   # Frame-diff + Optical Flow
│   ├── blur_detector.py     # Laplacian + Tenengrad + Brenner
│   ├── quality_analyzer.py  # Brightness · Contrast · Noise · Score
│   ├── enhancement.py       # Adaptive enhancement engine
│   ├── report_generator.py  # CSV + Matplotlib graphs
│   └── frame_selector.py    # Best / blurred / enhanced frame saving
│
├── output_videos/           # Enhanced video output
├── output_frames/
│   ├── best_frames/         # Highest quality frames
│   ├── blurred_frames/      # Detected blurry frames
│   └── enhanced_frames/     # Sample enhanced frames
├── output_reports/          # CSV report + PNG graphs
│
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# 1. Clone / download the project
cd "Video blur enhancer"

# 2. (Recommended) Create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
python main.py
```

The interactive menu will guide you through:

```
Step 1 – Select Input Source
  [1] Video File
  [2] Live Webcam

Step 2 – Analysis Pipeline (runs automatically)

Step 3 – Generate Enhanced Video? [y/n]

Step 4 – Side-by-Side Comparison Player

Step 5 – CSV & Graph Reports (generated automatically)
```

---

## Processing Pipeline (Per Frame)

```
Frame Input
    │
    ├─► Motion Detector
    │       • Frame Differencing
    │       • Lucas-Kanade Optical Flow
    │       └─► Motion Score (0–100)
    │
    ├─► Blur Detector
    │       • Variance of Laplacian   (weight: 50%)
    │       • Tenengrad                (weight: 30%)
    │       • Brenner Gradient        (weight: 20%)
    │       └─► Blur Score (0–100, higher = sharper)
    │
    ├─► Quality Analyzer
    │       • Brightness  (mean intensity)
    │       • Contrast    (std deviation)
    │       • Noise       (MAD residual method)
    │       └─► Quality Score (0–100)
    │
    └─► Adaptive Enhancer
            IF Noisy       → FastNlMeans Denoising
            IF Dark        → Gamma Brightening (γ > 1)
            IF Over-exposed→ Gamma Darkening   (γ < 1)
            IF Low Contrast→ CLAHE on L-channel
            IF Blurry      → Unsharp Masking
            (Multiple enhancements can be combined)
```

---

## Adaptive Enhancement Logic

| Detected Issue | Enhancement Applied |
|---|---|
| Noisy Frame | Fast Non-Local Means Denoising |
| Dark Frame | Gamma Correction (γ = 1.8) |
| Over-exposed | Gamma Correction (γ = 0.6) |
| Low Contrast | CLAHE (LAB L-channel, clip=2.5) |
| Blurry Frame | Unsharp Masking (α=1.5, β=−0.5) |
| Multiple issues | Combined in priority order |

---

## Comparison Player Controls

| Key | Action |
|---|---|
| `Q` / `ESC` | Quit |
| `→` / `D` | Next frame (cache mode) |
| `←` / `A` | Previous frame (cache mode) |

### HUD Overlay (displayed on both panels)

- Frame Number
- Motion Score
- Blur Score + [BLURRY] tag
- Quality Score
- Brightness value & label (Dark / Normal / Bright)
- Contrast value & label (Low / Normal / High)
- Current Enhancement
- FPS

---

## Output Files

| File / Directory | Description |
|---|---|
| `output_videos/enhanced_output.mp4` | Full enhanced video |
| `output_frames/best_frames/` | Top-quality frames (JPEG) |
| `output_frames/blurred_frames/` | Detected blurry frames (JPEG) |
| `output_frames/enhanced_frames/` | Sample enhanced frames (JPEG) |
| `output_reports/quality_report.csv` | Per-frame metric log |
| `output_reports/motion_vs_time.png` | Motion score graph |
| `output_reports/blur_vs_time.png` | Blur score graph |
| `output_reports/quality_vs_time.png` | Quality score graph |

---

## Configuration

All system parameters are centralised in `config.py`. Key parameters:

```python
# Blur thresholds
BLUR_LAPLACIAN_THRESHOLD  = 100.0
BLUR_TENENGRAD_THRESHOLD  = 200.0
BLUR_BRENNER_THRESHOLD    = 50.0

# Brightness (0–255 mean pixel value)
BRIGHTNESS_DARK_THRESHOLD   = 60
BRIGHTNESS_BRIGHT_THRESHOLD = 200

# Contrast (std deviation)
CONTRAST_LOW_THRESHOLD  = 30

# Noise
NOISE_THRESHOLD = 8.0

# CLAHE
CLAHE_CLIP_LIMIT = 2.5

# Gamma
GAMMA_DARK_VALUE  = 1.8
GAMMA_BRIGHT_VALUE= 0.6
```

---

## Technical Notes

- **No GPU required** – all operations use CPU-optimised OpenCV primitives.
- **No deep learning** – classical signal-processing methods throughout.
- **Python 3.8+** compatible.
- **PEP 8 compliant** – fully commented, professionally structured.
- **Memory-safe** – frame caching is bounded to prevent OOM on long videos.

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `opencv-python` | ≥ 4.8 | Computer vision core |
| `numpy` | ≥ 1.24 | Numerical arrays |
| `pandas` | ≥ 2.0 | CSV report generation |
| `matplotlib` | ≥ 3.7 | Graph plotting |
| `tqdm` | ≥ 4.65 | Progress display |

---

## Author

Developed as a comprehensive Computer Vision portfolio project.  
Suitable for DRDO internship demonstrations and academic research.

---

## License

MIT License – free for academic and personal use.
