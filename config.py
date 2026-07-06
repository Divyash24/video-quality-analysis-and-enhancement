"""
config.py
=========
Central configuration file for the AI-Assisted Video Quality Analysis
and Adaptive Enhancement System.

All thresholds, parameters, and output paths are defined here.
Modify this file to tune the system behaviour without touching core logic.

Author  : AI-Assisted Video Enhancement System
Version : 1.0.0
"""

import os

# ---------------------------------------------------------------------------
# OUTPUT DIRECTORIES
# ---------------------------------------------------------------------------
OUTPUT_VIDEO_DIR   = "output_videos"
OUTPUT_FRAMES_DIR  = "output_frames"
OUTPUT_REPORTS_DIR = "output_reports"

# Sub-directories for frame categories
BEST_FRAMES_DIR     = os.path.join(OUTPUT_FRAMES_DIR, "best_frames")
BLURRED_FRAMES_DIR  = os.path.join(OUTPUT_FRAMES_DIR, "blurred_frames")
ENHANCED_FRAMES_DIR = os.path.join(OUTPUT_FRAMES_DIR, "enhanced_frames")

# Output file names
ENHANCED_VIDEO_NAME = "enhanced_output.mp4"
CSV_REPORT_NAME     = "quality_report.csv"
MOTION_GRAPH_NAME   = "motion_vs_time.png"
BLUR_GRAPH_NAME     = "blur_vs_time.png"
QUALITY_GRAPH_NAME  = "quality_vs_time.png"

# ---------------------------------------------------------------------------
# BLUR DETECTION THRESHOLDS
# ---------------------------------------------------------------------------
# Variance of Laplacian: below this value → frame is blurry
BLUR_LAPLACIAN_THRESHOLD  = 100.0

# Tenengrad threshold (Sobel-based): below this → blurry
BLUR_TENENGRAD_THRESHOLD  = 200.0

# Brenner gradient threshold: below this → blurry
BLUR_BRENNER_THRESHOLD    = 50.0

# Weights for combining the three blur metrics into a single Blur Score
BLUR_WEIGHT_LAPLACIAN  = 0.50
BLUR_WEIGHT_TENENGRAD  = 0.30
BLUR_WEIGHT_BRENNER    = 0.20

# Normalisation ceiling values (used to map raw values → 0–100 score)
BLUR_LAPLACIAN_MAX = 1500.0
BLUR_TENENGRAD_MAX = 5000.0
BLUR_BRENNER_MAX   = 2000.0

# A frame with Blur Score BELOW this is saved in blurred_frames/
BLURRY_FRAME_SCORE_THRESHOLD = 30.0

# ---------------------------------------------------------------------------
# BRIGHTNESS THRESHOLDS
# ---------------------------------------------------------------------------
# Mean pixel intensity (0–255) ranges
BRIGHTNESS_DARK_THRESHOLD   = 60    # below → "Dark"
BRIGHTNESS_BRIGHT_THRESHOLD = 200   # above → "Over-exposed"
# Between the two → "Normal"

# ---------------------------------------------------------------------------
# CONTRAST THRESHOLDS
# ---------------------------------------------------------------------------
# Standard deviation of grey-scale pixel values
CONTRAST_LOW_THRESHOLD  = 30    # below → "Low Contrast"
CONTRAST_HIGH_THRESHOLD = 80    # above → "High Contrast"

# ---------------------------------------------------------------------------
# NOISE ESTIMATION
# ---------------------------------------------------------------------------
# Estimated noise sigma above this value → frame is "Noisy"
NOISE_THRESHOLD = 8.0

# ---------------------------------------------------------------------------
# MOTION DETECTION
# ---------------------------------------------------------------------------
# Frame-difference absolute threshold (pixel-level)
MOTION_DIFF_THRESHOLD   = 25

# Minimum contour area (pixels²) to count as motion
MOTION_MIN_CONTOUR_AREA = 500

# Optical-flow: Shi-Tomasi corner parameters
OF_MAX_CORNERS      = 200
OF_QUALITY_LEVEL    = 0.3
OF_MIN_DISTANCE     = 7
OF_BLOCK_SIZE       = 7

# Optical-flow: Lucas-Kanade parameters
OF_WIN_SIZE         = (15, 15)
OF_MAX_LEVEL        = 2
OF_CRITERIA_EPS     = 0.03
OF_CRITERIA_COUNT   = 10

# Motion score normalisation ceiling (pixel-count of moving region)
MOTION_PIXEL_MAX    = 50000.0

# ---------------------------------------------------------------------------
# FRAME QUALITY SCORE WEIGHTS  (must sum to 1.0)
# ---------------------------------------------------------------------------
QUALITY_WEIGHT_BLUR       = 0.40
QUALITY_WEIGHT_BRIGHTNESS = 0.20
QUALITY_WEIGHT_CONTRAST   = 0.20
QUALITY_WEIGHT_NOISE      = 0.20

# A frame with Quality Score ABOVE this is saved in best_frames/
BEST_FRAME_SCORE_THRESHOLD = 75.0

# ---------------------------------------------------------------------------
# ENHANCEMENT PARAMETERS
# ---------------------------------------------------------------------------
# CLAHE (Contrast Limited Adaptive Histogram Equalization)
CLAHE_CLIP_LIMIT    = 2.5
CLAHE_TILE_GRID     = (8, 8)

# Gamma correction
GAMMA_DARK_VALUE    = 1.8    # > 1 → brighten dark frames
GAMMA_BRIGHT_VALUE  = 0.6   # < 1 → darken over-exposed frames

# Unsharp masking (sharpening)
SHARPEN_KERNEL_SIZE = (5, 5)
SHARPEN_SIGMA       = 1.0
SHARPEN_ALPHA       = 1.5    # weight of original
SHARPEN_BETA        = -0.5   # weight of blurred (negative → subtract)

# Fast Non-Local Means Denoising
DENOISE_H           = 10     # filter strength
DENOISE_TEMPLATE    = 7      # template window size
DENOISE_SEARCH      = 21     # search window size

# ---------------------------------------------------------------------------
# FRAME SAVING
# ---------------------------------------------------------------------------
# Maximum number of best/blurred frames to save (to avoid disk flooding)
MAX_BEST_FRAMES    = 20
MAX_BLURRED_FRAMES = 20
MAX_ENHANCED_FRAMES= 20

# Save every N-th enhanced frame (1 = every frame)
ENHANCED_FRAME_SAVE_INTERVAL = 30

# ---------------------------------------------------------------------------
# VIDEO OUTPUT
# ---------------------------------------------------------------------------
# FourCC codec for enhanced video (MP4V is broadly compatible)
VIDEO_FOURCC    = "mp4v"
# If 0 → use source FPS; otherwise override
VIDEO_OUTPUT_FPS = 0

# ---------------------------------------------------------------------------
# COMPARISON PLAYER
# ---------------------------------------------------------------------------
# Maximum display width for each panel in the side-by-side window
PLAYER_PANEL_WIDTH  = 720
PLAYER_PANEL_HEIGHT = 405

# HUD overlay text colour (BGR)
HUD_TEXT_COLOR  = (0, 255, 128)
HUD_FONT_SCALE  = 0.55
HUD_THICKNESS   = 1

# ---------------------------------------------------------------------------
# WEBCAM
# ---------------------------------------------------------------------------
WEBCAM_INDEX    = 0    # 0 = default camera
WEBCAM_WIDTH    = 1280
WEBCAM_HEIGHT   = 720
