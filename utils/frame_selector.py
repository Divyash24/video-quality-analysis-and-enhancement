"""
utils/frame_selector.py
=======================
Frame Selection and Saving Module.

Manages saving of categorised frames to disk:

- Best Frames   : Highest quality score frames (for showcase)
- Blurred Frames: Frames detected as blurry (for analysis / debugging)
- Enhanced Frames: Every N-th enhanced frame (for comparison)

Each category is capped at a configurable maximum count to prevent
disk flooding during long video processing runs.

Author  : AI-Assisted Video Enhancement System
Version : 1.0.0
"""

import os
import cv2
import numpy as np
from typing import List, Optional

import config


class FrameSelector:
    """
    Handles selective saving of video frames into categorised directories.

    The selector maintains internal counters and sorted lists to ensure
    only the most relevant frames are persisted within the configured
    limits.
    """

    def __init__(self) -> None:
        # Ensure output directories exist
        os.makedirs(config.BEST_FRAMES_DIR,     exist_ok=True)
        os.makedirs(config.BLURRED_FRAMES_DIR,  exist_ok=True)
        os.makedirs(config.ENHANCED_FRAMES_DIR, exist_ok=True)

        # Tracking for best-frame heap replacement
        # Each entry: (quality_score, frame_number, frame)
        self._best_frames: List[tuple] = []

        # Simple counters
        self._blurred_count  = 0
        self._enhanced_count = 0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def process_frame(
        self,
        frame_number   : int,
        original_frame : np.ndarray,
        enhanced_frame : np.ndarray,
        quality_score  : float,
        is_blurry      : bool,
    ) -> None:
        """
        Evaluate a frame and save it to the appropriate category.

        Parameters
        ----------
        frame_number   : int    – Sequential frame index.
        original_frame : ndarray – Raw BGR frame.
        enhanced_frame : ndarray – Post-enhancement BGR frame.
        quality_score  : float  – Frame Quality Score (0–100).
        is_blurry      : bool   – Whether BlurDetector flagged this frame.
        """
        # --- Best frames: replace-minimum heap strategy ---
        if quality_score >= config.BEST_FRAME_SCORE_THRESHOLD:
            self._maybe_add_best(frame_number, original_frame, quality_score)

        # --- Blurred frames ---
        if is_blurry and self._blurred_count < config.MAX_BLURRED_FRAMES:
            self._save_blurred(frame_number, original_frame)
            self._blurred_count += 1

        # --- Enhanced frames (every N-th frame) ---
        if (
            frame_number % config.ENHANCED_FRAME_SAVE_INTERVAL == 0
            and self._enhanced_count < config.MAX_ENHANCED_FRAMES
        ):
            self._save_enhanced(frame_number, enhanced_frame)
            self._enhanced_count += 1

    def flush_best_frames(self) -> None:
        """
        Write the collected best frames to disk.

        Call this once after the entire video has been processed so that
        we save only the globally best frames rather than just the first
        ones above the threshold.
        """
        # Sort descending by quality score and keep top-N
        self._best_frames.sort(key=lambda x: x[0], reverse=True)
        to_save = self._best_frames[: config.MAX_BEST_FRAMES]

        for idx, (score, frame_num, frame) in enumerate(to_save):
            filename = os.path.join(
                config.BEST_FRAMES_DIR,
                f"best_{idx + 1:03d}_frame{frame_num:06d}_q{score:.1f}.jpg",
            )
            cv2.imwrite(filename, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

        print(f"  [FrameSelector] Saved {len(to_save)} best frame(s) → {config.BEST_FRAMES_DIR}")

    def get_stats(self) -> dict:
        """Return summary statistics of saved frames."""
        return {
            "best_frames_collected"  : len(self._best_frames),
            "best_frames_saved"      : min(len(self._best_frames), config.MAX_BEST_FRAMES),
            "blurred_frames_saved"   : self._blurred_count,
            "enhanced_frames_saved"  : self._enhanced_count,
        }

    def reset(self) -> None:
        """Reset all counters (call between processing runs)."""
        self._best_frames    = []
        self._blurred_count  = 0
        self._enhanced_count = 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _maybe_add_best(
        self,
        frame_number  : int,
        frame         : np.ndarray,
        quality_score : float,
    ) -> None:
        """
        Add a candidate best frame to the internal collection.

        Stores (score, frame_number, frame) tuples.  The list is pruned
        to 2× MAX_BEST_FRAMES to avoid unbounded memory growth.
        """
        self._best_frames.append((quality_score, frame_number, frame.copy()))

        # Trim if collection grows too large to avoid memory issues
        if len(self._best_frames) > config.MAX_BEST_FRAMES * 2:
            self._best_frames.sort(key=lambda x: x[0], reverse=True)
            self._best_frames = self._best_frames[: config.MAX_BEST_FRAMES]

    def _save_blurred(self, frame_number: int, frame: np.ndarray) -> None:
        """Save a blurred frame to the blurred_frames directory."""
        filename = os.path.join(
            config.BLURRED_FRAMES_DIR,
            f"blurred_{self._blurred_count + 1:03d}_frame{frame_number:06d}.jpg",
        )
        cv2.imwrite(filename, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

    def _save_enhanced(self, frame_number: int, frame: np.ndarray) -> None:
        """Save an enhanced frame to the enhanced_frames directory."""
        filename = os.path.join(
            config.ENHANCED_FRAMES_DIR,
            f"enhanced_{self._enhanced_count + 1:03d}_frame{frame_number:06d}.jpg",
        )
        cv2.imwrite(filename, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
