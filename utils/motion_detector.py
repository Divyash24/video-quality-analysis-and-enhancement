"""
utils/motion_detector.py
========================
Motion Detection using two complementary methods:

1. Frame Differencing
   - Computes the absolute pixel-wise difference between the current and
     previous frame.
   - Thresholds and dilates the diff image to find motion contours.
   - Produces a "pixel area" measure of motion extent.

2. Lucas-Kanade Sparse Optical Flow
   - Tracks Shi-Tomasi corner features from the previous frame to the
     current frame.
   - Computes the mean displacement magnitude of successfully tracked
     points.
   - Provides a smoother, directional motion estimate.

Both scores are normalised to [0, 100] and blended into a single
combined Motion Score.

Author  : AI-Assisted Video Enhancement System
Version : 1.0.0
"""

import cv2
import numpy as np
from typing import Optional, Tuple

import config


class MotionDetector:
    """
    Detects and quantifies motion between consecutive video frames.

    Attributes
    ----------
    _prev_gray : np.ndarray or None
        Greyscale version of the previous frame.
    _prev_points : np.ndarray or None
        Feature points detected in the previous frame for optical flow.
    """

    def __init__(self) -> None:
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_points: Optional[np.ndarray] = None

        # Optical-flow termination criteria
        self._of_criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            config.OF_CRITERIA_COUNT,
            config.OF_CRITERIA_EPS,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> dict:
        """
        Analyse a single frame for motion relative to the previous frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR frame from the video source.

        Returns
        -------
        dict with keys:
            motion_score      (float, 0–100)
            diff_score        (float, 0–100)
            optical_flow_score(float, 0–100)
            motion_contours   (list of contours, for visualisation)
            flow_magnitude    (float, mean pixel displacement)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        result = {
            "motion_score"       : 0.0,
            "diff_score"         : 0.0,
            "optical_flow_score" : 0.0,
            "motion_contours"    : [],
            "flow_magnitude"     : 0.0,
        }

        if self._prev_gray is None:
            # First frame – nothing to compare against
            self._prev_gray   = gray
            self._prev_points = self._detect_features(gray)
            return result

        # --- Method 1: Frame Differencing ---
        diff_score, contours = self._frame_difference(gray)

        # --- Method 2: Sparse Optical Flow ---
        of_score, magnitude, new_points = self._optical_flow(gray)

        # --- Combine ---
        # Give 60 % weight to frame-diff (robust) and 40 % to optical flow
        combined = 0.60 * diff_score + 0.40 * of_score

        result["motion_score"]        = float(np.clip(combined, 0.0, 100.0))
        result["diff_score"]          = float(np.clip(diff_score, 0.0, 100.0))
        result["optical_flow_score"]  = float(np.clip(of_score, 0.0, 100.0))
        result["motion_contours"]     = contours
        result["flow_magnitude"]      = float(magnitude)

        # Update state for next frame
        self._prev_gray   = gray
        self._prev_points = new_points if new_points is not None else self._detect_features(gray)

        return result

    def reset(self) -> None:
        """Reset internal state (call when switching video sources)."""
        self._prev_gray   = None
        self._prev_points = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _frame_difference(
        self, gray: np.ndarray
    ) -> Tuple[float, list]:
        """
        Compute motion score using frame differencing.

        Steps:
        1. Absolute difference between current and previous grey frames.
        2. Gaussian blur to suppress noise.
        3. Binary threshold.
        4. Morphological dilation to merge nearby regions.
        5. Find contours and accumulate moving-pixel area.

        Returns
        -------
        score     : float (0–100)
        contours  : list of cv2 contours (for optional overlay)
        """
        diff = cv2.absdiff(self._prev_gray, gray)
        diff = cv2.GaussianBlur(diff, (5, 5), 0)

        _, thresh = cv2.threshold(
            diff,
            config.MOTION_DIFF_THRESHOLD,
            255,
            cv2.THRESH_BINARY,
        )

        # Dilate to connect nearby blobs
        kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dilated = cv2.dilate(thresh, kernel, iterations=2)

        contours, _ = cv2.findContours(
            dilated,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        # Sum area of significant contours
        total_area = sum(
            cv2.contourArea(c)
            for c in contours
            if cv2.contourArea(c) >= config.MOTION_MIN_CONTOUR_AREA
        )

        significant = [
            c for c in contours
            if cv2.contourArea(c) >= config.MOTION_MIN_CONTOUR_AREA
        ]

        # Normalise to 0–100
        score = min(100.0, (total_area / config.MOTION_PIXEL_MAX) * 100.0)
        return score, significant

    def _optical_flow(
        self, gray: np.ndarray
    ) -> Tuple[float, float, Optional[np.ndarray]]:
        """
        Compute motion score using Lucas-Kanade sparse optical flow.

        Returns
        -------
        score     : float (0–100)
        magnitude : float (mean displacement in pixels)
        new_pts   : np.ndarray or None (tracked points in current frame)
        """
        if self._prev_points is None or len(self._prev_points) == 0:
            new_pts = self._detect_features(gray)
            return 0.0, 0.0, new_pts

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            gray,
            self._prev_points,
            None,
            winSize  = config.OF_WIN_SIZE,
            maxLevel = config.OF_MAX_LEVEL,
            criteria = self._of_criteria,
        )

        if next_pts is None or status is None:
            new_pts = self._detect_features(gray)
            return 0.0, 0.0, new_pts

        # Keep only successfully tracked points
        good_prev = self._prev_points[status.ravel() == 1]
        good_next = next_pts[status.ravel() == 1]

        if len(good_prev) == 0:
            new_pts = self._detect_features(gray)
            return 0.0, 0.0, new_pts

        # Mean displacement magnitude
        displacements = np.linalg.norm(good_next - good_prev, axis=1)
        magnitude     = float(np.mean(displacements))

        # Normalise: 10 pixels mean displacement → ~100 score
        score = min(100.0, (magnitude / 10.0) * 100.0)

        # Re-detect features periodically to avoid point starvation
        if len(good_next) < config.OF_MAX_CORNERS // 4:
            new_pts = self._detect_features(gray)
        else:
            new_pts = good_next.reshape(-1, 1, 2)

        return score, magnitude, new_pts

    def _detect_features(self, gray: np.ndarray) -> Optional[np.ndarray]:
        """Detect Shi-Tomasi corner features for optical flow seeding."""
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners    = config.OF_MAX_CORNERS,
            qualityLevel  = config.OF_QUALITY_LEVEL,
            minDistance   = config.OF_MIN_DISTANCE,
            blockSize     = config.OF_BLOCK_SIZE,
        )
        return pts
