"""
utils/quality_analyzer.py
==========================
Frame Quality Analysis Module.

Analyses four perceptual attributes of a video frame and synthesises
them into a single Frame Quality Score (0–100).

Attributes Measured
-------------------
1. Brightness  – Mean pixel intensity of the greyscale frame.
2. Contrast    – Standard deviation of greyscale pixel values.
3. Noise Level – Estimated using the high-frequency residual method:
                 a median-filtered version of the frame is subtracted
                 from the original; the standard deviation of the
                 residual approximates the noise sigma.
4. Blur Score  – Passed in directly from BlurDetector to avoid
                 redundant computation.

Scoring
-------
Each attribute is assessed against the thresholds defined in config.py.
A penalty is deducted from 100 for each detected issue; the final
Quality Score reflects how many problems the frame has and how severe
they are.

Author  : AI-Assisted Video Enhancement System
Version : 1.0.0
"""

import cv2
import numpy as np

import config


class QualityAnalyzer:
    """
    Analyses frame quality across brightness, contrast, noise, and blur.
    """

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def analyze(self, frame: np.ndarray, blur_score: float) -> dict:
        """
        Compute quality metrics for a single frame.

        Parameters
        ----------
        frame      : np.ndarray
            BGR frame from the video source.
        blur_score : float
            Pre-computed blur score from BlurDetector (0–100).

        Returns
        -------
        dict with keys:
            quality_score     (float, 0–100)
            brightness        (float, 0–255 mean intensity)
            brightness_label  (str, "Dark" | "Normal" | "Bright")
            contrast          (float, standard deviation)
            contrast_label    (str, "Low" | "Normal" | "High")
            noise_sigma       (float, estimated noise level)
            is_noisy          (bool)
            issues            (list[str], human-readable detected issues)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        brightness, brightness_label = self._compute_brightness(gray)
        contrast,   contrast_label   = self._compute_contrast(gray)
        noise_sigma                  = self._estimate_noise(gray)
        is_noisy                     = noise_sigma > config.NOISE_THRESHOLD

        # Build list of detected issues
        issues = []
        if brightness_label == "Dark":
            issues.append("Dark Frame")
        elif brightness_label == "Bright":
            issues.append("Over-exposed")
        if contrast_label == "Low":
            issues.append("Low Contrast")
        if is_noisy:
            issues.append("Noisy")
        if blur_score < config.BLURRY_FRAME_SCORE_THRESHOLD:
            issues.append("Blurry")

        # Compute composite quality score
        quality_score = self._compute_quality_score(
            blur_score, brightness, contrast, noise_sigma
        )

        return {
            "quality_score"    : quality_score,
            "brightness"       : float(brightness),
            "brightness_label" : brightness_label,
            "contrast"         : float(contrast),
            "contrast_label"   : contrast_label,
            "noise_sigma"      : float(noise_sigma),
            "is_noisy"         : is_noisy,
            "issues"           : issues,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_brightness(gray: np.ndarray):
        """
        Compute mean pixel intensity and classify the frame illumination.

        Returns
        -------
        (brightness_value, label)
        """
        mean_val = float(np.mean(gray))

        if mean_val < config.BRIGHTNESS_DARK_THRESHOLD:
            label = "Dark"
        elif mean_val > config.BRIGHTNESS_BRIGHT_THRESHOLD:
            label = "Bright"
        else:
            label = "Normal"

        return mean_val, label

    @staticmethod
    def _compute_contrast(gray: np.ndarray):
        """
        Compute standard deviation of pixel values as a contrast proxy.

        Returns
        -------
        (contrast_value, label)
        """
        std_val = float(np.std(gray))

        if std_val < config.CONTRAST_LOW_THRESHOLD:
            label = "Low"
        elif std_val > config.CONTRAST_HIGH_THRESHOLD:
            label = "High"
        else:
            label = "Normal"

        return std_val, label

    @staticmethod
    def _estimate_noise(gray: np.ndarray) -> float:
        """
        Estimate image noise sigma using the median-filter residual method.

        Algorithm
        ---------
        1. Apply a 3×3 median filter to obtain a smoothed reference.
        2. Compute the absolute difference between original and smoothed.
        3. Use the formula:  sigma = 1.4826 × median(|residual|)
           (robust sigma estimator from Donoho & Johnstone, 1994).

        This is fast, requires no training data, and works well for
        additive Gaussian noise typical of surveillance cameras.
        """
        smoothed = cv2.medianBlur(gray, 3)
        residual = np.abs(gray.astype(np.float32) - smoothed.astype(np.float32))
        # Robust sigma estimate: 1.4826 × MAD
        sigma    = 1.4826 * float(np.median(residual))
        return sigma

    @staticmethod
    def _compute_quality_score(
        blur_score   : float,
        brightness   : float,
        contrast     : float,
        noise_sigma  : float,
    ) -> float:
        """
        Synthesise a single Frame Quality Score (0–100).

        Each sub-score is mapped to a 0–100 sub-range and weighted
        according to QUALITY_WEIGHT_* constants in config.py.

        Blur sub-score      : already 0–100 from BlurDetector.
        Brightness sub-score: how close to ideal mid-range (128).
        Contrast sub-score  : how close to ideal normal range.
        Noise sub-score     : inverse of normalised noise sigma.
        """
        # --- Brightness sub-score ---
        ideal_brightness = 128.0
        bright_dev = abs(brightness - ideal_brightness)
        # Max possible deviation = 128; map to 0–100 (100 = perfect)
        brightness_score = max(0.0, 100.0 - (bright_dev / 128.0) * 100.0)

        # --- Contrast sub-score ---
        # Ideal contrast std ≈ middle of [LOW, HIGH] threshold
        ideal_contrast = (config.CONTRAST_LOW_THRESHOLD + config.CONTRAST_HIGH_THRESHOLD) / 2.0
        contrast_dev   = abs(contrast - ideal_contrast)
        # Max reasonable deviation = ideal_contrast value itself
        contrast_score = max(0.0, 100.0 - (contrast_dev / (ideal_contrast + 1.0)) * 100.0)

        # --- Noise sub-score ---
        # noise_sigma=0 → 100; noise_sigma=threshold*2 → 0
        noise_score = max(0.0, 100.0 - (noise_sigma / (config.NOISE_THRESHOLD * 2.0)) * 100.0)

        # --- Weighted composite ---
        quality = (
            config.QUALITY_WEIGHT_BLUR       * blur_score
            + config.QUALITY_WEIGHT_BRIGHTNESS * brightness_score
            + config.QUALITY_WEIGHT_CONTRAST   * contrast_score
            + config.QUALITY_WEIGHT_NOISE      * noise_score
        )

        return float(np.clip(quality, 0.0, 100.0))
