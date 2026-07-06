"""
utils/blur_detector.py
======================
Multi-metric Blur Detection Module.

Three independent blur metrics are computed and combined into a single
normalised Blur Score (0–100, where 100 = perfectly sharp).

Metrics
-------
1. Variance of Laplacian
   - Applies a Laplacian filter and computes the variance of the result.
   - Sharp images have high variance; blurry ones have low variance.
   - Reference: Pertuz et al. (2013) – widely used in surveillance literature.

2. Tenengrad
   - Uses Sobel operators (Gx, Gy) to compute gradient magnitude.
   - Score = mean(Gx² + Gy²) for pixels above a gradient threshold.
   - More robust than Laplacian for images with uneven illumination.

3. Brenner Gradient
   - Score = sum of (I(x+2) - I(x))² for all pixel pairs.
   - Fast to compute; useful for detecting mild blurring.

All raw values are normalised using empirically determined ceiling values
(defined in config.py) and then blended with configurable weights.

Author  : AI-Assisted Video Enhancement System
Version : 1.0.0
"""

import cv2
import numpy as np

import config


class BlurDetector:
    """
    Computes a composite Blur Score for a given frame.

    A high Blur Score (→ 100) indicates a SHARP frame.
    A low  Blur Score (→ 0)   indicates a BLURRY frame.
    """

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> dict:
        """
        Compute blur metrics for a single frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR frame from the video source.

        Returns
        -------
        dict with keys:
            blur_score       (float, 0–100 – higher is sharper)
            laplacian_var    (float – raw variance of Laplacian)
            tenengrad        (float – raw Tenengrad score)
            brenner          (float – raw Brenner gradient)
            is_blurry        (bool  – True if blur_score < threshold)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        lap_var   = self._laplacian_variance(gray)
        tenengrad = self._tenengrad(gray)
        brenner   = self._brenner(gray)

        # Normalise each metric to [0, 100]
        lap_norm = min(100.0, (lap_var   / config.BLUR_LAPLACIAN_MAX) * 100.0)
        ten_norm = min(100.0, (tenengrad / config.BLUR_TENENGRAD_MAX)  * 100.0)
        bre_norm = min(100.0, (brenner   / config.BLUR_BRENNER_MAX)    * 100.0)

        # Weighted combination
        blur_score = (
            config.BLUR_WEIGHT_LAPLACIAN * lap_norm
            + config.BLUR_WEIGHT_TENENGRAD * ten_norm
            + config.BLUR_WEIGHT_BRENNER   * bre_norm
        )

        blur_score = float(np.clip(blur_score, 0.0, 100.0))

        return {
            "blur_score"    : blur_score,
            "laplacian_var" : float(lap_var),
            "tenengrad"     : float(tenengrad),
            "brenner"       : float(brenner),
            "is_blurry"     : blur_score < config.BLURRY_FRAME_SCORE_THRESHOLD,
        }

    # ------------------------------------------------------------------
    # Private metric implementations
    # ------------------------------------------------------------------

    @staticmethod
    def _laplacian_variance(gray: np.ndarray) -> float:
        """
        Variance of Laplacian.

        Applies the discrete Laplacian kernel to the greyscale image and
        returns the variance of the resulting pixel values.

        A large variance indicates a sharp image with many strong edges.
        """
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(laplacian.var())

    @staticmethod
    def _tenengrad(gray: np.ndarray) -> float:
        """
        Tenengrad focus measure.

        Computes Sobel gradients in x and y directions, then returns the
        mean of the squared gradient magnitude across the entire image.

        More resistant to noise than the Laplacian variance.
        """
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude_sq = gx ** 2 + gy ** 2
        return float(np.mean(gradient_magnitude_sq))

    @staticmethod
    def _brenner(gray: np.ndarray) -> float:
        """
        Brenner gradient focus measure.

        For each pixel, computes the squared difference between the pixel
        two positions to the right.  Summed over all valid positions.

        Efficient for real-time use; sensitive to directional blur.
        """
        # Shift image two pixels to the right
        shifted = np.roll(gray.astype(np.float64), -2, axis=1)
        diff    = (shifted - gray.astype(np.float64)) ** 2

        # Exclude the wrap-around columns introduced by np.roll
        valid_diff = diff[:, :-2]

        # Normalise by image size to make the score resolution-invariant
        return float(np.sum(valid_diff) / (gray.shape[0] * gray.shape[1]))
