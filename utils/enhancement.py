"""
utils/enhancement.py
====================
Adaptive Enhancement Engine.

Rather than applying a fixed pipeline to every frame, this module
inspects the per-frame quality analysis results and selects the most
appropriate combination of enhancement techniques.

Decision Logic
--------------
Priority order for enhancement decisions:

1.  NOISY  → Fast Non-Local Means Denoising  (applied first to prevent
             noise amplification by later sharpening)
2.  DARK   → Gamma Correction (gamma > 1)
3.  BRIGHT → Gamma Correction (gamma < 1)
4.  LOW CONTRAST → CLAHE on luminance channel
5.  BLURRY → Unsharp Masking (sharpening)

Multiple enhancements can be combined within one frame if multiple
issues are detected.  The applied enhancement labels are recorded and
returned alongside the enhanced frame for downstream logging.

Author  : AI-Assisted Video Enhancement System
Version : 1.0.0
"""

import cv2
import numpy as np
from typing import List, Tuple

import config


class AdaptiveEnhancer:
    """
    Applies adaptive enhancements to a frame based on detected quality issues.
    """

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def enhance(
        self,
        frame     : np.ndarray,
        issues    : List[str],
        blur_score: float,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Apply adaptive enhancement to a frame based on its quality issues.

        Parameters
        ----------
        frame      : np.ndarray
            Original BGR frame.
        issues     : list[str]
            List of quality issues detected by QualityAnalyzer
            (e.g. ["Dark Frame", "Low Contrast", "Noisy"]).
        blur_score : float
            Blur score (0–100) for sharpening threshold decision.

        Returns
        -------
        enhanced_frame     : np.ndarray
            The enhanced BGR frame.
        applied_enhancements : list[str]
            Human-readable list of applied enhancement names.
        """
        enhanced            = frame.copy()
        applied_enhancements: List[str] = []

        # --- Step 1: Denoise first (reduces noise before amplification) ---
        if "Noisy" in issues:
            enhanced = self._denoise(enhanced)
            applied_enhancements.append("Denoising")

        # --- Step 2: Exposure correction ---
        if "Dark Frame" in issues:
            enhanced = self._gamma_correct(enhanced, config.GAMMA_DARK_VALUE)
            applied_enhancements.append("Gamma Brightening")
        elif "Over-exposed" in issues:
            enhanced = self._gamma_correct(enhanced, config.GAMMA_BRIGHT_VALUE)
            applied_enhancements.append("Gamma Darkening")

        # --- Step 3: Contrast enhancement ---
        if "Low Contrast" in issues:
            enhanced = self._clahe(enhanced)
            applied_enhancements.append("CLAHE")

        # --- Step 4: Sharpening (blur correction) ---
        if "Blurry" in issues or blur_score < config.BLURRY_FRAME_SCORE_THRESHOLD:
            enhanced = self._unsharp_mask(enhanced)
            applied_enhancements.append("Unsharp Mask")

        # If no issues were detected, return the frame unchanged
        if not applied_enhancements:
            applied_enhancements.append("None")

        return enhanced, applied_enhancements

    # ------------------------------------------------------------------
    # Individual enhancement methods
    # ------------------------------------------------------------------

    @staticmethod
    def _denoise(frame: np.ndarray) -> np.ndarray:
        """
        Apply Fast Non-Local Means denoising to a colour frame.

        Uses a non-local patch-based approach that preserves edges much
        better than simple Gaussian smoothing.  Suitable for real-time
        CPU use at moderate strength.
        """
        return cv2.fastNlMeansDenoisingColored(
            frame,
            None,
            h           = config.DENOISE_H,
            hColor      = config.DENOISE_H,
            templateWindowSize = config.DENOISE_TEMPLATE,
            searchWindowSize   = config.DENOISE_SEARCH,
        )

    @staticmethod
    def _gamma_correct(frame: np.ndarray, gamma: float) -> np.ndarray:
        """
        Apply power-law gamma correction.

        Formula: output = (input / 255)^(1/gamma) * 255

        gamma > 1 → brightens dark frames
        gamma < 1 → darkens over-exposed frames

        Uses a pre-built Look-Up Table (LUT) for efficiency.
        """
        inv_gamma = 1.0 / gamma
        lut       = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
            dtype=np.uint8,
        )
        return cv2.LUT(frame, lut)

    @staticmethod
    def _clahe(frame: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalisation)
        to the luminance channel of the frame.

        Process:
        1. Convert BGR → LAB colour space.
        2. Apply CLAHE to the L (lightness) channel only.
        3. Merge enhanced L with original A and B channels.
        4. Convert back to BGR.

        Operating on the L channel avoids colour distortion that would
        result from equalising all three BGR channels independently.
        """
        lab   = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe     = cv2.createCLAHE(
            clipLimit   = config.CLAHE_CLIP_LIMIT,
            tileGridSize= config.CLAHE_TILE_GRID,
        )
        l_enhanced = clahe.apply(l)

        lab_enhanced = cv2.merge([l_enhanced, a, b])
        return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    @staticmethod
    def _unsharp_mask(frame: np.ndarray) -> np.ndarray:
        """
        Sharpen a frame using the Unsharp Masking technique.

        Algorithm:
        1. Gaussian blur the original frame to create a smoothed version.
        2. Subtract a fraction of the blur from the original:
               sharp = alpha * original + beta * blurred
           where alpha > 1 and beta < 0 (net result > original sharpness).
        3. Clip to valid uint8 range.

        This is equivalent to adding a scaled high-frequency residual to
        the original, which emphasises edges and fine detail.
        """
        blurred = cv2.GaussianBlur(
            frame,
            config.SHARPEN_KERNEL_SIZE,
            config.SHARPEN_SIGMA,
        )
        sharpened = cv2.addWeighted(
            frame,
            config.SHARPEN_ALPHA,
            blurred,
            config.SHARPEN_BETA,
            0,
        )
        return np.clip(sharpened, 0, 255).astype(np.uint8)
