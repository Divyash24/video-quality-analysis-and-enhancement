"""
video_processor.py
==================
Core Video Processing Pipeline.

This module orchestrates the per-frame processing loop, coordinating
all detectors, the quality analyser, the adaptive enhancer, and the
frame selector.  It also handles video writing for the enhanced output.

Responsibilities
----------------
- Open video file or webcam capture.
- Iterate through frames with a progress display.
- Run the full analysis → enhancement pipeline per frame.
- Accumulate metrics and feed them to ReportGenerator.
- Write the enhanced video to disk (if requested).
- Launch the side-by-side comparison player.

Author  : AI-Assisted Video Enhancement System
Version : 1.0.0
"""

import os
import sys
import time
import cv2
import numpy as np
from typing import Optional, Tuple

import config
from utils.motion_detector  import MotionDetector
from utils.blur_detector    import BlurDetector
from utils.quality_analyzer import QualityAnalyzer
from utils.enhancement      import AdaptiveEnhancer
from utils.report_generator import ReportGenerator
from utils.frame_selector   import FrameSelector


class VideoProcessor:
    """
    Manages the complete per-frame video analysis and enhancement pipeline.

    Parameters
    ----------
    source       : str or int
        Path to a video file, or an integer webcam index.
    is_webcam    : bool
        True when the source is a live webcam.
    """

    def __init__(self, source, is_webcam: bool = False) -> None:
        self.source      = source
        self.is_webcam   = is_webcam

        # Initialise all processing components
        self.motion_detector  = MotionDetector()
        self.blur_detector    = BlurDetector()
        self.quality_analyzer = QualityAnalyzer()
        self.enhancer         = AdaptiveEnhancer()
        self.report_generator = ReportGenerator()
        self.frame_selector   = FrameSelector()

        # Runtime state
        self._cap           : Optional[cv2.VideoCapture] = None
        self._out           : Optional[cv2.VideoWriter]  = None
        self._total_frames  : int   = 0
        self._fps           : float = 30.0
        self._width         : int   = 0
        self._height        : int   = 0
        self._frames_cache  : list  = []   # (original, enhanced) pairs for comparison

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def process(self) -> bool:
        """
        Run the processing pipeline on the configured source.

        Returns
        -------
        bool : True if processing succeeded, False otherwise.
        """
        if not self._open_capture():
            return False

        self._print_source_info()

        # Reset component state for a fresh run
        self.motion_detector.reset()
        self.report_generator.reset()
        self.frame_selector.reset()

        print("\n  Processing frames… (press Q in any preview window to abort)\n")

        start_time    = time.time()
        frame_number  = 0
        abort         = False

        while True:
            ret, frame = self._cap.read()
            if not ret:
                break

            timestamp_s = frame_number / self._fps

            # ── Full analysis pipeline ──────────────────────────────
            motion_data  = self.motion_detector.detect(frame)
            blur_data    = self.blur_detector.detect(frame)
            quality_data = self.quality_analyzer.analyze(frame, blur_data["blur_score"])

            # Adaptive enhancement
            enhanced_frame, applied = self.enhancer.enhance(
                frame,
                quality_data["issues"],
                blur_data["blur_score"],
            )
            enhancement_label = " + ".join(applied)

            # Accumulate metric record
            record = self._build_record(
                frame_number    = frame_number,
                timestamp_s     = timestamp_s,
                motion_data     = motion_data,
                blur_data       = blur_data,
                quality_data    = quality_data,
                enhancement     = enhancement_label,
            )
            self.report_generator.add_frame_record(record)

            # Frame selection / saving
            self.frame_selector.process_frame(
                frame_number   = frame_number,
                original_frame = frame,
                enhanced_frame = enhanced_frame,
                quality_score  = quality_data["quality_score"],
                is_blurry      = blur_data["is_blurry"],
            )

            # Write to output video if writer is active
            if self._out is not None:
                self._out.write(enhanced_frame)

            # Cache for comparison player (memory-bound: store every 10th)
            if frame_number % 10 == 0 and len(self._frames_cache) < 500:
                self._frames_cache.append(
                    (frame.copy(), enhanced_frame.copy(), record)
                )

            # Console progress
            if frame_number % 50 == 0:
                elapsed  = time.time() - start_time
                proc_fps = (frame_number + 1) / elapsed if elapsed > 0 else 0
                self._print_progress(frame_number, record, proc_fps)

            frame_number += 1

        # ── Post-processing ─────────────────────────────────────────
        elapsed_total = time.time() - start_time
        self._cleanup_capture()

        print(f"\n  ✓ Processing complete: {frame_number} frames in {elapsed_total:.1f}s "
              f"({frame_number / elapsed_total:.1f} fps)\n")

        # Save best frames
        self.frame_selector.flush_best_frames()

        return True

    def write_enhanced_video(self) -> str:
        """
        Re-process the source writing every enhanced frame to an output file.

        Returns
        -------
        str : Path to the written video file.
        """
        os.makedirs(config.OUTPUT_VIDEO_DIR, exist_ok=True)
        output_path = os.path.join(config.OUTPUT_VIDEO_DIR, config.ENHANCED_VIDEO_NAME)

        if not self._open_capture():
            return ""

        fps    = self._fps
        w, h   = self._width, self._height
        fourcc = cv2.VideoWriter_fourcc(*config.VIDEO_FOURCC)
        out    = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        if not out.isOpened():
            print(f"  [ERROR] Could not open VideoWriter at {output_path}")
            self._cleanup_capture()
            return ""

        print(f"\n  Writing enhanced video → {output_path}")
        self.motion_detector.reset()

        frame_number = 0
        total        = self._total_frames or 1

        while True:
            ret, frame = self._cap.read()
            if not ret:
                break

            blur_data    = self.blur_detector.detect(frame)
            quality_data = self.quality_analyzer.analyze(frame, blur_data["blur_score"])
            enhanced, _  = self.enhancer.enhance(
                frame,
                quality_data["issues"],
                blur_data["blur_score"],
            )
            out.write(enhanced)

            if frame_number % 100 == 0:
                pct = int((frame_number / total) * 100)
                print(f"    {pct:3d}% ({frame_number}/{total} frames)", end="\r")

            frame_number += 1

        out.release()
        self._cleanup_capture()
        print(f"\n  ✓ Enhanced video saved → {output_path}")
        return output_path

    def generate_reports(self) -> None:
        """Generate CSV and matplotlib graph reports."""
        print("\n  Generating reports…")
        csv_path = self.report_generator.generate_csv()
        graphs   = self.report_generator.generate_graphs()

        stats = self.report_generator.get_summary_stats()
        frame_stats = self.frame_selector.get_stats()

        print("\n  ── Summary Statistics ──────────────────────────────────────")
        for key, val in stats.items():
            print(f"     {key:<30}: {val}")
        for key, val in frame_stats.items():
            print(f"     {key:<30}: {val}")
        print("  ────────────────────────────────────────────────────────────\n")

    def play_comparison(self, enhanced_video_path: Optional[str] = None) -> None:
        """
        Display a side-by-side comparison window with HUD overlay.

        If an enhanced_video_path is provided, opens both the original
        source and the enhanced video synchronously.  Otherwise falls
        back to the cached in-memory frame pairs.

        Parameters
        ----------
        enhanced_video_path : str or None
            Path to the enhanced output video.
        """
        if enhanced_video_path and os.path.isfile(enhanced_video_path):
            self._play_from_files(enhanced_video_path)
        elif self._frames_cache:
            self._play_from_cache()
        else:
            print("  [Player] No frames available for comparison.")

    # ------------------------------------------------------------------
    # Private helpers – capture management
    # ------------------------------------------------------------------

    def _open_capture(self) -> bool:
        """Open the video capture handle."""
        if self.is_webcam:
            self._cap = cv2.VideoCapture(int(self.source))
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.WEBCAM_WIDTH)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.WEBCAM_HEIGHT)
            self._total_frames = 0
        else:
            self._cap = cv2.VideoCapture(self.source)
            self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not self._cap.isOpened():
            print(f"  [ERROR] Unable to open source: {self.source}")
            return False

        self._fps    = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._width  = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return True

    def _cleanup_capture(self) -> None:
        """Release the capture handle."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # ------------------------------------------------------------------
    # Private helpers – data
    # ------------------------------------------------------------------

    @staticmethod
    def _build_record(
        frame_number : int,
        timestamp_s  : float,
        motion_data  : dict,
        blur_data    : dict,
        quality_data : dict,
        enhancement  : str,
    ) -> dict:
        """Construct a flat record dict for the ReportGenerator."""
        return {
            "Frame"            : frame_number,
            "Timestamp_s"      : round(timestamp_s, 3),
            "MotionScore"      : round(motion_data["motion_score"],        2),
            "DiffScore"        : round(motion_data["diff_score"],          2),
            "OpticalFlowScore" : round(motion_data["optical_flow_score"],  2),
            "FlowMagnitude"    : round(motion_data["flow_magnitude"],       3),
            "BlurScore"        : round(blur_data["blur_score"],            2),
            "LaplacianVar"     : round(blur_data["laplacian_var"],         2),
            "Tenengrad"        : round(blur_data["tenengrad"],             2),
            "Brenner"          : round(blur_data["brenner"],               2),
            "Brightness"       : round(quality_data["brightness"],         2),
            "BrightnessLabel"  : quality_data["brightness_label"],
            "Contrast"         : round(quality_data["contrast"],           2),
            "ContrastLabel"    : quality_data["contrast_label"],
            "NoiseSigma"       : round(quality_data["noise_sigma"],        3),
            "IsBlurry"         : int(blur_data["is_blurry"]),
            "IsNoisy"          : int(quality_data["is_noisy"]),
            "QualityScore"     : round(quality_data["quality_score"],      2),
            "Enhancement"      : enhancement,
            "Issues"           : "|".join(quality_data["issues"]) if quality_data["issues"] else "None",
        }

    # ------------------------------------------------------------------
    # Private helpers – display
    # ------------------------------------------------------------------

    def _print_source_info(self) -> None:
        """Print capture source information to console."""
        source_name = "Webcam" if self.is_webcam else os.path.basename(str(self.source))
        print(f"\n  Source    : {source_name}")
        print(f"  FPS       : {self._fps:.2f}")
        print(f"  Resolution: {self._width} × {self._height}")
        if self._total_frames:
            duration = self._total_frames / self._fps
            print(f"  Frames    : {self._total_frames}  ({duration:.1f}s)")

    @staticmethod
    def _print_progress(frame_number: int, record: dict, proc_fps: float) -> None:
        """Print a compact one-line progress update."""
        print(
            f"  Frame {frame_number:6d} | "
            f"Q:{record['QualityScore']:5.1f} | "
            f"Blur:{record['BlurScore']:5.1f} | "
            f"Motion:{record['MotionScore']:5.1f} | "
            f"Brightness:{record['Brightness']:5.1f} | "
            f"Enhancement: {record['Enhancement']:<30} | "
            f"Proc:{proc_fps:.1f} fps"
        )

    # ------------------------------------------------------------------
    # Comparison player implementations
    # ------------------------------------------------------------------

    def _play_from_files(self, enhanced_path: str) -> None:
        """
        Side-by-side comparison from two video files.

        Opens the original source and the enhanced video in sync and
        displays them in one OpenCV window with a HUD overlay.
        """
        cap_orig = cv2.VideoCapture(self.source if not self.is_webcam else self.source)
        cap_enh  = cv2.VideoCapture(enhanced_path)

        if not cap_orig.isOpened() or not cap_enh.isOpened():
            print("  [Player] Could not open one or both video files.")
            cap_orig.release()
            cap_enh.release()
            return

        fps    = cap_orig.get(cv2.CAP_PROP_FPS) or 30.0
        delay  = max(1, int(1000 / fps))
        f_num  = 0

        # Load metric records for HUD
        records = self.report_generator._rows

        print("\n  [Player] Playing side-by-side comparison  (press Q to quit)\n")
        window_name = "AI Video Enhancer  |  Original ◀  ▶  Enhanced"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        while True:
            ret_o, orig = cap_orig.read()
            ret_e, enh  = cap_enh.read()
            if not ret_o or not ret_e:
                break

            # Resize both panels to configured size
            orig_r = cv2.resize(orig, (config.PLAYER_PANEL_WIDTH, config.PLAYER_PANEL_HEIGHT))
            enh_r  = cv2.resize(enh,  (config.PLAYER_PANEL_WIDTH, config.PLAYER_PANEL_HEIGHT))

            # Draw motion contours on original panel (from cached data)
            rec = records[min(f_num, len(records) - 1)] if records else {}

            # Add HUD overlays
            orig_r = self._draw_hud(orig_r, rec, f_num, fps, "ORIGINAL")
            enh_r  = self._draw_hud(enh_r,  rec, f_num, fps, "ENHANCED")

            # Separator line
            sep = np.zeros((config.PLAYER_PANEL_HEIGHT, 4, 3), dtype=np.uint8)
            sep[:] = (0, 200, 100)

            combined = np.hstack([orig_r, sep, enh_r])
            cv2.imshow(window_name, combined)

            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q") or key == 27:
                break

            f_num += 1

        cap_orig.release()
        cap_enh.release()
        cv2.destroyAllWindows()

    def _play_from_cache(self) -> None:
        """
        Side-by-side comparison from in-memory cached frame pairs.

        Used when no enhanced video file is available on disk.
        """
        if not self._frames_cache:
            print("  [Player] No cached frames available.")
            return

        fps    = self._fps
        delay  = max(1, int(1000 / fps))

        window_name = "AI Video Enhancer  |  Original ◀  ▶  Enhanced"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        print("\n  [Player] Playing from cache  (press Q to quit, ← → to navigate)\n")

        idx = 0
        while True:
            orig, enh, rec = self._frames_cache[idx]

            orig_r = cv2.resize(orig, (config.PLAYER_PANEL_WIDTH, config.PLAYER_PANEL_HEIGHT))
            enh_r  = cv2.resize(enh,  (config.PLAYER_PANEL_WIDTH, config.PLAYER_PANEL_HEIGHT))

            orig_r = self._draw_hud(orig_r, rec, rec.get("Frame", idx), fps, "ORIGINAL")
            enh_r  = self._draw_hud(enh_r,  rec, rec.get("Frame", idx), fps, "ENHANCED")

            sep = np.zeros((config.PLAYER_PANEL_HEIGHT, 4, 3), dtype=np.uint8)
            sep[:] = (0, 200, 100)

            combined = np.hstack([orig_r, sep, enh_r])
            cv2.imshow(window_name, combined)

            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == 83 or key == ord("d"):   # right arrow or D → next
                idx = min(idx + 1, len(self._frames_cache) - 1)
            elif key == 81 or key == ord("a"):   # left arrow or A → prev
                idx = max(idx - 1, 0)
            else:
                idx = (idx + 1) % len(self._frames_cache)

        cv2.destroyAllWindows()

    @staticmethod
    def _draw_hud(
        panel      : np.ndarray,
        record     : dict,
        frame_num  : int,
        fps        : float,
        label      : str,
    ) -> np.ndarray:
        """
        Draw a semi-transparent HUD overlay on a display panel.

        Displays: Frame Number, Motion Score, Blur Score, Quality Score,
        Brightness, Contrast, Enhancement, FPS.
        """
        overlay  = panel.copy()
        h, w     = panel.shape[:2]

        # Background bar for readability
        cv2.rectangle(overlay, (0, 0), (w, 130), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, panel, 0.45, 0, panel)

        font  = cv2.FONT_HERSHEY_SIMPLEX
        fc    = config.HUD_TEXT_COLOR
        sc    = config.HUD_FONT_SCALE
        th    = config.HUD_THICKNESS
        lh    = 22     # line height (pixels)

        lines = [
            f"[{label}]  Frame: {frame_num}",
            f"Motion:     {record.get('MotionScore', 0):.1f}",
            f"Blur:       {record.get('BlurScore', 0):.1f}  {'[BLURRY]' if record.get('IsBlurry') else ''}",
            f"Quality:    {record.get('QualityScore', 0):.1f}",
            f"Brightness: {record.get('Brightness', 0):.1f}  ({record.get('BrightnessLabel', '')})",
            f"Contrast:   {record.get('Contrast', 0):.1f}  ({record.get('ContrastLabel', '')})",
            f"Enhance:    {record.get('Enhancement', 'N/A')}",
        ]

        for i, line in enumerate(lines):
            y = 18 + i * lh
            # Shadow
            cv2.putText(panel, line, (9, y + 1), font, sc, (0, 0, 0), th + 1, cv2.LINE_AA)
            # Text
            cv2.putText(panel, line, (8, y),     font, sc, fc,         th,     cv2.LINE_AA)

        # FPS at bottom-right corner
        fps_text = f"FPS: {fps:.1f}"
        tw, _    = cv2.getTextSize(fps_text, font, sc, th)[0]
        cv2.putText(panel, fps_text, (w - tw - 10, h - 10), font, sc, fc, th, cv2.LINE_AA)

        return panel
