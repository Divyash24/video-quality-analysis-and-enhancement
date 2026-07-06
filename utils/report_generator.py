"""
utils/report_generator.py
=========================
Report Generation Module.

Produces two types of outputs from the collected per-frame metrics:

1. CSV Report (quality_report.csv)
   - One row per processed frame.
   - Columns: Frame, Timestamp, MotionScore, BlurScore, QualityScore,
     Brightness, Contrast, NoiseSigma, BrightnessLabel, ContrastLabel,
     IsBlurry, IsNoisy, Enhancement.

2. Matplotlib Graphs (PNG files)
   - Motion vs Time
   - Blur vs Time
   - Quality vs Time
   - Each graph includes a rolling average overlay for trend clarity.

Author  : AI-Assisted Video Enhancement System
Version : 1.0.0
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend (no GUI window needed)
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from typing import List

import config


class ReportGenerator:
    """
    Generates CSV and graph reports from frame-level metric data.
    """

    # Column definition (order matters for CSV readability)
    COLUMNS = [
        "Frame",
        "Timestamp_s",
        "MotionScore",
        "DiffScore",
        "OpticalFlowScore",
        "FlowMagnitude",
        "BlurScore",
        "LaplacianVar",
        "Tenengrad",
        "Brenner",
        "Brightness",
        "BrightnessLabel",
        "Contrast",
        "ContrastLabel",
        "NoiseSigma",
        "IsBlurry",
        "IsNoisy",
        "QualityScore",
        "Enhancement",
        "Issues",
    ]

    def __init__(self) -> None:
        os.makedirs(config.OUTPUT_REPORTS_DIR, exist_ok=True)
        self._rows: List[dict] = []

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def add_frame_record(self, record: dict) -> None:
        """
        Append a per-frame metric record to the internal list.

        Parameters
        ----------
        record : dict
            Must contain all keys matching COLUMNS above.
        """
        self._rows.append(record)

    def generate_csv(self) -> str:
        """
        Write all collected records to a CSV file.

        Returns
        -------
        str : Absolute path to the saved CSV file.
        """
        if not self._rows:
            print("  [ReportGenerator] No data to write.")
            return ""

        df       = pd.DataFrame(self._rows, columns=self.COLUMNS)
        csv_path = os.path.join(config.OUTPUT_REPORTS_DIR, config.CSV_REPORT_NAME)
        df.to_csv(csv_path, index=False, float_format="%.3f")
        print(f"  [ReportGenerator] CSV saved → {csv_path}  ({len(df)} rows)")
        return csv_path

    def generate_graphs(self) -> List[str]:
        """
        Generate and save Motion, Blur, and Quality vs Time graphs.

        Returns
        -------
        list[str] : Paths to the three saved PNG files.
        """
        if not self._rows:
            print("  [ReportGenerator] No data for graphs.")
            return []

        df        = pd.DataFrame(self._rows, columns=self.COLUMNS)
        saved     = []

        saved.append(self._plot_metric(
            df,
            x_col      = "Timestamp_s",
            y_col      = "MotionScore",
            title      = "Motion Score vs Time",
            y_label    = "Motion Score (0–100)",
            color      = "#E74C3C",
            filename   = config.MOTION_GRAPH_NAME,
        ))

        saved.append(self._plot_metric(
            df,
            x_col      = "Timestamp_s",
            y_col      = "BlurScore",
            title      = "Blur Score vs Time  (higher = sharper)",
            y_label    = "Blur Score (0–100)",
            color      = "#3498DB",
            filename   = config.BLUR_GRAPH_NAME,
        ))

        saved.append(self._plot_metric(
            df,
            x_col      = "Timestamp_s",
            y_col      = "QualityScore",
            title      = "Frame Quality Score vs Time",
            y_label    = "Quality Score (0–100)",
            color      = "#2ECC71",
            filename   = config.QUALITY_GRAPH_NAME,
        ))

        return saved

    def get_summary_stats(self) -> dict:
        """
        Compute summary statistics over the collected data.

        Returns
        -------
        dict with average, min, and max for key metrics.
        """
        if not self._rows:
            return {}

        df = pd.DataFrame(self._rows, columns=self.COLUMNS)
        return {
            "total_frames"          : len(df),
            "avg_motion_score"      : round(df["MotionScore"].mean(),    2),
            "avg_blur_score"        : round(df["BlurScore"].mean(),      2),
            "avg_quality_score"     : round(df["QualityScore"].mean(),   2),
            "min_quality_score"     : round(df["QualityScore"].min(),    2),
            "max_quality_score"     : round(df["QualityScore"].max(),    2),
            "pct_blurry_frames"     : round(df["IsBlurry"].mean() * 100, 1),
            "pct_noisy_frames"      : round(df["IsNoisy"].mean() * 100,  1),
            "most_common_enhancement": (
                df["Enhancement"].mode()[0] if not df.empty else "None"
            ),
        }

    def reset(self) -> None:
        """Clear accumulated records (call between runs)."""
        self._rows = []

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _plot_metric(
        self,
        df       : "pd.DataFrame",
        x_col    : str,
        y_col    : str,
        title    : str,
        y_label  : str,
        color    : str,
        filename : str,
        window   : int = 30,
    ) -> str:
        """
        Create a styled time-series plot with rolling average overlay.

        Parameters
        ----------
        df       : DataFrame with metric data.
        x_col    : Column name for x-axis (time in seconds).
        y_col    : Column name for y-axis (metric).
        title    : Plot title.
        y_label  : Y-axis label.
        color    : Line colour (hex string).
        filename : Output PNG filename.
        window   : Rolling average window size (frames).

        Returns
        -------
        str : Path to saved PNG.
        """
        fig, ax = plt.subplots(figsize=(14, 5), facecolor="#1A1A2E")
        ax.set_facecolor("#16213E")

        x_vals    = df[x_col].values
        y_vals    = df[y_col].values
        roll_avg  = df[y_col].rolling(window=window, min_periods=1).mean().values

        # Raw metric – semi-transparent
        ax.plot(x_vals, y_vals, color=color, alpha=0.35, linewidth=0.8,
                label=f"{y_col} (raw)")

        # Rolling average – solid and prominent
        ax.plot(x_vals, roll_avg, color=color, linewidth=2.5,
                label=f"{window}-frame rolling avg")

        # Shaded area under rolling average
        ax.fill_between(x_vals, roll_avg, alpha=0.12, color=color)

        # --- Styling ---
        ax.set_title(title, color="white", fontsize=15, fontweight="bold", pad=14)
        ax.set_xlabel("Time (seconds)", color="#AAAAAA", fontsize=11)
        ax.set_ylabel(y_label,          color="#AAAAAA", fontsize=11)
        ax.set_ylim(0, 105)
        ax.tick_params(colors="#AAAAAA")
        ax.spines["bottom"].set_color("#555555")
        ax.spines["left"].set_color("#555555")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.15, color="#FFFFFF", linestyle="--")
        ax.legend(facecolor="#1A1A2E", edgecolor="#555555",
                  labelcolor="white", fontsize=10)

        # Add horizontal reference lines
        ax.axhline(y=75, color="#F0E68C", linestyle=":", linewidth=1,
                   alpha=0.6, label="75 (good)")
        ax.axhline(y=30, color="#FF6347", linestyle=":", linewidth=1,
                   alpha=0.6, label="30 (poor)")

        plt.tight_layout()
        save_path = os.path.join(config.OUTPUT_REPORTS_DIR, filename)
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)

        print(f"  [ReportGenerator] Graph saved → {save_path}")
        return save_path
