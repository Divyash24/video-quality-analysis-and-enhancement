"""
main.py
=======
AI-Assisted Video Quality Analysis and Adaptive Enhancement System
for Surveillance Applications.

Entry Point - Interactive CLI Menu OR command-line argument mode.

Usage - Interactive
-------------------
    python main.py

Usage - Non-interactive (direct arguments)
------------------------------------------
    python main.py --source "C:\path\to\video.mp4"
    python main.py --webcam
    python main.py --source "video.mp4" --no-video --no-player

Arguments
---------
    --source PATH     Path to input video file.
    --webcam          Use the default webcam as input.
    --no-video        Skip enhanced video generation.
    --no-player       Skip the comparison player.

The menu will guide the user through:
  1. Choosing an input source (Video File or Webcam).
  2. Running the full analysis and enhancement pipeline.
  3. Optionally generating an enhanced output video.
  4. Viewing the side-by-side comparison player.
  5. Generating CSV reports and matplotlib graphs.

Author  : AI-Assisted Video Enhancement System
Version : 1.0.0
Python  : 3.8+
"""

import os
import sys
import time
import argparse

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so all imports resolve correctly
# when the script is run from any working directory.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import config
from video_processor import VideoProcessor


# ---------------------------------------------------------------------------
# ANSI colour codes for a polished terminal UI
# ---------------------------------------------------------------------------
class _C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    CYAN    = "\033[96m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    RED     = "\033[91m"
    MAGENTA = "\033[95m"
    GREY    = "\033[90m"
    WHITE   = "\033[97m"


# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

BANNER = f"""
{_C.CYAN}{_C.BOLD}
+--------------------------------------------------------------------------+
|                                                                          |
|   AI-Assisted Video Quality Analysis & Adaptive Enhancement System       |
|   Surveillance Application  |  CPU-Only  |  v1.0.0                      |
|                                                                          |
|   Metrics : Motion  Blur  Brightness  Contrast  Noise                   |
|   Enhance : CLAHE  Gamma  Sharpen  Denoise  (Adaptive)                  |
|   Output  : Enhanced Video  Frames  CSV  Graphs                         |
|                                                                          |
+--------------------------------------------------------------------------+
{_C.RESET}"""


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _print_section(title: str) -> None:
    """Print a styled section divider."""
    width = 74
    print(f"\n{_C.CYAN}{'-' * width}{_C.RESET}")
    print(f"{_C.BOLD}{_C.WHITE}  {title}{_C.RESET}")
    print(f"{_C.CYAN}{'-' * width}{_C.RESET}\n")


def _prompt(msg: str, valid_options=None, default: str = "") -> str:
    """
    Display a styled prompt and return stripped user input.

    Parameters
    ----------
    msg           : Prompt message to display.
    valid_options : Optional list/set of acceptable responses (lowercase).
    default       : Default value if user presses Enter.
    """
    while True:
        suffix = f"  [{'/'.join(valid_options)}]" if valid_options else ""
        if default:
            suffix += f"  (default: {default})"
        raw = input(f"{_C.GREEN}  > {_C.RESET}{msg}{suffix}: ").strip()

        if not raw and default:
            return default.lower()

        raw_lower = raw.lower()

        if valid_options is None:
            return raw
        if raw_lower in valid_options:
            return raw_lower

        print(f"{_C.RED}  Invalid input. Please choose from: {valid_options}{_C.RESET}")


def _ensure_output_dirs() -> None:
    """Create all configured output directories if they don't exist."""
    dirs = [
        config.OUTPUT_VIDEO_DIR,
        config.OUTPUT_FRAMES_DIR,
        config.OUTPUT_REPORTS_DIR,
        config.BEST_FRAMES_DIR,
        config.BLURRED_FRAMES_DIR,
        config.ENHANCED_FRAMES_DIR,
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------------------
# Argument Parser
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    """
    Parse optional command-line arguments.

    When no arguments are given the app falls back to interactive menus.
    """
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="AI-Assisted Video Quality Analysis & Adaptive Enhancement System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--source", "-s",
        type=str,
        default=None,
        metavar="PATH",
        help="Full path to the input video file.",
    )
    group.add_argument(
        "--webcam", "-w",
        action="store_true",
        help="Use the default webcam (index 0) as input.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        default=False,
        help="Skip enhanced video file generation.",
    )
    parser.add_argument(
        "--no-player",
        action="store_true",
        default=False,
        help="Skip the side-by-side comparison player.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Menu steps
# ---------------------------------------------------------------------------

def _choose_source() -> tuple:
    """
    Present the source-selection menu and return (source, is_webcam).

    Returns
    -------
    (source, is_webcam) : (str | int, bool)
    """
    _print_section("Step 1 - Select Input Source")
    print(f"  {_C.YELLOW}[1]{_C.RESET}  Video File (MP4, AVI, MKV, MOV ...)")
    print(f"  {_C.YELLOW}[2]{_C.RESET}  Live Webcam")
    print()

    choice = _prompt("Enter choice", valid_options={"1", "2"})

    if choice == "1":
        # Video file path
        while True:
            path = _prompt("Enter full path to video file").strip('"').strip("'")
            if os.path.isfile(path):
                print(f"\n  {_C.GREEN}[OK]{_C.RESET} Video file found: {path}\n")
                return path, False
            else:
                print(f"\n  {_C.RED}[ERR] File not found: {path}{_C.RESET}")
                print(f"  Please enter a valid path.\n")
    else:
        # Webcam
        cam_idx_str = _prompt(
            "Enter webcam index",
            default=str(config.WEBCAM_INDEX),
        )
        try:
            cam_idx = int(cam_idx_str)
        except ValueError:
            cam_idx = config.WEBCAM_INDEX

        print(f"\n  {_C.GREEN}[OK]{_C.RESET} Using webcam index {cam_idx}\n")
        return cam_idx, True


def _run_processing(processor: VideoProcessor) -> bool:
    """
    Run the analysis pipeline and return True on success.
    """
    _print_section("Step 2 - Running Analysis Pipeline")
    print(f"  {_C.GREY}Metrics: Motion | Blur (Laplacian + Tenengrad + Brenner) |")
    print(f"           Brightness | Contrast | Noise Estimation{_C.RESET}\n")

    success = processor.process()
    return success


def _ask_generate_enhanced_video(processor: VideoProcessor) -> str:
    """
    Prompt the user to optionally generate an enhanced output video.

    Returns
    -------
    str : Path to the generated video, or "" if skipped.
    """
    _print_section("Step 3 - Generate Enhanced Video?")
    print(f"  The enhanced video will be saved to:")
    enhanced_path = os.path.join(
        config.OUTPUT_VIDEO_DIR, config.ENHANCED_VIDEO_NAME
    )
    print(f"  {_C.YELLOW}{enhanced_path}{_C.RESET}\n")
    print(f"  {_C.GREY}(This re-processes the source for full-frame writing){_C.RESET}\n")

    choice = _prompt("Generate enhanced video?", valid_options={"y", "n"}, default="y")

    if choice == "y":
        print()
        result_path = processor.write_enhanced_video()
        return result_path

    return ""


def _run_comparison_player(processor: VideoProcessor, enhanced_path: str) -> None:
    """Launch the side-by-side comparison player."""
    _print_section("Step 4 - Side-by-Side Comparison Player")
    print(f"  Controls: {_C.YELLOW}Q / ESC{_C.RESET} -> Quit")
    if not enhanced_path:
        print(f"  {_C.GREY}(Playing from in-memory frame cache){_C.RESET}")
    print()

    choice = _prompt("Open comparison player?", valid_options={"y", "n"}, default="y")
    if choice == "y":
        processor.play_comparison(enhanced_path or None)


def _generate_reports(processor: VideoProcessor) -> None:
    """Generate CSV and graph reports."""
    _print_section("Step 5 - Generating Reports")
    processor.generate_reports()

    report_dir = os.path.abspath(config.OUTPUT_REPORTS_DIR)
    print(f"\n  {_C.GREEN}[OK]{_C.RESET} All reports saved -> {report_dir}\n")


def _print_output_summary(enhanced_path: str) -> None:
    """Print a final summary of all generated outputs."""
    _print_section("Output Summary")

    def _dir_contents(path: str) -> str:
        if not os.path.isdir(path):
            return "(empty)"
        files = os.listdir(path)
        if not files:
            return "(empty)"
        return f"{len(files)} file(s)"

    print(f"  {_C.BOLD}Location                          Contents{_C.RESET}")
    print(f"  {'-'*66}")
    rows = [
        (config.OUTPUT_VIDEO_DIR,   "Enhanced video"),
        (config.BEST_FRAMES_DIR,    "Best-quality frames"),
        (config.BLURRED_FRAMES_DIR, "Blurred frames"),
        (config.ENHANCED_FRAMES_DIR,"Enhanced sample frames"),
        (config.OUTPUT_REPORTS_DIR, "CSV + graphs"),
    ]
    for directory, desc in rows:
        contents = _dir_contents(directory)
        abs_dir  = os.path.abspath(directory)
        print(f"  {desc:<32} {abs_dir}")
        print(f"  {'':<32}  -> {_C.GREY}{contents}{_C.RESET}")

    if enhanced_path and os.path.isfile(enhanced_path):
        size_mb = os.path.getsize(enhanced_path) / (1024 * 1024)
        print(f"\n  {_C.GREEN}Enhanced video: {enhanced_path}  ({size_mb:.1f} MB){_C.RESET}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Main orchestration function.

    Workflow
    --------
    1. Parse CLI args (or fall back to interactive menu).
    2. Choose input source.
    3. Run analysis + enhancement pipeline.
    4. Optionally write enhanced video.
    5. Open side-by-side comparison player.
    6. Generate CSV and graph reports.
    7. Print output summary.
    """
    # Enable ANSI colour codes on Windows (VT100 mode)
    if sys.platform == "win32":
        os.system("")   # activates VT100 escape codes in Windows console

    print(BANNER)
    _ensure_output_dirs()

    args = _parse_args()

    try:
        # --- Determine source from args or interactive menu ---
        if args.source:
            # Non-interactive: video file supplied via --source
            source    = args.source.strip('"').strip("'")
            is_webcam = False
            if not os.path.isfile(source):
                print(f"\n  {_C.RED}[ERR] File not found: {source}{_C.RESET}\n")
                sys.exit(1)
            print(f"  {_C.GREEN}[OK]{_C.RESET} Video file: {source}\n")
        elif args.webcam:
            # Non-interactive: webcam
            source    = config.WEBCAM_INDEX
            is_webcam = True
            print(f"  {_C.GREEN}[OK]{_C.RESET} Using webcam index {source}\n")
        else:
            # Fully interactive menu
            source, is_webcam = _choose_source()

        # --- Initialise processor ---
        processor = VideoProcessor(source=source, is_webcam=is_webcam)

        # --- Step 2: Analysis pipeline ---
        success = _run_processing(processor)
        if not success:
            print(f"\n{_C.RED}  [ERR] Processing failed. Please check the source and try again.{_C.RESET}\n")
            sys.exit(1)

        # --- Step 3: Enhanced video generation ---
        enhanced_path = ""
        non_interactive = bool(args.source or args.webcam)
        if not is_webcam:
            if non_interactive:
                # CLI mode: auto-generate unless --no-video was passed
                if args.no_video:
                    print("  [Skipped] Enhanced video generation (--no-video).")
                else:
                    print("\n  Auto-generating enhanced video (use --no-video to skip)...")
                    enhanced_path = processor.write_enhanced_video()
            else:
                # Interactive mode: ask the user
                enhanced_path = _ask_generate_enhanced_video(processor)

        # --- Step 4: Comparison player ---
        if not is_webcam:
            if non_interactive:
                # CLI mode: auto-open player unless --no-player was passed
                if args.no_player:
                    print("  [Skipped] Comparison player (--no-player).")
                else:
                    processor.play_comparison(enhanced_path or None)
            else:
                # Interactive mode: ask the user
                _run_comparison_player(processor, enhanced_path)

        # --- Step 5: Reports ---
        _generate_reports(processor)

        # --- Final summary ---
        _print_output_summary(enhanced_path)

        print(f"\n{_C.CYAN}{_C.BOLD}  [DONE] Session complete. Thank you for using the AI Video Enhancer!{_C.RESET}\n")

    except KeyboardInterrupt:
        print(f"\n\n{_C.YELLOW}  Session interrupted by user.{_C.RESET}\n")
        sys.exit(0)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"\n{_C.RED}  Unexpected error: {exc}{_C.RESET}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
