"""Command-line entry point for the DOTA2bot prototype."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mss

from dota_ai.capture import ScreenCapture
from dota_ai.collector import record_screen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DOTA2bot screen capture prototype (observation only)."
    )
    parser.add_argument(
        "--monitor",
        type=int,
        default=1,
        help="1-based monitor index (default: 1).",
    )
    parser.add_argument(
        "--list-monitors",
        action="store_true",
        help="Print connected monitors and exit.",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Record full-screen PNG frames for dataset creation.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Recording rate from 0.1 to 10 frames per second (default: 1).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/raw"),
        help="Root directory for recording sessions (default: datasets/raw).",
    )
    return parser.parse_args()


def list_monitors() -> None:
    with mss.mss() as sct:
        for index, monitor in enumerate(sct.monitors[1:], start=1):
            print(
                f"{index}: {monitor['width']}x{monitor['height']} "
                f"at ({monitor['left']}, {monitor['top']})"
            )


def preview(monitor_index: int) -> int:
    output_dir = Path("screenshots")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        with ScreenCapture(monitor_index) as capture:
            print("DOTA2bot screen preview started. Press 'q' to quit, 's' to save.")
            print(f"Monitor: {capture.monitor_info}")

            while True:
                frame = capture.grab()
                cv2.imshow("DOTA2bot - screen preview", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break
                if key == ord("s"):
                    filename = output_dir / "capture.png"
                    if cv2.imwrite(str(filename), frame):
                        print(f"Saved screenshot: {filename.resolve()}")
                    else:
                        print("Could not save screenshot.")

    except (ValueError, OSError) as exc:
        print(f"Screen capture error: {exc}")
        return 1
    finally:
        cv2.destroyAllWindows()

    return 0


def main() -> int:
    args = parse_args()

    if args.list_monitors:
        list_monitors()
        return 0

    try:
        if args.record:
            record_screen(args.monitor, args.fps, args.output)
            return 0
        return preview(args.monitor)
    except (ValueError, OSError) as exc:
        print(f"Screen capture error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
