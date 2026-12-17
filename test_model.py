"""Observe-only YOLO test on Dota 2 screenshots or a live monitor.

This script only captures and displays frames. It never sends keyboard or mouse input.
Run from the repository root:
    python test_model.py --source screen
    python test_model.py --source path/to/screenshot.png
Press q in the preview window to quit.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Observe-only Dota 2 YOLO test.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("runs/detect/dota2_baseline/weights/best.pt"),
        help="Path to trained YOLO weights (best.pt).",
    )
    parser.add_argument(
        "--source",
        default="screen",
        help="'screen' for live MSS capture, or a path to an image.",
    )
    parser.add_argument("--monitor", type=int, default=1, help="MSS monitor index.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--device", default="0", help="CUDA index or 'cpu'.")
    parser.add_argument("--save", action="store_true", help="Save annotated frames.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model.is_file():
        print(f"Model weights not found: {args.model}", file=sys.stderr)
        print(
            "Train the model first, or pass --model /path/to/best.pt.",
            file=sys.stderr,
        )
        return 2

    try:
        from ultralytics import YOLO
    except ImportError:
        print("Install dependencies: python -m pip install ultralytics mss opencv-python")
        return 2

    model = YOLO(str(args.model))
    print(f"Loaded model: {args.model}")
    print("OBSERVE ONLY: no mouse or keyboard control is performed.")
    print("Press q in the preview window to quit.")

    if args.source != "screen":
        image_path = Path(args.source)
        frame = cv2.imread(str(image_path))
        if frame is None:
            print(f"Could not read image: {image_path}", file=sys.stderr)
            return 2
        result = model.predict(
            source=frame,
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
            verbose=False,
        )[0]
        preview = result.plot()
        cv2.imshow("Dota 2 YOLO - OBSERVE ONLY", preview)
        if args.save:
            out = Path("runs/detect/observe_only")
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / f"{image_path.stem}_detected.jpg"), preview)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return 0

    try:
        from dota_ai.capture import ScreenCapture
    except ImportError:
        # Allow running directly from a source checkout without installation.
        sys.path.insert(0, str(Path(__file__).parent / "src"))
        from dota_ai.capture import ScreenCapture

    output_dir = Path("runs/detect/observe_only")
    if args.save:
        output_dir.mkdir(parents=True, exist_ok=True)

    frame_number = 0
    last_report = time.time()
    try:
        with ScreenCapture(monitor_index=args.monitor) as capture:
            while True:
                frame = capture.grab()
                result = model.predict(
                    source=frame,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    device=args.device,
                    verbose=False,
                )[0]
                preview = result.plot()
                cv2.imshow("Dota 2 YOLO - OBSERVE ONLY (q to quit)", preview)

                frame_number += 1
                if args.save and frame_number % 30 == 0:
                    cv2.imwrite(
                        str(output_dir / f"frame_{frame_number:06d}.jpg"),
                        preview,
                    )

                now = time.time()
                if now - last_report >= 5:
                    count = len(result.boxes) if result.boxes is not None else 0
                    print(f"Frames: {frame_number} | detections in latest frame: {count}")
                    last_report = now

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        cv2.destroyAllWindows()

    print("Observe-only test ended.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
