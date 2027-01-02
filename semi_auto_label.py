"""Semi-automatic YOLO labeling for live Dota 2 capture or recorded frames.

This tool only observes the screen. It does not send input or inspect game memory.
All predictions are provisional: review them before adding them to training data.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture Dota 2 frames and save provisional YOLO labels."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="'screen' to capture a monitor, or a folder of existing images.",
    )
    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Path to a Dota-specific YOLO checkpoint (for example best.pt).",
    )
    parser.add_argument("--monitor", type=int, default=1, help="MSS monitor index.")
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Capture rate in screen mode, from 0.1 to 10 FPS.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/pseudo"),
        help="Output root for provisional datasets.",
    )
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument(
        "--device",
        default=None,
        help="Ultralytics device, e.g. '0' or 'cpu'. Default: automatic.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after this many frames; 0 means no limit.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show a preview window (avoid this while playing fullscreen).",
    )
    return parser.parse_args()


def get_class_names(model: Any) -> list[str]:
    names = model.names
    if isinstance(names, dict):
        ordered = [str(names[index]) for index in sorted(names)]
    else:
        ordered = [str(name) for name in names]
    if not ordered:
        raise ValueError("The YOLO model contains no class names.")
    return ordered


def collect_detections(result: Any, class_names: list[str]) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections

    xywhn = boxes.xywhn.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)
    confidences = boxes.conf.cpu().numpy()

    for coords, class_id, confidence in zip(xywhn, class_ids, confidences):
        if class_id < 0 or class_id >= len(class_names):
            raise ValueError(f"Model returned unknown class id: {class_id}")
        x, y, width, height = (float(value) for value in coords)
        detections.append(
            {
                "class_id": int(class_id),
                "class_name": class_names[class_id],
                "confidence": float(confidence),
                "xywhn": [x, y, width, height],
            }
        )
    return detections


def write_yolo_labels(path: Path, detections: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as label_file:
        for item in detections:
            x, y, width, height = item["xywhn"]
            label_file.write(
                f"{item['class_id']} {x:.6f} {y:.6f} {width:.6f} {height:.6f}\n"
            )


def make_session_dir(root: Path) -> Path:
    session_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid4().hex[:8]
    )
    session_dir = root / session_id
    for folder in ("images", "labels", "previews"):
        (session_dir / folder).mkdir(parents=True, exist_ok=False)
    return session_dir


def main() -> int:
    args = parse_args()

    model_path = args.model.expanduser()
    if not model_path.is_file():
        print(f"ERROR: model checkpoint not found: {model_path}", file=sys.stderr)
        print(
            "Train a Dota-specific seed model first; a generic COCO model is not "
            "a suitable source of Dota labels.",
            file=sys.stderr,
        )
        return 2

    if not 0.1 <= args.fps <= 10:
        print("ERROR: --fps must be between 0.1 and 10.", file=sys.stderr)
        return 2
    if not 0.0 < args.conf < 1.0:
        print("ERROR: --conf must be between 0 and 1.", file=sys.stderr)
        return 2
    if args.imgsz < 320:
        print("ERROR: --imgsz must be at least 320.", file=sys.stderr)
        return 2
    if args.max_frames < 0:
        print("ERROR: --max-frames cannot be negative.", file=sys.stderr)
        return 2

    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "Missing training/inference dependency. Run: "
            "python -m pip install -r requirements-training.txt",
            file=sys.stderr,
        )
        return 2

    model = YOLO(str(model_path))
    class_names = get_class_names(model)
    session_dir = make_session_dir(args.output)
    images_dir = session_dir / "images"
    labels_dir = session_dir / "labels"
    previews_dir = session_dir / "previews"
    manifest_path = session_dir / "manifest.jsonl"

    session_info = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": args.source,
        "model": str(model_path.resolve()),
        "class_names": class_names,
        "confidence_threshold": args.conf,
        "image_size": args.imgsz,
        "device": args.device or "auto",
        "fps": args.fps if args.source.lower() == "screen" else None,
        "review_status": "all_predictions_are_provisional",
    }
    (session_dir / "session.json").write_text(
        json.dumps(session_info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (session_dir / "classes.txt").write_text(
        "\n".join(class_names) + "\n", encoding="utf-8"
    )

    frame_count = 0
    detection_count = 0
    empty_count = 0
    print(f"Saving provisional labels to: {session_dir.resolve()}")
    print("Predictions are NOT approved training labels. Review every frame.")
    print("Press Ctrl+C to stop.")

    try:
        with manifest_path.open("w", encoding="utf-8", newline="\n") as manifest:
            if args.source.lower() == "screen":
                from dota_ai.capture import ScreenCapture

                interval = 1.0 / args.fps
                next_capture = time.perf_counter()
                with ScreenCapture(args.monitor) as capture:
                    monitor_info = capture.monitor_info
                    print(
                        f"Capturing monitor {args.monitor}: "
                        f"{monitor_info['width']}x{monitor_info['height']} "
                        f"at {args.fps:g} FPS."
                    )
                    while args.max_frames == 0 or frame_count < args.max_frames:
                        delay = next_capture - time.perf_counter()
                        if delay > 0:
                            time.sleep(delay)
                        frame = capture.grab()
                        captured_at = datetime.now(timezone.utc)
                        frame_count += 1
                        image_name = f"frame_{frame_count:07d}.png"
                        image_path = images_dir / image_name
                        if not cv2.imwrite(str(image_path), frame):
                            raise OSError(f"Could not save frame: {image_path}")
                        detections = save_predictions(
                            model,
                            frame,
                            image_name,
                            labels_dir,
                            previews_dir,
                            args,
                            class_names,
                        )
                        detection_count += len(detections)
                        if not detections:
                            empty_count += 1
                        write_manifest_record(
                            manifest,
                            frame_count,
                            image_name,
                            captured_at,
                            detections,
                            "screen",
                            monitor_info,
                        )
                        if frame_count == 1 or frame_count % max(1, round(args.fps * 10)) == 0:
                            print(
                                f"Frames: {frame_count} | "
                                f"provisional detections: {detection_count}"
                            )
                        next_capture += interval
                        if next_capture < time.perf_counter():
                            next_capture = time.perf_counter() + interval
            else:
                source_dir = Path(args.source).expanduser()
                if not source_dir.is_dir():
                    raise ValueError(f"Source folder does not exist: {source_dir}")
                image_paths = sorted(
                    path
                    for path in source_dir.rglob("*")
                    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                )
                if not image_paths:
                    raise ValueError(f"No supported images found in: {source_dir}")
                for source_path in image_paths:
                    if args.max_frames and frame_count >= args.max_frames:
                        break
                    frame = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
                    if frame is None:
                        print(f"WARNING: cannot read image, skipped: {source_path}")
                        continue
                    captured_at = datetime.now(timezone.utc)
                    frame_count += 1
                    image_name = f"frame_{frame_count:07d}{source_path.suffix.lower()}"
                    image_path = images_dir / image_name
                    shutil.copy2(source_path, image_path)
                    detections = save_predictions(
                        model,
                        frame,
                        image_name,
                        labels_dir,
                        previews_dir,
                        args,
                        class_names,
                    )
                    detection_count += len(detections)
                    if not detections:
                        empty_count += 1
                    write_manifest_record(
                        manifest,
                        frame_count,
                        image_name,
                        captured_at,
                        detections,
                        str(source_path),
                        None,
                    )
                    if frame_count == 1 or frame_count % 25 == 0:
                        print(
                            f"Frames: {frame_count} | "
                            f"provisional detections: {detection_count}"
                        )

    except KeyboardInterrupt:
        print("\nStopped by user.")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if args.preview:
            cv2.destroyAllWindows()

    print(f"Processed frames: {frame_count}")
    print(f"Provisional detections: {detection_count}")
    print(f"Frames with no detections (must be checked): {empty_count}")
    print(f"Dataset candidate: {session_dir.resolve()}")
    return 0


def save_predictions(
    model: Any,
    frame: np.ndarray,
    image_name: str,
    labels_dir: Path,
    previews_dir: Path,
    args: argparse.Namespace,
    class_names: list[str],
) -> list[dict[str, Any]]:
    result = model.predict(
        source=frame,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        verbose=False,
    )[0]
    detections = collect_detections(result, class_names)
    label_path = labels_dir / f"{Path(image_name).stem}.txt"
    write_yolo_labels(label_path, detections)

    preview = result.plot()
    preview_path = previews_dir / f"{Path(image_name).stem}.jpg"
    if not cv2.imwrite(str(preview_path), preview, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"Could not save preview: {preview_path}")

    if args.preview:
        cv2.imshow("DOTA2bot provisional labels (q to close preview)", preview)
        cv2.waitKey(1)

    return detections


def write_manifest_record(
    manifest: Any,
    frame_index: int,
    image_name: str,
    captured_at: datetime,
    detections: list[dict[str, Any]],
    source: str,
    monitor: dict[str, int] | None,
) -> None:
    record = {
        "frame_index": frame_index,
        "image": image_name,
        "captured_at_utc": captured_at.isoformat(),
        "source": source,
        "monitor": monitor,
        "detection_count": len(detections),
        "status": "needs_review" if detections else "needs_review_no_detections",
        "detections": detections,
    }
    manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest.flush()


if __name__ == "__main__":
    raise SystemExit(main())
