"""Train a YOLOv8 detector on the Dota2-LastHitter dataset.

Run from the repository root:
    python train.py --data path/to/data.yaml

The script intentionally disables geometric and color augmentation for the
first clean baseline. It does not control the game or send keyboard/mouse input.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Dota 2 YOLO baseline.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("dataset/dota2_lasthitter/data.yaml"),
        help="Path to the dataset data.yaml file.",
    )
    parser.add_argument("--model", default="yolov8n.pt", help="Starting YOLO model.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0", help="CUDA device index, or 'cpu'.")
    parser.add_argument("--name", default="dota2_baseline")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_file = args.data.expanduser().resolve()

    if not data_file.is_file():
        print(f"ERROR: data.yaml not found: {data_file}", file=sys.stderr)
        print(
            "Pass its actual location, for example: "
            "python train.py --data dataset/dota2_lasthitter/data.yaml",
            file=sys.stderr,
        )
        return 2

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        print(
            "Missing training dependency. Install it with: "
            "python -m pip install ultralytics",
            file=sys.stderr,
        )
        print(f"Details: {exc}", file=sys.stderr)
        return 2

    if args.device != "cpu" and not torch.cuda.is_available():
        print(
            "ERROR: CUDA was requested, but PyTorch cannot access CUDA. "
            "Check your PyTorch/CUDA installation or run with --device cpu.",
            file=sys.stderr,
        )
        return 2

    if args.device != "cpu":
        print(f"GPU: {torch.cuda.get_device_name(int(args.device))}")
        print(
            f"VRAM: {torch.cuda.get_device_properties(int(args.device)).total_memory / 1024**3:.1f} GiB"
        )
    else:
        print("Training on CPU.")

    print(f"Dataset config: {data_file}")
    print("Starting clean baseline training (augmentations disabled).")

    model = YOLO(args.model)
    model.train(
        data=str(data_file),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project="runs/detect",
        name=args.name,
        exist_ok=False,
        pretrained=True,
        cache=False,
        patience=20,
        plots=True,
        # Keep the first experiment free of synthetic augmentation.
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.0,
        close_mosaic=0,
    )

    print("\nTraining finished.")
    print("Best weights: runs/detect/{}/weights/best.pt".format(args.name))
    print("Last weights: runs/detect/{}/weights/last.pt".format(args.name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
