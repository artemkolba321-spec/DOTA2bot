"""Full-screen dataset collection (observation only)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2

from dota_ai.capture import ScreenCapture


def record_screen(
    monitor_index: int = 1,
    fps: float = 1.0,
    output_dir: str | Path = "datasets/raw",
) -> Path:
    """Save full-resolution monitor frames and a JSONL manifest.

    Frames are saved as lossless PNGs. No cropping, resizing, input injection,
    or game-memory inspection is performed.
    """
    if not 0.1 <= fps <= 10:
        raise ValueError("FPS must be between 0.1 and 10.")

    interval = 1.0 / fps
    root = Path(output_dir)
    session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    session_dir = root / session_id
    session_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = session_dir / "frames.jsonl"

    frame_index = 0
    next_capture = time.perf_counter()

    print(f"Recording full-screen frames to: {session_dir.resolve()}")
    print(f"Target rate: {fps:g} FPS. Press Ctrl+C to stop.")
    print("Original resolution is preserved; PNG images are lossless.")

    try:
        with ScreenCapture(monitor_index) as capture, manifest_path.open(
            "w", encoding="utf-8"
        ) as manifest:
            monitor = capture.monitor_info
            print(f"Monitor {monitor_index}: {monitor['width']}x{monitor['height']}")

            while True:
                now = time.perf_counter()
                if now < next_capture:
                    time.sleep(next_capture - now)

                captured_at = datetime.now(timezone.utc)
                frame = capture.grab()
                frame_index += 1
                filename = f"frame_{frame_index:07d}.png"
                frame_path = session_dir / filename

                if not cv2.imwrite(str(frame_path), frame):
                    raise OSError(f"Could not write frame: {frame_path}")

                record = {
                    "frame_index": frame_index,
                    "file": filename,
                    "captured_at_utc": captured_at.isoformat(),
                    "monitor_index": monitor_index,
                    "monitor": monitor,
                    "image_width": int(frame.shape[1]),
                    "image_height": int(frame.shape[0]),
                    "target_fps": fps,
                }
                manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                manifest.flush()

                if frame_index == 1 or frame_index % max(1, round(fps * 10)) == 0:
                    print(f"Saved {frame_index} frames...")

                next_capture += interval
                # If disk writing or capture falls behind, do not burst-capture
                # several frames to catch up; resume from the current time.
                if next_capture < time.perf_counter():
                    next_capture = time.perf_counter() + interval

    except KeyboardInterrupt:
        print("\nRecording stopped by user.")

    print(f"Saved {frame_index} frames. Manifest: {manifest_path.resolve()}")
    return session_dir
