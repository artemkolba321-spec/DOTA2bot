"""Desktop screen capture utilities.

This module is observation-only: it captures pixels and never sends input.
"""

from __future__ import annotations

import mss
import numpy as np


class ScreenCapture:
    """Capture frames from one of the connected monitors."""

    def __init__(self, monitor_index: int = 1) -> None:
        self._sct = mss.mss()
        monitors = self._sct.monitors

        if monitor_index < 1 or monitor_index >= len(monitors):
            available = list(range(1, len(monitors)))
            self._sct.close()
            raise ValueError(
                f"Invalid monitor index {monitor_index}. "
                f"Available monitor indexes: {available}"
            )

        self.monitor_index = monitor_index
        self._monitor = monitors[monitor_index]

    @property
    def monitor_info(self) -> dict[str, int]:
        """Return the selected monitor's geometry."""
        return {
            "left": int(self._monitor["left"]),
            "top": int(self._monitor["top"]),
            "width": int(self._monitor["width"]),
            "height": int(self._monitor["height"]),
        }

    def grab(self) -> np.ndarray:
        """Return one frame as an OpenCV-compatible BGR array."""
        # MSS returns BGRA pixels. Drop alpha but preserve BGR channel order.
        raw = np.asarray(self._sct.grab(self._monitor))
        return raw[:, :, :3].copy()

    def close(self) -> None:
        """Release the underlying screen-capture resources."""
        self._sct.close()

    def __enter__(self) -> "ScreenCapture":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
