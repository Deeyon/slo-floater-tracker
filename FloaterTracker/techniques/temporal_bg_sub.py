"""techniques/temporal_bg_sub.py - Temporal background subtraction for floater detection.

Adapted from the procedural implementation in pipeline/temporal_bg_sub.py.
Original algorithm reference:
    Boris Nikolov (2014), "Temporal Averaging Background Subtraction"
    https://www.mathworks.com/matlabcentral/fileexchange/50429-temporal-averaging-background-subtraction-using-matlab

This wraps the same algorithm as a Technique class so it can be used
inside the FloaterTracker config-driven pipeline.

How it works:
    1. Maintain a slowly-updating background model (exponential moving average).
    2. Each frame: compute dark-only difference (bg - frame).
    3. Threshold the difference to get a binary foreground mask.
    4. Mask out non-retina regions (black padding / borders).
    5. Clean noise with median blur.
    6. Output the binary mask where 255 = floater, 0 = background.

Configurable params (passed via JSON config):
    thresh     - difference threshold for foreground detection (default: 5)
    alpha      - background update rate, lower = slower update (default: 0.001)
    blur_sigma - Gaussian blur sigma for smoothing frames (default: 1.0)
    retina_thresh - threshold to create the retina mask (default: 15)
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from core.file import FileSet
from core.technique import Technique


class TemporalBgSub(Technique):
    """Temporal background subtraction technique for floater segmentation."""

    def __init__(self, input_file_sets, output_file_sets, frames_back, params):
        super().__init__(input_file_sets, output_file_sets, frames_back, params)

        # Configurable parameters with defaults matching pipeline/temporal_bg_sub.py
        self.thresh: float = float(params.get("thresh", 5))
        self.alpha: float = float(params.get("alpha", 0.001))
        self.blur_sigma: float = float(params.get("blur_sigma", 1.0))
        self.retina_thresh: int = int(params.get("retina_thresh", 15))

        # Internal state
        self._bg: np.ndarray | None = None          # background model (float32)
        self._retina_mask: np.ndarray | None = None  # binary mask of retina region
        self._counter: int = 0

    def _init_background(self, frame: np.ndarray) -> None:
        """Initialize background model and retina mask from the first frame."""
        blurred = cv2.GaussianBlur(frame, (5, 5), self.blur_sigma)
        self._bg = blurred.astype(np.float32)

        # Retina mask: threshold to separate retina from black border
        _, self._retina_mask = cv2.threshold(
            blurred, self.retina_thresh, 255, cv2.THRESH_BINARY
        )

        # Clean retina mask with morphological closing
        kernel = np.ones((9, 9), np.uint8)
        self._retina_mask = cv2.morphologyEx(
            self._retina_mask, cv2.MORPH_CLOSE, kernel
        )

    def run(self) -> None:
        fs = self.input_file_sets["frames"]
        out_fs = self.output_file_sets["mask"]

        if not fs.files:
            return

        file = fs.files[-1]

        if not file.wait() or file.is_defunct:
            return

        # Load frame as grayscale
        data = np.load(file.path) if file.path.endswith(".npy") else None
        if data is None:
            raw = cv2.imread(file.path, cv2.IMREAD_GRAYSCALE)
            if raw is None:
                return
            data = raw

        frame = data.astype(np.uint8) if data.dtype != np.uint8 else data

        # First frame: initialize background, output empty mask
        if self._bg is None:
            self._init_background(frame)
            mask = np.zeros_like(frame, dtype=np.uint8)
            self._save_mask(out_fs, mask)
            return

        # Blur current frame
        blurred = cv2.GaussianBlur(frame, (5, 5), self.blur_sigma)
        frame_f = blurred.astype(np.float32)

        # Dark-only difference: floaters appear darker than background
        diff = self._bg - frame_f

        # Threshold to get foreground mask
        fg = (diff > self.thresh).astype(np.uint8) * 255

        # Apply retina mask to ignore non-retina regions
        fg = cv2.bitwise_and(fg, self._retina_mask)

        # Clean noise with median blur
        fg = cv2.medianBlur(fg, 5)

        # Slowly update background model
        self._bg = self.alpha * frame_f + (1 - self.alpha) * self._bg

        # Save output mask
        self._save_mask(out_fs, fg)

    def _save_mask(self, out_fs: FileSet, mask: np.ndarray) -> None:
        """Save the binary mask to the output FileSet."""
        path = self._next_path(out_fs)
        out_fs.add(mask, path=path)

    def _next_path(self, out_fs: FileSet) -> str:
        """Generate the next output file path."""
        os.makedirs(out_fs.path, exist_ok=True)
        path = os.path.join(out_fs.path, f"mask_{self._counter:06d}.npy")
        self._counter += 1
        return path
