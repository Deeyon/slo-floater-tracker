# techniques/slo_stabilize.py
from __future__ import annotations
import os
import cv2
import numpy as np
from core.file import FileSet
from core.technique import Technique

class SLOStabilize(Technique):
    """
    Stabilize SLO frames using a running average reference and phase correlation.
    """

    def __init__(self, in_fs, out_fs, frames_back, params):
        super().__init__(in_fs, out_fs, frames_back, params)
        self._counter = 0
        self.ref_avg = None

        # Parameters (can be overridden in JSON params)
        self.pad = self.params.get("pad", 256)
        self.downscale = self.params.get("downscale", 0.5)
        self.min_align_confidence = self.params.get("min_align_confidence", 0.01)
        self.alpha = self.params.get("alpha", 0.05)

    def pad_image(self, img):
        return cv2.copyMakeBorder(
            img,
            self.pad, self.pad, self.pad, self.pad,
            borderType=cv2.BORDER_CONSTANT,
            value=0
        )

    def estimate_shift(self, ref, img):
        if self.downscale != 1.0:
            ref_small = cv2.resize(ref, None, fx=self.downscale, fy=self.downscale, interpolation=cv2.INTER_AREA)
            img_small = cv2.resize(img, None, fx=self.downscale, fy=self.downscale, interpolation=cv2.INTER_AREA)
        else:
            ref_small, img_small = ref, img
        shift, response = cv2.phaseCorrelate(ref_small.astype(np.float32), img_small.astype(np.float32))
        dx, dy = shift
        dx /= self.downscale
        dy /= self.downscale
        return dx, dy, response

    def run(self):
        in_fs = self.input_file_sets["img"]
        out_fs = self.output_file_sets["stabilized"]
        path = self._next_path(out_fs)

        if len(in_fs.files) < 1:
            out_fs.add(np.array([]), path=path)
            out_fs.files[-1]._mark_failed()
            return

        img_file = in_fs.files[-1]
        if not (img_file.wait() and not img_file.is_defunct):
            out_fs.add(np.array([]), path=path)
            out_fs.files[-1]._mark_failed()
            return

        # Load current frame
        if img_file.path.endswith(".npy"):
            frame = np.load(img_file.path)
        else:
            frame = cv2.imread(img_file.path, cv2.IMREAD_GRAYSCALE)
        frame = frame.astype(np.float32)

        if self.ref_avg is None:
            # First frame: initialize reference
            aligned = self.pad_image(frame)
            self.ref_avg = aligned.copy()
        else:
            # Align current frame to running average reference
            frame_padded = self.pad_image(frame)
            dx, dy, response = self.estimate_shift(self.ref_avg, frame_padded)
            aligned = frame_padded
            if response > self.min_align_confidence:
                M = np.float32([[1, 0, -dx], [0, 1, -dy]])
                aligned = cv2.warpAffine(
                    aligned,
                    M,
                    (aligned.shape[1], aligned.shape[0]),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0
                )
            # Update running average
            self.ref_avg = (1 - self.alpha) * self.ref_avg + self.alpha * aligned

        # Remove padding before saving
        if self.pad > 0:
            aligned = aligned[self.pad:-self.pad, self.pad:-self.pad]

        # Save aligned frame
        os.makedirs(out_fs.path, exist_ok=True)
        np.save(path, aligned)
        out_fs.add(aligned, path=path)
        print(f"[SLOStabilize] Saved stabilized frame {path}", flush=True)

    def _next_path(self, out_fs: FileSet):
        os.makedirs(out_fs.path, exist_ok=True)
        path = f"{out_fs.path}/stabilized_{self._counter:06d}.npy"
        self._counter += 1
        return path