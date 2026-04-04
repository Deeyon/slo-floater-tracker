"""techniques/dino_ema_stdmap.py - Finite History EMA stdmap from DINOv3 feature maps."""
from __future__ import annotations
import os
import cv2
import numpy as np
from core.file import FileSet
from core.technique import Technique


class DinoEmaStdmap(Technique):
    """Compute a finite-history EMA stdmap from DINOv3 feature maps.

    Re-calculates EMA freshly from the raw window every frame, so bad frames
    are fully purged once they fall outside the window.

    frames_back controls the window size (e.g. {"feat": 8}).

    Params
    ------
    alpha : float
        EMA weight for the current frame (0 = no update, 1 = no memory).
        Default 0.3.
    lo_pct / hi_pct : float
        Percentile bounds for contrast normalisation. Default 2 / 99.9.
    """

    def __init__(self, in_fs, out_fs, frames_back, params):
        super().__init__(in_fs, out_fs, frames_back, params)
        self._counter        = 0
        self.alpha           = float(self.params.get('alpha',  0.3))
        self.out_size        = int(self.params.get('out_size', 512))
        self.lo_pct          = float(self.params.get('lo_pct', 2.0))
        self.hi_pct          = float(self.params.get('hi_pct', 99.9))
        self._raw_window      = []
        self._smoothed_window = []
        print(f"[DINO-EMA-STD] alpha={self.alpha}, lo_pct={self.lo_pct}, hi_pct={self.hi_pct}", flush=True)

    def _percentile_to_uint8(self, img: np.ndarray) -> np.ndarray:
        lo = np.percentile(img, self.lo_pct)
        hi = np.percentile(img, self.hi_pct)
        diff = hi - lo
        if diff < 1e-7:
            return np.zeros(img.shape, dtype=np.uint8)
        return np.clip((img - lo) / diff * 255, 0, 255).astype(np.uint8)

    def run(self) -> None:
        feat_fs = self.input_file_sets["feat"]
        out_fs  = self.output_file_sets["stdmap"]
        path    = self._next_path(out_fs)
        window  = self.frames_back.get("feat", 8)

        if len(feat_fs.files) < 1:
            out_fs.add(np.array([]), path=path)
            out_fs.files[-1]._mark_failed()
            return

        feat_file = feat_fs.files[-1]
        if not (feat_file.wait() and not feat_file.is_defunct):
            out_fs.add(np.array([]), path=path)
            out_fs.files[-1]._mark_failed()
            return

        feat = np.load(feat_file.path).astype(np.float32)  # (H, W, C)

        # 1. Store the raw frame
        self._raw_window.append(feat)
        if len(self._raw_window) > window:
            self._raw_window.pop(0)

        # 2. Re-calculate EMA freshly from the raw window
        curr_ema = self._raw_window[0].copy()
        for frame in self._raw_window[1:]:
            curr_ema = self.alpha * frame + (1.0 - self.alpha) * curr_ema

        # 3. Store the smoothed result
        self._smoothed_window.append(curr_ema)
        if len(self._smoothed_window) > window:
            self._smoothed_window.pop(0)

        if len(self._smoothed_window) < 2:
            out_fs.add(np.array([]), path=path)
            out_fs.files[-1]._mark_failed()
            return

        stack = np.stack(self._smoothed_window, axis=0)         # (T, H, W, C)
        stack = stack - stack.mean(axis=0, keepdims=True)
        mag   = np.sqrt((stack.std(axis=0) ** 2).mean(axis=-1)) # (H, W)

        img = self._percentile_to_uint8(mag)
        img = cv2.resize(img, (self.out_size, self.out_size), interpolation=cv2.INTER_LINEAR)

        cv2.imwrite(path, img)
        out_fs.add(img, path=path)
        print(f"[DINO-EMA-STD] Saved stdmap {path}", flush=True)

    def _next_path(self, out_fs: FileSet) -> str:
        os.makedirs(out_fs.path, exist_ok=True)
        path = f"{out_fs.path}/stdmap_{self._counter:06d}.png"
        self._counter += 1
        return path