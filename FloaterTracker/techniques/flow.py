"""techniques/optical_flow.py - Simple optical flow between last two frames."""
from __future__ import annotations
import numpy as np
from core.technique import Technique
from core.file import FileSet
import cv2

DOWNSCALE_FACTOR = 0.5 # Improve speed

class Flow(Technique):
    def __init__(self, in_fs, out_fs, frames_back, params):
        super().__init__(in_fs, out_fs, frames_back, params)
        self._counter: int = 0

    def estimate_shift(self, ref_float, img_float):
        # Downscale for faster phase correlation
        if DOWNSCALE_FACTOR != 1.0:
            ref_small = cv2.resize(
                ref_float, None,
                fx=DOWNSCALE_FACTOR,
                fy=DOWNSCALE_FACTOR,
                interpolation=cv2.INTER_AREA
            )
            img_small = cv2.resize(
                img_float, None,
                fx=DOWNSCALE_FACTOR,
                fy=DOWNSCALE_FACTOR,
                interpolation=cv2.INTER_AREA
            )
        else:
            ref_small = ref_float
            img_small = img_float

        shift, response = cv2.phaseCorrelate(ref_small, img_small)
        dx, dy = shift

        # rescale shift
        dx /= DOWNSCALE_FACTOR
        dy /= DOWNSCALE_FACTOR

        mag = np.sqrt(dx * dx + dy * dy)
        return dx, dy, mag, response

    def run(self) -> None:
        fs = self.input_file_sets["frames"]
        flow_fs = self.output_file_sets["flow"]
        out_fs = self.output_file_sets["output"]

        out_path = self._next_path(out_fs)
        flow_path = self._next_path(flow_fs)
        self._counter += 1

        # Not enough frames yet.
        if len(fs.files) < 2:
            out_fs.add(np.array([]), path=out_path)
            out_fs.files[-1]._mark_failed()
            return

        prev_file = fs.files[-2]
        curr_file = fs.files[-1]

        # Wait for both to be ready.
        prev_ok = prev_file.wait() and not prev_file.is_defunct
        curr_ok = curr_file.wait() and not curr_file.is_defunct

        if not prev_ok or not curr_ok:
            out_fs.add(np.array([]), path=out_path)
            out_fs.files[-1]._mark_failed()
            return

        prev = np.load(prev_file.path)
        curr = np.load(curr_file.path)
        dx, dy, mag, _ = self.estimate_shift(prev, curr)
        h, w = curr.shape[:2]
        M = np.array([[1, 0, -dx],
                    [0, 1, -dy]], dtype=np.float32)

        curr_aligned = cv2.warpAffine(curr, M, (w, h), flags=cv2.INTER_LINEAR)
        flow = cv2.calcOpticalFlowFarneback(prev, curr_aligned, None, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        mag_blur = cv2.GaussianBlur(mag_norm, (9, 9), 0)
        laplacian = np.absolute(cv2.Laplacian(mag_blur, cv2.CV_64F, ksize=5))
        lap_norm = cv2.normalize(laplacian, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        norm_blur = cv2.GaussianBlur(curr, (7,7), 0)
        _, bright_mask = cv2.threshold(norm_blur, np.percentile(norm_blur, 50), 255, cv2.THRESH_BINARY)

        _, edge_mask_low = cv2.threshold(lap_norm, np.percentile(lap_norm, 5), 255, cv2.THRESH_BINARY_INV)
        _, edge_mask_high = cv2.threshold(lap_norm, np.percentile(lap_norm, 95), 255, cv2.THRESH_BINARY)
        edge_mask = cv2.bitwise_or(edge_mask_low, edge_mask_high)
        edge_mask = edge_mask.astype(np.uint8)
        bright_mask = bright_mask.astype(np.uint8)

        edge_mask = cv2.bitwise_and(edge_mask, cv2.bitwise_not(bright_mask))

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(edge_mask)
        clean = np.zeros_like(edge_mask)

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]

            if 100 < area:
                clean[labels == i] = 255

        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
        edge_mask = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel_close)
        
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        edge_mask = cv2.morphologyEx(edge_mask, cv2.MORPH_OPEN, kernel_open)
        
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        edge_mask = cv2.dilate(edge_mask, kernel_dilate, iterations=2)

        edge_mask = cv2.medianBlur(edge_mask, 9)

        flow_fs.add(mag_norm, path=flow_path)
        out_fs.add(edge_mask, path=out_path)

    def _next_path(self, out_fs: FileSet) -> str:
        import os
        os.makedirs(out_fs.path, exist_ok=True)
        path = f"{out_fs.path}/{self._counter:04d}.npy"
        return path