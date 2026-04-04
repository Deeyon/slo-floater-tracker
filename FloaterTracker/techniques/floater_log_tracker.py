"""techniques/floater_log_tracker.py - Fast LoG with floater detection + point visualization.
No clustering — close or overlapping centroids are fully allowed.
"""
from __future__ import annotations
import os
import cv2
import numpy as np
from typing import List, Tuple
from skimage.feature import blob_log, peak_local_max
from core.file import FileSet
from core.technique import Technique

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _gradient_map(img: np.ndarray) -> np.ndarray:
    sx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.sqrt(sx**2 + sy**2)
    hi = gm.max()
    return gm / hi if hi > 0 else gm


def _circle_mask(H: int, W: int, cy: float, cx: float, r: float) -> np.ndarray:
    yy, xx = np.ogrid[:H, :W]
    return ((yy - cy)**2 + (xx - cx)**2) <= r**2


def _splat_gaussian(heatmap: np.ndarray, cy: float, cx: float,
                    sigma: float, weight: float) -> None:
    H, W = heatmap.shape
    r = int(sigma * 3)
    y0, y1 = max(0, int(cy) - r), min(H, int(cy) + r + 1)
    x0, x1 = max(0, int(cx) - r), min(W, int(cx) + r + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    g = np.exp(-((yy - cy)**2 + (xx - cx)**2) / (2 * sigma**2))
    heatmap[y0:y1, x0:x1] += weight * g


# ---------------------------------------------------------------------------
# Technique
# ---------------------------------------------------------------------------
COLORS = [
    (255, 80, 80), (80, 255, 80), (80, 80, 255),
    (255, 255, 80), (255, 80, 255), (80, 255, 255),
    (255, 160, 80), (160, 80, 255), (80, 255, 160),
    (200, 200, 200),
]


class FloaterLogTracker(Technique):
    """Fast LoG blob detection with floater support.
    - Heatmap is the main selector.
    - Gentle contrast + centrality to improve dark center locking.
    """

    def __init__(self, in_fs, out_fs, frames_back, params):
        super().__init__(in_fs, out_fs, frames_back, params)
        self._counter = 0
        self._heatmap = None
        self._det_map = {}
        self._prev_selected: List[Tuple[float, float, float, float]] = []

        # Detection
        self.min_sigma = float(self.params.get('min_sigma', 4.0))
        self.max_sigma = float(self.params.get('max_sigma', 28.0))
        self.num_sigma = int(self.params.get('num_sigma', 7))
        self.log_threshold = float(self.params.get('log_threshold', 0.032))
        self.min_area = int(self.params.get('min_area', 40))
        self.edge_margin = int(self.params.get('edge_margin', 18))

        # Darkness scoring
        self.darkness_mean_target = float(self.params.get('darkness_mean_target', 0.25))
        self.darkness_std_max = float(self.params.get('darkness_std_max', 0.18))
        self.darkness_weight = float(self.params.get('darkness_weight', 2.5))

        # Visualization
        self.point_radius = int(self.params.get('point_radius', 5))

        # Safe centroid
        self.max_shift_fraction = float(self.params.get('max_shift_fraction', 0.35))

        # Anti-vein
        self.min_compactness = float(self.params.get('min_compactness', 0.65))

        # Gradient ring (initial detection only)
        self.gradient_boost = float(self.params.get('gradient_boost', 1.8))
        self.gradient_min_r = float(self.params.get('gradient_min_r', 8.0))

        # Gentle contrast + centrality
        self.contrast_weight = float(self.params.get('contrast_weight', 2.2))
        self.centrality_weight = float(self.params.get('centrality_weight', 0.9))

        # Heatmap
        self.heatmap_decay = float(self.params.get('heatmap_decay', 0.67))
        self.heatmap_splat_k = float(self.params.get('heatmap_splat_k', 0.45))
        self.peak_min_dist = int(self.params.get('peak_min_dist', 8))
        self.peak_threshold = float(self.params.get('peak_threshold', 0.055))

        self.max_floaters_per_frame = int(self.params.get('max_floaters_per_frame', 22))

        # Output
        self.top_n = int(self.params.get('top_n', 0))
        self.font_scale = float(self.params.get('font_scale', 0.35))
        self.show_debug_labels = bool(self.params.get('show_debug_labels', False))

        print(
            f"[FLOATER-LOG-FAST] heatmap main | gentle contrast+centrality | decay={self.heatmap_decay}",
            flush=True,
        )

    def _compute_darkness_score(self, src: np.ndarray, mask: np.ndarray) -> float:
        if mask.sum() < 10:
            return 0.0
        intensities = src[mask]
        mean_int = float(intensities.mean())
        std_int = float(intensities.std())
        mean_score = np.exp(-abs(mean_int - self.darkness_mean_target) / 0.15)
        std_score = max(0.0, 1.0 - (std_int / self.darkness_std_max))
        return mean_score * std_score

    def _compute_compactness(self, mask: np.ndarray) -> float:
        if mask.sum() < 10:
            return 0.0
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter < 1:
            return 0.0
        return 4 * np.pi * area / (perimeter * perimeter)

    def _safe_darkness_centroid(self, src: np.ndarray, orig_cy: float, orig_cx: float, r: float) -> Tuple[float, float]:
        H, W = src.shape
        search_r = r * 1.2
        mask = _circle_mask(H, W, orig_cy, orig_cx, search_r)
        if mask.sum() < 20:
            return orig_cy, orig_cx
        weights = (1.0 - src[mask]) ** 2
        ys, xs = np.where(mask)
        if weights.sum() == 0:
            return orig_cy, orig_cx
        new_cy = float(np.average(ys, weights=weights))
        new_cx = float(np.average(xs, weights=weights))
        dy = new_cy - orig_cy
        dx = new_cx - orig_cx
        dist = np.hypot(dy, dx)
        max_shift = r * self.max_shift_fraction
        if dist > max_shift:
            scale = max_shift / dist
            new_cy = orig_cy + dy * scale
            new_cx = orig_cx + dx * scale
        return new_cy, new_cx

    def _compute_contrast_score(self, src: np.ndarray, cy: float, cx: float, r: float) -> float:
        H, W = src.shape
        center_r = max(4.0, r * 0.45)
        outer_r = r * 1.55
        center_mask = _circle_mask(H, W, cy, cx, center_r)
        outer_mask = _circle_mask(H, W, cy, cx, outer_r)
        ring_mask = np.logical_and(outer_mask, ~center_mask)

        if center_mask.sum() < 12 or ring_mask.sum() < 30:
            return 0.0

        center_mean = float(src[center_mask].mean())
        ring_mean = float(src[ring_mask].mean())
        contrast = (ring_mean - center_mean) / (ring_mean + 1e-6)
        return max(0.0, contrast)

    def _compute_centrality(self, src: np.ndarray, cy: float, cx: float, r: float) -> float:
        """Safe version - never raises ZeroDivisionError"""
        H, W = src.shape
        search_r = max(8.0, r * 1.1)
        mask = _circle_mask(H, W, cy, cx, search_r)
        if mask.sum() < 25:
            return 0.5

        darkness = 1.0 - src[mask]
        weights = darkness ** 2.5

        # Safety: if all weights are zero (very bright region), return neutral score
        if weights.sum() == 0:
            return 0.5

        ys, xs = np.where(mask)
        dark_cy = float(np.average(ys, weights=weights))
        dark_cx = float(np.average(xs, weights=weights))

        dist = np.hypot(dark_cy - cy, dark_cx - cx)
        max_allowed = search_r * 0.38
        return max(0.0, 1.0 - (dist / max_allowed))

    def _detect_blobs(self, std_map: np.ndarray, src: np.ndarray, src_grad: np.ndarray) -> list:
        H, W = std_map.shape
        raw_blobs = blob_log(
            std_map,
            min_sigma=self.min_sigma,
            max_sigma=self.max_sigma,
            num_sigma=self.num_sigma,
            threshold=self.log_threshold,
            overlap=0.5,
        )
        if len(raw_blobs) == 0:
            return []

        detections = []
        for (by, bx, sigma) in raw_blobs:
            r = sigma * np.sqrt(2)
            area = np.pi * r * r
            if area < self.min_area:
                continue
            if min(by, bx, H - by, W - bx) < self.edge_margin:
                continue

            cy, cx = self._safe_darkness_centroid(src, by, bx, r)
            mask = _circle_mask(H, W, cy, cx, r)
            if mask.sum() < 10:
                continue

            stdmap_p80 = float(np.percentile(std_map[mask], 80))
            base_score = np.sqrt(area) * stdmap_p80

            darkness_score = self._compute_darkness_score(src, mask)
            base_score *= (1.0 + self.darkness_weight * darkness_score)

            compactness = self._compute_compactness(mask)
            if compactness < self.min_compactness:
                base_score *= 0.3

            if r > self.gradient_min_r and compactness > 0.5:
                ring_outer = _circle_mask(H, W, cy, cx, r * 1.6)
                ring_inner = _circle_mask(H, W, cy, cx, r * 0.7)
                ring_mask = np.logical_and(ring_outer, ~ring_inner)
                if ring_mask.sum() > 10:
                    mean_ring_grad = float(src_grad[ring_mask].mean())
                    grad_bonus = 1.0 + self.gradient_boost * mean_ring_grad
                    base_score *= grad_bonus

            if base_score < 0.15:
                continue

            detections.append((float(cy), float(cx), float(r), base_score))

        detections.sort(key=lambda x: x[3], reverse=True)
        return detections

    def _update_heatmap(self, H: int, W: int, detections: list, src: np.ndarray) -> None:
        """Gentle contrast + centrality boost for heatmap (main selector)."""
        if self._heatmap is None:
            self._heatmap = np.zeros((H, W), dtype=np.float32)

        self._heatmap *= self.heatmap_decay
        new_det_map = {}

        for (cy, cx, r, base_score) in detections:
            contrast = self._compute_contrast_score(src, cy, cx, r)
            centrality = self._compute_centrality(src, cy, cx, r)

            final_heat_score = base_score * (1.0 + self.contrast_weight * contrast) * \
                              (0.75 + self.centrality_weight * centrality)

            sigma = max(r * self.heatmap_splat_k, 1.0)
            _splat_gaussian(self._heatmap, cy, cx, sigma, final_heat_score)

            cell_size = max(self.peak_min_dist // 2, 4)
            cell = (int(cy // cell_size), int(cx // cell_size))
            if cell not in new_det_map or final_heat_score > new_det_map[cell][1]:
                new_det_map[cell] = (r, final_heat_score)

        self._det_map = new_det_map

    def _get_peaks(self, H: int, W: int):
        if self._heatmap is None:
            return []
        coords = peak_local_max(
            self._heatmap,
            min_distance=self.peak_min_dist,
            threshold_abs=self.peak_threshold,
        )
        peaks = []
        for (py, px) in coords:
            heat_val = float(self._heatmap[py, px])
            cell_size = max(self.peak_min_dist // 2, 4)
            cell = (int(py // cell_size), int(px // cell_size))
            r_default = max(self.min_sigma * np.sqrt(2), 5.0)
            r = self._det_map.get(cell, (r_default, 0.0))[0]
            peaks.append((float(py), float(px), float(r), heat_val))
        peaks.sort(key=lambda x: x[3], reverse=True)
        return peaks

    def _select_top_n(self, peaks, H: int, W: int):
        if not peaks:
            return []
        max_heat = peaks[0][3]
        min_val_thresh = max(self.peak_threshold, 0.17 * max_heat)
        selected = []
        for (cy, cx, r, val) in peaks:
            if val < min_val_thresh:
                break
            if self.top_n > 0 and len(selected) >= self.top_n:
                break
            if len(selected) >= self.max_floaters_per_frame:
                break
            if not (0 <= cx < W and 0 <= cy < H):
                continue
            selected.append((cy, cx, r, val))
        return selected

    def _build_outputs(self, base_img: np.ndarray, selected):
        H, W = base_img.shape[:2]
        out_mask = np.zeros((H, W), dtype=np.uint8)
        vis = cv2.cvtColor(base_img, cv2.COLOR_GRAY2BGR) if base_img.ndim == 2 else base_img.copy()

        for idx, (cy, cx, r, val) in enumerate(selected):
            color = COLORS[idx % len(COLORS)]
            cv2.circle(vis, (int(cx), int(cy)), self.point_radius, color, -1)
            cv2.circle(vis, (int(cx), int(cy)), self.point_radius + 2, (255, 255, 255), 1)
            out_mask[_circle_mask(H, W, cy, cx, self.point_radius + 3)] = idx + 1

            if self.show_debug_labels:
                label = f"F{idx+1} h={val:.2f}"
                text_y = max(10, int(cy) - 12)
                cv2.putText(vis, label, (max(0, int(cx) - 25), text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, color, 1)

        return out_mask, vis

    def run(self) -> None:
        stdmap_fs = self.input_file_sets["stdmap"]
        img_fs = self.input_file_sets["img"]
        mask_fs = self.output_file_sets["mask"]
        vis_fs = self.output_file_sets["vis"]
        idx = self._counter
        self._counter += 1

        mask_path = self._make_path(mask_fs, "mask", idx)
        vis_path = self._make_path(vis_fs, "vis", idx)

        for fs in (stdmap_fs, img_fs):
            if len(fs.files) < 1:
                self._fail(mask_fs, mask_path, vis_fs, vis_path)
                return
            f = fs.files[-1]
            if not (f.wait() and not f.is_defunct):
                self._fail(mask_fs, mask_path, vis_fs, vis_path)
                return

        std_map = cv2.imread(stdmap_fs.files[-1].path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        src_path = img_fs.files[-1].path
        src = np.load(src_path) if src_path.endswith('.npy') else cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
        src = src.astype(np.float32)
        if src.max() > 1.0:
            src /= 255.0

        if src.shape[:2] != std_map.shape[:2]:
            src = cv2.resize(src, (std_map.shape[1], std_map.shape[0]), interpolation=cv2.INTER_LINEAR)

        H, W = std_map.shape
        src_grad = _gradient_map(src)

        detections = self._detect_blobs(std_map, src, src_grad)
        self._update_heatmap(H, W, detections, src)

        peaks = self._get_peaks(H, W)
        selected = self._select_top_n(peaks, H, W)

        out_mask, vis = self._build_outputs((src * 255).astype(np.uint8), selected)

        num_labels = len(selected) if len(selected) > 0 else 1
        mask_scale = 255 // num_labels
        cv2.imwrite(mask_path, out_mask * mask_scale)
        cv2.imwrite(vis_path, vis)

        mask_fs.add(out_mask, path=mask_path)
        vis_fs.add(vis, path=vis_path)
        self._prev_selected = selected

        top_vals = [round(p[3], 3) for p in selected[:5]]
        print(f"[FLOATER-LOG-FAST] {idx:06d} -> {len(selected)} floaters, top heat: {top_vals}", flush=True)

    def _fail(self, mask_fs, mask_path, vis_fs, vis_path):
        mask_fs.add(np.array([]), path=mask_path)
        mask_fs.files[-1]._mark_failed()
        vis_fs.add(np.array([]), path=vis_path)
        vis_fs.files[-1]._mark_failed()

    def _make_path(self, out_fs: FileSet, kind: str, idx: int) -> str:
        os.makedirs(out_fs.path, exist_ok=True)
        return f"{out_fs.path}/{kind}_{idx:06d}.png"