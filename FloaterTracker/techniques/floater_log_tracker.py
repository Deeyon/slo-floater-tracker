"""techniques/floater_log_tracker.py - Fast LoG with floater detection + point visualization.
No clustering — close or overlapping centroids are fully allowed.
Best-performing version (skimage.blob_log + full GPU scoring/masks/gradient/heatmap).
This is the version that reached ~1 FPS for you before the slower Torch LoG replacement.
"""
from __future__ import annotations
import os
import cv2
import numpy as np
import torch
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


def _circle_mask(cy: float, cx: float, r: float, yy, xx):
    return ((yy - cy)**2 + (xx - cx)**2) <= r**2


def _splat_gaussian_torch(heatmap: torch.Tensor, cy: float, cx: float,
                          sigma: float, weight: float) -> None:
    H, W = heatmap.shape
    r = int(sigma * 3 + 0.5)
    y0 = max(0, int(cy) - r)
    y1 = min(H, int(cy) + r + 1)
    x0 = max(0, int(cx) - r)
    x1 = min(W, int(cx) + r + 1)
    if y0 >= y1 or x0 >= x1:
        return
    yy_s, xx_s = torch.meshgrid(
        torch.arange(y0, y1, device=heatmap.device, dtype=heatmap.dtype),
        torch.arange(x0, x1, device=heatmap.device, dtype=heatmap.dtype),
        indexing='ij'
    )
    g = torch.exp(-((yy_s - cy)**2 + (xx_s - cx)**2) / (2 * sigma**2))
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
    def __init__(self, in_fs, out_fs, frames_back, params):
        super().__init__(in_fs, out_fs, frames_back, params)
        self._counter = 0
        self._heatmap: torch.Tensor | None = None
        self._det_map = {}
        self._prev_selected: List[Tuple[float, float, float, float]] = []
        self._yy: torch.Tensor | None = None
        self._xx: torch.Tensor | None = None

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

        # Gradient ring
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

        # Device
        device_str = str(self.params.get('device', 'cpu')).lower()
        self.device = torch.device(device_str)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            self.device = torch.device('cpu')
            print("[FLOATER-LOG-FAST] CUDA not available → falling back to CPU", flush=True)

        print(
            f"[FLOATER-LOG-FAST] skimage LoG + FULL GPU scoring | device={self.device}",
            flush=True,
        )

    def _compute_darkness_score(self, src_t: torch.Tensor, mask: torch.Tensor) -> float:
        if mask.sum() < 10:
            return 0.0
        intensities = src_t[mask]
        mean_int = intensities.mean().item()
        std_int = intensities.std(unbiased=False).item()
        mean_score = np.exp(-abs(mean_int - self.darkness_mean_target) / 0.15)
        std_score = max(0.0, 1.0 - (std_int / self.darkness_std_max))
        return mean_score * std_score

    def _compute_compactness(self, mask) -> float:
        if mask.sum() < 10:
            return 0.0
        mask_np = mask.cpu().numpy().astype(np.uint8) if torch.is_tensor(mask) else mask.astype(np.uint8)
        contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter < 1:
            return 0.0
        return 4 * np.pi * area / (perimeter * perimeter)

    def _safe_darkness_centroid(self, src_t: torch.Tensor, orig_cy: float, orig_cx: float,
                                r: float, yy: torch.Tensor, xx: torch.Tensor) -> Tuple[float, float]:
        search_r = r * 1.2
        mask = _circle_mask(orig_cy, orig_cx, search_r, yy, xx)
        if mask.sum() < 20:
            return orig_cy, orig_cx
        weights = (1.0 - src_t[mask]) ** 2
        if weights.sum() == 0:
            return orig_cy, orig_cx
        ys = yy[mask]
        xs = xx[mask]
        sum_w = weights.sum()
        new_cy = (ys * weights).sum().item() / sum_w
        new_cx = (xs * weights).sum().item() / sum_w
        dy = new_cy - orig_cy
        dx = new_cx - orig_cx
        dist = (dy**2 + dx**2)**0.5
        max_shift = r * self.max_shift_fraction
        if dist > max_shift:
            scale = max_shift / dist
            new_cy = orig_cy + dy * scale
            new_cx = orig_cx + dx * scale
        return new_cy, new_cx

    def _compute_contrast_score(self, src_t: torch.Tensor, cy: float, cx: float,
                                r: float, yy: torch.Tensor, xx: torch.Tensor) -> float:
        center_r = max(4.0, r * 0.45)
        outer_r = r * 1.55
        center_mask = _circle_mask(cy, cx, center_r, yy, xx)
        outer_mask = _circle_mask(cy, cx, outer_r, yy, xx)
        ring_mask = outer_mask & ~center_mask

        if center_mask.sum() < 12 or ring_mask.sum() < 30:
            return 0.0

        center_mean = src_t[center_mask].mean().item()
        ring_mean = src_t[ring_mask].mean().item()
        contrast = (ring_mean - center_mean) / (ring_mean + 1e-6)
        return max(0.0, contrast)

    def _compute_centrality(self, src_t: torch.Tensor, cy: float, cx: float,
                            r: float, yy: torch.Tensor, xx: torch.Tensor) -> float:
        search_r = max(8.0, r * 1.1)
        mask = _circle_mask(cy, cx, search_r, yy, xx)
        if mask.sum() < 25:
            return 0.5

        darkness = 1.0 - src_t[mask]
        weights = darkness ** 2.5
        if weights.sum() == 0:
            return 0.5

        ys = yy[mask]
        xs = xx[mask]
        sum_w = weights.sum()
        dark_cy = (ys * weights).sum().item() / sum_w
        dark_cx = (xs * weights).sum().item() / sum_w

        dist = ((dark_cy - cy)**2 + (dark_cx - cx)**2)**0.5
        max_allowed = search_r * 0.38
        return max(0.0, 1.0 - (dist / max_allowed))

    def _detect_blobs(self, std_map_t: torch.Tensor, src_t: torch.Tensor,
                      src_grad_t: torch.Tensor, yy: torch.Tensor, xx: torch.Tensor) -> list:
        H, W = std_map_t.shape
        # skimage blob_log on CPU (fastest for this part)
        raw_blobs = blob_log(
            std_map_t.cpu().numpy(),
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

            cy, cx = self._safe_darkness_centroid(src_t, by, bx, r, yy, xx)
            mask = _circle_mask(cy, cx, r, yy, xx)
            if mask.sum() < 10:
                continue

            stdmap_p80 = torch.quantile(std_map_t[mask], 0.8).item()
            base_score = np.sqrt(area) * stdmap_p80

            darkness_score = self._compute_darkness_score(src_t, mask)
            base_score *= (1.0 + self.darkness_weight * darkness_score)

            compactness = self._compute_compactness(mask)
            if compactness < self.min_compactness:
                base_score *= 0.3

            if r > self.gradient_min_r and compactness > 0.5:
                ring_outer = _circle_mask(cy, cx, r * 1.6, yy, xx)
                ring_inner = _circle_mask(cy, cx, r * 0.7, yy, xx)
                ring_mask = ring_outer & ~ring_inner
                if ring_mask.sum() > 10:
                    mean_ring_grad = src_grad_t[ring_mask].mean().item()
                    grad_bonus = 1.0 + self.gradient_boost * mean_ring_grad
                    base_score *= grad_bonus

            if base_score < 0.15:
                continue

            detections.append((float(cy), float(cx), float(r), base_score))

        detections.sort(key=lambda x: x[3], reverse=True)
        return detections

    def _update_heatmap(self, H: int, W: int, detections: list, src_t: torch.Tensor) -> None:
        if self._heatmap is None or self._heatmap.shape != (H, W):
            self._heatmap = torch.zeros((H, W), dtype=torch.float32, device=self.device)

        self._heatmap *= self.heatmap_decay
        new_det_map = {}

        for (cy, cx, r, base_score) in detections:
            contrast = self._compute_contrast_score(src_t, cy, cx, r, self._yy, self._xx)
            centrality = self._compute_centrality(src_t, cy, cx, r, self._yy, self._xx)

            final_heat_score = base_score * (1.0 + self.contrast_weight * contrast) * \
                              (0.75 + self.centrality_weight * centrality)

            sigma = max(r * self.heatmap_splat_k, 1.0)
            _splat_gaussian_torch(self._heatmap, cy, cx, sigma, final_heat_score)

            cell_size = max(self.peak_min_dist // 2, 4)
            cell = (int(cy // cell_size), int(cx // cell_size))
            if cell not in new_det_map or final_heat_score > new_det_map[cell][1]:
                new_det_map[cell] = (r, final_heat_score)

        self._det_map = new_det_map

    def _get_peaks(self, H: int, W: int):
        if self._heatmap is None:
            return []
        if self._heatmap.device.type == 'cuda':
            heatmap_np = self._heatmap.cpu().numpy()
        else:
            heatmap_np = self._heatmap.numpy()

        coords = peak_local_max(
            heatmap_np,
            min_distance=self.peak_min_dist,
            threshold_abs=self.peak_threshold,
        )
        peaks = []
        for (py, px) in coords:
            heat_val = float(heatmap_np[py, px])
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

            circle_mask = _circle_mask(cy, cx, self.point_radius + 3, self._yy, self._xx)
            mask_np = circle_mask.cpu().numpy() if torch.is_tensor(circle_mask) else circle_mask
            out_mask[mask_np] = idx + 1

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
            if len(fs.files) < 1 or not (fs.files[-1].wait() and not fs.files[-1].is_defunct):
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

        # Full GPU setup
        self._yy, self._xx = torch.meshgrid(
            torch.arange(H, device=self.device, dtype=torch.float32),
            torch.arange(W, device=self.device, dtype=torch.float32),
            indexing='ij'
        )
        src_t = torch.from_numpy(src).to(self.device).float()
        std_map_t = torch.from_numpy(std_map).to(self.device).float()
        src_grad_np = _gradient_map(src)
        src_grad_t = torch.from_numpy(src_grad_np).to(self.device).float()

        detections = self._detect_blobs(std_map_t, src_t, src_grad_t, self._yy, self._xx)
        self._update_heatmap(H, W, detections, src_t)

        peaks = self._get_peaks(H, W)
        selected = self._select_top_n(peaks, H, W)

        out_mask, vis = self._build_outputs((src * 255).astype(np.uint8), selected)

        num_labels = len(selected) if selected else 1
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