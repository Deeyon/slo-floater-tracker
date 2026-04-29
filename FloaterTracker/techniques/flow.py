"""techniques/optical_flow.py - Simple optical flow between last two frames."""
from __future__ import annotations
import numpy as np
from core.technique import Technique
from core.file import FileSet
import cv2
from typing import Tuple

BLACK_THRESH = 20
BLACK_RATIO = 0.3

DOWNSCALE_FACTOR = 0.5 # Improve speed

class Flow(Technique):
    def __init__(self, in_fs, out_fs, frames_back, params):
        super().__init__(in_fs, out_fs, frames_back, params)
        self._counter: int = 0
        
        # Component matching for temporal consistency
        self._component_tracks: dict[int, dict] = {}  # Track ID -> {history, age, last_seen}
        self._next_track_id: int = 0
        
        # Matching parameters
        self._iou_threshold = params.get("iou_threshold", 0.1) if params else 0.1
        self._centroid_distance_threshold = params.get("centroid_distance_threshold", 80) if params else 80
        self._min_track_age = params.get("min_track_age", 5) if params else 5  # Frames before output
        self._max_frame_gap = params.get("max_frame_gap", 1) if params else 1  # Allow missing N frames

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
    
    def is_mostly_black(self, img):
        return np.mean(img <= BLACK_THRESH) >= BLACK_RATIO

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

        if self.is_mostly_black(prev) or self.is_mostly_black(curr):
            flow_fs.add(np.zeros_like(curr, dtype=np.uint8), path=flow_path)
            out_fs.add(np.zeros_like(curr, dtype=np.uint8), path=out_path)
            return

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
        edge_mask = self._filter_by_component_matching(edge_mask)

        flow_fs.add(mag_norm, path=flow_path)
        out_fs.add(edge_mask, path=out_path)

    def _next_path(self, out_fs: FileSet) -> str:
        import os
        os.makedirs(out_fs.path, exist_ok=True)
        path = f"{out_fs.path}/{self._counter:04d}.npy"
        return path
    
    def _compute_iou(self, mask1: np.ndarray, mask2: np.ndarray) -> float:
        """Compute Intersection over Union between two binary masks."""
        mask1_bool = mask1 > 0
        mask2_bool = mask2 > 0
        
        intersection = np.sum(mask1_bool & mask2_bool)
        union = np.sum(mask1_bool | mask2_bool)
        
        if union == 0:
            return 0.0
        return float(intersection) / float(union)
    
    def _compute_centroid(self, label_mask: np.ndarray, label_id: int) -> Tuple[float, float]:
        """Compute centroid of a specific label in the mask."""
        component = label_mask == label_id
        y_coords, x_coords = np.where(component)
        
        if len(y_coords) == 0:
            return (0, 0)
        
        cy = np.mean(y_coords)
        cx = np.mean(x_coords)
        return (cx, cy)
    
    def _centroid_distance(self, c1: Tuple[float, float], c2: Tuple[float, float]) -> float:
        return float(np.sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2))
    
    def _filter_by_component_matching(self, curr_mask: np.ndarray) -> np.ndarray:
        """
        Match current components to existing tracks OR create new tracks.
        Output only components from tracks that are old enough (age >= min_track_age).
        Allows new floaters to appear while maintaining robustness to drift.
        """
        # Extract current frame components
        _, curr_labels, _, _ = cv2.connectedComponentsWithStats(curr_mask)
        curr_components = {}
        for comp_id in range(1, curr_labels.max() + 1):
            curr_components[comp_id] = {
                "mask": curr_labels == comp_id,
                "centroid": self._compute_centroid(curr_labels, comp_id)
            }
        
        # Track matching: assign current components to existing tracks
        matched_track_ids = set()
        matched_comp_ids = set()
        
        # Try to match current components to existing tracks
        for track_id, track_data in list(self._component_tracks.items()):
            best_match = None
            best_score = -1
            
            for comp_id, comp_data in curr_components.items():
                if comp_id in matched_comp_ids:
                    continue
                
                iou = self._compute_iou(track_data["last_mask"], comp_data["mask"])
                
                if iou >= self._iou_threshold:
                    if iou > best_score:
                        best_score = iou
                        best_match = comp_id
                else:
                    dist = self._centroid_distance(track_data["last_centroid"], comp_data["centroid"])
                    
                    if dist <= self._centroid_distance_threshold:
                        score = 1.0 - (dist / self._centroid_distance_threshold)
                        if score > best_score:
                            best_score = score
                            best_match = comp_id
            
            if best_match is not None:
                matched_track_ids.add(track_id)
                matched_comp_ids.add(best_match)
                track_data["age"] += 1
                track_data["last_seen"] = 0
                track_data["last_mask"] = curr_components[best_match]["mask"]
                track_data["last_centroid"] = curr_components[best_match]["centroid"]
            else:
                # Track missed this frame
                track_data["last_seen"] += 1
                if track_data["last_seen"] > self._max_frame_gap:
                    # Remove track if missing too many frames
                    del self._component_tracks[track_id]
        
        # Create new tracks for unmatched components
        for comp_id, comp_data in curr_components.items():
            if comp_id not in matched_comp_ids:
                self._component_tracks[self._next_track_id] = {
                    "age": 1,
                    "last_seen": 0,
                    "last_mask": comp_data["mask"],
                    "last_centroid": comp_data["centroid"]
                }
                self._next_track_id += 1
        
        # Build output mask from mature tracks
        output_mask = np.zeros_like(curr_mask, dtype=np.uint8)
        for track_id, track_data in self._component_tracks.items():
            if track_data["age"] >= self._min_track_age:
                # Re-extract the component from this frame if it was just matched
                for comp_id, comp_data in curr_components.items():
                    if np.array_equal(comp_data["mask"], track_data["last_mask"]):
                        output_mask[comp_data["mask"]] = 255
                        break
        
        return output_mask