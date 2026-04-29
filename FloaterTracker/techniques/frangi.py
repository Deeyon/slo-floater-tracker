"""techniques/frangi_vessel_removal.py - Annihilate vessels for clean DINO features."""

from __future__ import annotations
import cv2
import numpy as np
from skimage.filters import frangi
import os
from core.file import FileSet
from core.technique import Technique

class FrangiVesselRemoval(Technique):
    """Aggressively masks and inpaints the entire vascular tree.
    Designed to neutralize vessel signals so they disappear from DINO feature EMAs.
    """

    def __init__(self, in_fs, out_fs, frames_back, params):
        super().__init__(in_fs, out_fs, frames_back, params)
        self._counter = 0

        # High-contrast enhancement to ensure we see faint vessel edges
        self.clahe_clip_limit = params.get('clahe_clip_limit', 5.0)
        
        # Frangi Sigmas: Focused on actual vessel widths (approx 1-10px)
        self.sigmas = params.get('sigmas', [1.5, 3.0, 4.5, 6.0, 9.0])
        self.vessel_threshold = params.get('vessel_threshold', 0.01) 
        
        # Annihilation parameters
        # mask_expansion: CRITICAL for DINO. This ensures the edge artifacts 
        # from the inpaint are far enough away from the original vessel center.
        self.mask_expansion = params.get('mask_expansion', 6) 
        self.inpaint_radius = params.get('inpaint_radius', 10)

    def _get_annihilation_mask(self, img_gray: np.ndarray) -> np.ndarray:
        """Combines tubes and junctions into a single 'kill' mask."""
        gray_float = img_gray.astype(np.float64) / 255.0

        # 1. Frangi (Tube Capture)
        # alpha=0.5 (Standard sensitivity)
        # beta=0.2 (Harsh blob suppression - kills junctions)
        vesselness = frangi(gray_float, sigmas=self.sigmas, black_ridges=True, 
                            alpha=0.5, beta=0.2, gamma=15)
        
        # 2. Harris (Junction Capture)
        # We invert so dark vessels are bright, then find corners (intersections)
        inv = 255 - img_gray
        dst = cv2.cornerHarris(inv, blockSize=3, ksize=3, k=0.04)
        _, junction_mask = cv2.threshold(dst, 0.01 * dst.max(), 255, cv2.THRESH_BINARY)
        
        # 3. Morphological Merge
        # We take the Frangi mask and the Harris junctions and glue them
        tube_mask = (vesselness > self.vessel_threshold).astype(np.uint8) * 255
        full_tree = cv2.bitwise_or(tube_mask, junction_mask.astype(np.uint8))
        
        # Bridge any tiny remaining gaps so the tree is a single entity
        kernel_bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        full_tree = cv2.morphologyEx(full_tree, cv2.MORPH_CLOSE, kernel_bridge)

        # 4. Expansion (The "DINO Shield")
        # Dilating here ensures that the high-frequency 'vessel-edge' gradients 
        # are completely swallowed by the mask.
        kernel_dilate = np.ones((self.mask_expansion, self.mask_expansion), np.uint8)
        annihilation_mask = cv2.dilate(full_tree, kernel_dilate)
        
        return annihilation_mask

    def run(self) -> None:
        img_fs = self.input_file_sets["img"]
        out_fs = self.output_file_sets["img"]
        path = self._next_path(out_fs)

        if len(img_fs.files) < 1: self._fail(out_fs, path); return
        img_file = img_fs.files[-1]
        if not (img_file.wait() and not img_file.is_defunct): self._fail(out_fs, path); return

        img = np.load(img_file.path) if img_file.path.endswith('.npy') else cv2.imread(img_file.path)
        if img is None: self._fail(out_fs, path); return

        # Pre-process Green Channel
        if len(img.shape) == 3: gray = img[:, :, 1]
        else: gray = img
        
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip_limit, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray.astype(np.uint8))

        # Generate the Kill Mask
        kill_mask = self._get_annihilation_mask(enhanced)

        # Inpaint with Telea (better for large structural gaps)
        # Using the color img if available to keep the output consistent
        processed = cv2.inpaint(img, kill_mask, inpaintRadius=self.inpaint_radius, flags=cv2.INPAINT_TELEA)

        cv2.imwrite(path, processed)
        out_fs.add(processed, path=path)

    def _fail(self, out_fs, path):
        out_fs.add(np.array([]), path=path)
        out_fs.files[-1]._mark_failed()

    def _next_path(self, out_fs: FileSet) -> str:
        os.makedirs(out_fs.path, exist_ok=True)
        path = f"{out_fs.path}/frame_{self._counter:06d}.png"
        self._counter += 1
        return path