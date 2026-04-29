"""techniques/percentile_normalize.py - Fast percentile-based normalization."""
from __future__ import annotations
import numpy as np
import os
from core.file import FileSet
from core.technique import Technique
from PIL import Image

class PercentileNormalize(Technique):
    """Normalizes image intensity based on specified percentiles.
    
    Useful for SLO images to ignore extreme noise outliers (hot/dead pixels)
    and stretch the contrast of material like eye floaters.
    """
    def __init__(self, in_fs, out_fs, frames_back, params):
        super().__init__(in_fs, out_fs, frames_back, params)
        self.p_low = float(params.get("p_low", 2.0))
        self.p_high = float(params.get("p_high", 98.0))
        self.min_out = float(params.get("min", 0.0))
        self.max_out = float(params.get("max", 255.0))
        self._counter = 0

    def run(self) -> None:
        img_fs = self.input_file_sets["frames"]
        out_fs = self.output_file_sets["normalized"]
        path = self._next_path(out_fs)

        if not img_fs.files:
            return

        img_file = img_fs.files[-1]
        if not (img_file.wait() and not img_file.is_defunct):
            out_fs.add(np.array([]), path=path)
            out_fs.files[-1]._mark_failed()
            return

        # Load data
        if img_file.path.endswith('.npy'):
            data = np.load(img_file.path).astype(np.float32)
        else:
            data = np.array(Image.open(img_file.path)).astype(np.float32)

        # Calculate percentile-based bounds
        v_min, v_max = np.percentile(data, [self.p_low, self.p_high])

        # Normalize: clamp to percentiles and scale to [min_out, max_out]
        normalized = np.clip(data, v_min, v_max)
        diff = v_max - v_min
        
        # Guard against uniform images/zero division
        if diff > 1e-8:
            normalized = (normalized - v_min) / diff
        else:
            normalized = normalized - v_min
            
        normalized = normalized * (self.max_out - self.min_out) + self.min_out

        result = normalized.astype(np.float32)
        
        np.save(path, result)
        out_fs.add(result, path=path)

    def _next_path(self, out_fs: FileSet) -> str:
        os.makedirs(out_fs.path, exist_ok=True)
        path = f"{out_fs.path}/pnorm_{self._counter:06d}.npy"
        self._counter += 1
        return path