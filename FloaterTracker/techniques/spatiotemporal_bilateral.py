"""techniques/spatiotemporal_bilateral.py - Fast GPU-based noise reduction."""
from __future__ import annotations
import torch
import numpy as np
import os
from core.file import FileSet
from core.technique import Technique
from PIL import Image
import time

class SpatiotemporalBilateral(Technique):
    """3D Bilateral filter using FileSet history.
    
    Uses frames_back to determine the temporal window from the input FileSet.
    Operates on GPU to maintain a ~1ms budget.
    """

    def __init__(self, input_file_sets, output_file_sets, frames_back, params):
        super().__init__(input_file_sets, output_file_sets, frames_back, params)
        fb_config = frames_back.get("frames")
        self.frames_back = int(fb_config) if isinstance(fb_config, (int, float)) else 3
        self._counter = 0
        self.device = self.params.get('device', 'cpu')
        self.sigma_s = self.params.get('sigma_spatial', 2.0)
        self.sigma_r = self.params.get('sigma_range', 0.1)
        self.sigma_t = self.params.get('sigma_temporal', 1.0)
        # Kernel radius: 1 = 3x3, 2 = 5x5, 3 = 7x7 etc.
        self.kernel_radius = int(self.params.get('kernel_radius', 3))
        print(
            f"[ST-Bilateral] Device: {self.device}, Frames Back: {self.frames_back}, "
            f"kernel: {2 * self.kernel_radius + 1}x{2 * self.kernel_radius + 1}",
            flush=True,
        )

    def run(self) -> None:
        start_time = time.perf_counter()
        img_fs = self.input_file_sets["frames"]
        out_fs = self.output_file_sets["denoised"]
        path = self._next_path(out_fs)

        if len(img_fs.files) < 1:
            out_fs.add(np.array([]), path=path)
            out_fs.files[-1]._mark_failed()
            return

        target_files = img_fs.files[-self.frames_back:]
        
        valid_frames = []
        for f in target_files:
            if f.wait() and not f.is_defunct:
                data = np.load(f.path) if f.path.endswith('.npy') else np.array(Image.open(f.path))
                tensor = torch.from_numpy(data).float().to(self.device) / 255.0
                if tensor.ndim == 2: tensor = tensor.unsqueeze(0)
                valid_frames.append(tensor)

        if not valid_frames:
            out_fs.add(np.array([]), path=path)
            out_fs.files[-1]._mark_failed()
            return

        if len(valid_frames) == 1:
            result_tensor = valid_frames[0]
        else:
            result_tensor = self._apply_filter(valid_frames)

        result = (result_tensor * 255.0).cpu().numpy().astype(np.uint8)
        if result.shape[0] == 1:
            result = result[0]
        
        end_time = time.perf_counter()
        elapsed_ms = (end_time - start_time) * 1000
        print(f"[ST-Bilateral] Processing took: {elapsed_ms:.2f} ms", flush=True)

        np.save(path, result)
        out_fs.add(result, path=path)
        
    def _apply_filter(self, frames: list[torch.Tensor]):
        vol = torch.stack([f.squeeze() for f in frames])  # (T, H, W)
        T, H, W = vol.shape
        ref_frame = vol[-1]

        r = self.kernel_radius
        offsets = range(-r, r + 1)
        kernel_size = (2 * r + 1) ** 2

        # Pad spatial dims by radius
        padded_vol = torch.nn.functional.pad(vol, (r, r, r, r), mode='reflect')

        # Extract all (dy, dx) neighbour shifts
        neighbors = []
        coords = []
        for dy in offsets:
            for dx in offsets:
                neighbors.append(padded_vol[:, dy+r:dy+r+H, dx+r:dx+r+W])
                coords.append([dy, dx])

        # shifted_vol: (K, T, H, W)  where K = kernel_size
        shifted_vol = torch.stack(neighbors)

        # Spatial weights (K,)
        coords_t = torch.tensor(coords, device=self.device).float()
        spatial_weights = torch.exp(
            -(coords_t[:, 0]**2 + coords_t[:, 1]**2) / (2 * self.sigma_s**2)
        ).view(kernel_size, 1, 1, 1)

        # Range weights (K, T, H, W)
        boost = self.params.get('sigma_r_boost', 4.0)
        sigma_r_map = (ref_frame**2) * (self.sigma_r * boost) + (self.sigma_r * 0.5)
        w_r = torch.exp(-(ref_frame - shifted_vol)**2 / (2 * sigma_r_map**2))

        # Temporal weights (T, 1, 1)
        t_indices = torch.arange(T, device=self.device)
        t_dist = (t_indices - (T - 1))**2
        temporal_weights = torch.exp(-t_dist / (2 * self.sigma_t**2)).view(1, T, 1, 1)

        # Combine and reduce over neighbours and time → (H, W)
        total_w = spatial_weights * w_r * temporal_weights
        pixels_sum = (shifted_vol * total_w).sum(dim=(0, 1))
        weights_sum = total_w.sum(dim=(0, 1))

        return pixels_sum / (weights_sum + 1e-6)

    def _next_path(self, out_fs: FileSet) -> str:
        os.makedirs(out_fs.path, exist_ok=True)
        path = f"{out_fs.path}/denoised_{self._counter:06d}.npy"
        self._counter += 1
        return path