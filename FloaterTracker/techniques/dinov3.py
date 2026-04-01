"""techniques/dinov3_large_mid_extract.py - Extract intermediate dense features using DINOv3 Large."""
from __future__ import annotations
import torch
import timm
import numpy as np
from core.file import FileSet
from core.technique import Technique
from PIL import Image
import os

class DINOv3Extract(Technique):
    """Extract intermediate dense features from images using DINOv3 Large.
    
    Skips the final transformer blocks to reduce global feature suppression.
    Removes top principal components and low-variance components.
    
    Expects input pixel values in [0, 255] (float32 or uint8).
    Internally normalizes to [0, 1] and applies ImageNet mean/std
    before passing to the model.
    """
    
    _MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    _STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __init__(self, in_fs, out_fs, frames_back, params):
        super().__init__(in_fs, out_fs, frames_back, params)
        self._counter = 0
        self.device = self.params.get('device', 'cpu')
        self.model_name = self.params.get('model_name', 'vit_base_patch16_dinov3.lvd1689m')
        self.truncate_blocks = self.params.get('truncate_blocks', 4)
        self.remove_top_pcs = self.params.get('remove_top_pcs', 3)
        self.remove_bottom_frac = self.params.get('remove_bottom_frac', 0.2)
        self._dinov3 = None
        print(f"[DINO-L-MID] Device: {self.device}, Model: {self.model_name}, Truncate: {self.truncate_blocks}, RemoveTop: {self.remove_top_pcs}, RemoveBottomFrac: {self.remove_bottom_frac}", flush=True)
    
    def _load_dinov3(self):
        if self._dinov3 is not None:
            return self._dinov3
        print("[DINO-L-MID] Loading DINOv3 Large...", flush=True)
        model = timm.create_model(self.model_name, pretrained=True, num_classes=0).to(self.device)
        model.eval()
        self._patch_size = model.patch_embed.patch_size
        self._dinov3 = model
        print(f"[DINO-L-MID] DINOv3 loaded, patch size: {self._patch_size}", flush=True)
        return model
    
    def _filter_pcs(self, feat: torch.Tensor) -> torch.Tensor:
        """Remove top PCs and bottom-variance components."""
        if self.remove_top_pcs <= 0 and self.remove_bottom_frac <= 0:
            return feat

        mean = feat.mean(dim=0, keepdim=True)
        x = feat - mean

        try:
            U, S, Vt = torch.linalg.svd(x, full_matrices=False)
        except RuntimeError:
            return feat

        C = Vt.shape[0]

        # Remove top PCs
        start = min(self.remove_top_pcs, C)

        # Remove bottom fraction
        end = C - int((C - start) * self.remove_bottom_frac)

        if end <= start:
            return x  # fallback

        V_keep = Vt[start:end]  # (k, C)

        # Project onto kept components
        x = x @ V_keep.T @ V_keep

        return x

    def run(self) -> None:
        img_fs = self.input_file_sets["img"]
        out_fs = self.output_file_sets["feat"]
        path = self._next_path(out_fs)
        
        if len(img_fs.files) < 1:
            out_fs.add(np.array([]), path=path)
            out_fs.files[-1]._mark_failed()
            return
        
        img_file = img_fs.files[-1]
        if not (img_file.wait() and not img_file.is_defunct):
            out_fs.add(np.array([]), path=path)
            out_fs.files[-1]._mark_failed()
            return
        
        dinov3 = self._load_dinov3()
        
        if img_file.path.endswith('.npy'):
            img_np = np.load(img_file.path)
        else:
            img_np = np.array(Image.open(img_file.path))
        
        if img_np.ndim == 2:
            img_np = img_np[..., None]
        
        img = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0

        mean = self._MEAN.to(self.device)
        std  = self._STD.to(self.device)
        img = (img.to(self.device) - mean) / std
        
        with torch.no_grad():
            x = dinov3.patch_embed(img)

            if hasattr(dinov3, '_pos_embed'):
                x = dinov3._pos_embed(x)
            elif hasattr(dinov3, 'pos_embed'):
                x = x + dinov3.pos_embed

            if isinstance(x, tuple):
                x = x[0]

            num_blocks = len(dinov3.blocks)
            stop_block = num_blocks - self.truncate_blocks

            for i, blk in enumerate(dinov3.blocks):
                if i >= stop_block:
                    break
                x = blk(x)
                if isinstance(x, tuple):
                    x = x[0]

            if hasattr(dinov3, 'norm'):
                x = dinov3.norm(x)
        
        n_prefix = dinov3.num_prefix_tokens
        feat = x[:, n_prefix:, :]

        B, N, C = feat.shape
        feat_flat = feat.reshape(N, C)

        feat_flat = self._filter_pcs(feat_flat)

        feat = feat_flat.reshape(1, N, C)

        H = img.shape[2] // self._patch_size[0]
        W = img.shape[3] // self._patch_size[1]
        
        feat = feat.reshape(1, H, W, C).cpu().numpy()[0]
        
        np.save(path, feat)
        out_fs.add(feat, path=path)
        print(f"[DINO-L-MID] Saved feature map {path}", flush=True)
    
    def _next_path(self, out_fs: FileSet) -> str:
        os.makedirs(out_fs.path, exist_ok=True)
        path = f"{out_fs.path}/feat_{self._counter:06d}.npy"
        self._counter += 1
        return path