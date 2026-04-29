"""techniques/dinov3_pca.py - Simple DinoV3 PCA feature extraction."""
from __future__ import annotations
import cv2
import numpy as np
import timm
import torch
import torchvision.transforms.functional as TF
import os
from sklearn.decomposition import PCA

from core.technique import Technique

PATCH_SIZE = 16

# Normalization constants (standard for ImageNet)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

class DinoV3PCA(Technique):
    """
    Extract DinoV3 features and reduce with PCA.
    """
    
    def __init__(self, input_file_sets, output_file_sets, frames_back, params):
        super().__init__(input_file_sets, output_file_sets, frames_back, params)
        self.n_components = int(params.get("n_components", 64))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self._dinov3 = timm.create_model(
            "vit_small_patch16_dinov3.lvd1689m",
            pretrained=True,
            num_classes=0,
        ).to(self.device)
        self._dinov3.eval()
        print(f"DINOv3 loaded on {self.device}")
        self._pca = PCA(n_components=self.n_components, whiten=True)
        self._counter = 0
    
    def run(self) -> None:
        """Extract DinoV3 features and apply PCA."""
        fs = self.input_file_sets["frames"]
        if not fs.files:
            return
        
        file = fs.files[-1]
        out_fs = self.output_file_sets["features"]
        
        # Wait for input
        if not file.wait() or file.is_defunct:
            out_fs.add(np.array([]))
            out_fs.files[-1].is_defunct = True
            return
        
        inp = np.load(file.path).astype(np.uint8)
        inp = np.repeat(inp[..., None], 3, axis=-1)  # (H, W, 3)
        img_tensor = TF.to_tensor(inp)
        t_norm = TF.normalize(img_tensor, IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0).to(self.device)
        _, _, H, W = t_norm.shape
        target_size = (W, H)
        Hp, Wp = H // PATCH_SIZE, W // PATCH_SIZE

        with torch.no_grad():
            output = self._dinov3.forward_features(t_norm)

        n_special_tokens = 5
        patch_embeddings = output.squeeze(0)[n_special_tokens:]

        X_centered = patch_embeddings - patch_embeddings.mean(0, keepdim=True)

        if self._counter == 0:
            self._pca.fit(X_centered.cpu().numpy())

        pca_res = self._pca.transform(X_centered.cpu().numpy())[:, -3:].reshape(Hp, Wp, -1)
        pca_res -= pca_res.min()
        pca_res /= pca_res.max()

        # Save
        os.makedirs(out_fs.path, exist_ok=True)
        feat_path = os.path.join(out_fs.path, f"features_{self._counter:04d}.npy")
        self._counter += 1
        
        out = cv2.cvtColor(cv2.resize((pca_res * 255).astype(np.uint8), target_size, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        np.save(feat_path, out)
        out_fs.add(out, path=feat_path)
